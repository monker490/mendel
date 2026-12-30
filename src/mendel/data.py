from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from mendel.config import ROOT

USER_AGENT = "mendel-research/0.1 (museum open-access study)"

HF_DATASET = "metmuseum/openaccess"
MET_CACHE_PATH = ROOT / "data" / "met" / "primary-images.jsonl"
MET_CACHE_DONE_PATH = ROOT / "data" / "met" / "primary-images.done"


def primary_image_url(url: str) -> str:
    """Map the Hub web-large URL onto the original Open Access photograph."""
    text = (url or "").strip()
    return text.replace("/web-large/", "/original/")


def list_met_parquet_files() -> list[str]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Listing the full Met image set needs huggingface_hub. "
            "Install the data extra: pip install -e .[data]"
        ) from exc
    files = [
        path
        for path in HfApi().list_repo_files(HF_DATASET, repo_type="dataset")
        if path.startswith("default/train/") and path.endswith(".parquet")
    ]
    catalog = [path for path in files if Path(path).name.startswith("openaccess-")]
    files = sorted(catalog or files)
    if not files:
        raise RuntimeError("Hugging Face dataset metmuseum/openaccess has no train parquet files")
    return files


def read_parquet_image_rows(repo_path: str) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as exc:
        raise RuntimeError(
            "Listing the full Met image set needs pyarrow and huggingface_hub. "
            "Install the data extra: pip install -e .[data]"
        ) from exc
    fs = HfFileSystem()
    rows: list[dict[str, Any]] = []
    with fs.open(f"datasets/{HF_DATASET}/{repo_path}", "rb") as handle:
        parquet_file = pq.ParquetFile(handle)
        names = set(parquet_file.schema.names)
        if {"objectID", "primaryImage"} <= names:
            table = parquet_file.read(columns=["objectID", "primaryImage"])
            id_col, url_col = "objectID", "primaryImage"
        elif {"Object ID", "url"} <= names:
            table = parquet_file.read(columns=["Object ID", "url"])
            id_col, url_col = "Object ID", "url"
        else:
            raise RuntimeError(f"{repo_path} has no object id and image URL columns")
    for object_id, url in zip(
        table.column(id_col).to_pylist(),
        table.column(url_col).to_pylist(),
        strict=True,
    ):
        image_url = primary_image_url(str(url or ""))
        if object_id is None or not image_url:
            continue
        rows.append({"objectID": int(object_id), "primaryImage": image_url})
    return rows


def _read_cached_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_cache(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
    tmp.replace(path)


def _cache_is_complete() -> bool:
    return MET_CACHE_PATH.exists() and MET_CACHE_DONE_PATH.exists()


def iter_cached_met_rows(limit: int | None = None) -> Iterator[dict[str, Any]] | None:
    if not MET_CACHE_PATH.exists():
        return None
    if limit is None and not _cache_is_complete():
        return None
    rows = _read_cached_rows(MET_CACHE_PATH)
    if limit is not None and len(rows) < limit and not _cache_is_complete():
        return None

    def _iterate() -> Iterator[dict[str, Any]]:
        yielded = 0
        for row in rows:
            image_url = str(row.get("primaryImage") or "").strip()
            object_id = row.get("objectID")
            if not image_url or object_id is None:
                continue
            yield {"objectID": int(object_id), "primaryImage": image_url}
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    return _iterate()


def fetch_met_image_rows(limit: int | None = None) -> list[dict[str, Any]]:
    """List Hugging Face Met rows that have an image URL.

    The dataset viewer cannot page the complete set: some offsets fail with
    scan-size errors even at length 1. The parquet shards embed images, but
    column reads of `Object ID` and `url` list every row without downloading
    those image bytes. The Met CSV no longer includes image URLs.
    """
    rows: list[dict[str, Any]] = []
    files = list_met_parquet_files()
    for index, repo_path in enumerate(files, 1):
        shard_rows = read_parquet_image_rows(repo_path)
        rows.extend(shard_rows)
        print(
            f"listed parquet shard {index}/{len(files)}: "
            f"{len(shard_rows)} images, {len(rows)} total",
            flush=True,
        )
        if limit is not None and len(rows) >= limit:
            return rows[:limit]
    _write_cache(MET_CACHE_PATH, rows)
    MET_CACHE_DONE_PATH.parent.mkdir(parents=True, exist_ok=True)
    MET_CACHE_DONE_PATH.write_text("ok\n", encoding="utf-8")
    print(f"cached {len(rows)} Met objects with primary images", flush=True)
    return rows


def iter_met_rows(limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield Met rows with a primary image from the Hugging Face parquet files."""
    cached = iter_cached_met_rows(limit=limit)
    if cached is not None:
        yield from cached
        return
    yield from fetch_met_image_rows(limit=limit)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def download_image(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    response.raise_for_status()
    dest.write_bytes(response.content)
    return dest


MAX_IMAGE_SIDE = 1280


def load_rgb(path: Path, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return rgb
