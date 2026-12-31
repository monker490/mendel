from __future__ import annotations

import hashlib
import json
import time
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
MET_CACHE_VERSION = "catalog-v2"
DOWNLOAD_ATTEMPTS = 3


def primary_image_url(url: str) -> str:
    """Map the Hub web-large URL onto the original Open Access photograph."""
    text = (url or "").strip()
    return text.replace("/web-large/", "/original/")


def list_met_parquet_files(revision: str | None = None) -> list[str]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Listing the full Met image set needs huggingface_hub. "
            "Install the data extra: pip install -e .[data]"
        ) from exc
    pinned = revision or dataset_revision()
    files = [
        path
        for path in HfApi().list_repo_files(
            HF_DATASET, repo_type="dataset", revision=pinned
        )
        if path.startswith("default/train/") and path.endswith(".parquet")
    ]
    catalog = [path for path in files if Path(path).name.startswith("openaccess-")]
    files = sorted(catalog or files)
    if not files:
        raise RuntimeError("Hugging Face dataset metmuseum/openaccess has no train parquet files")
    return files


def read_parquet_image_rows(repo_path: str, revision: str | None = None) -> list[dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem
    except ImportError as exc:
        raise RuntimeError(
            "Listing the full Met image set needs pyarrow and huggingface_hub. "
            "Install the data extra: pip install -e .[data]"
        ) from exc
    fs = HfFileSystem()
    pinned = revision or dataset_revision()
    rows: list[dict[str, Any]] = []
    with fs.open(f"datasets/{HF_DATASET}@{pinned}/{repo_path}", "rb") as handle:
        parquet_file = pq.ParquetFile(handle)
        names = set(parquet_file.schema.names)
        public_col = "isPublicDomain" if "isPublicDomain" in names else None
        if {"objectID", "primaryImage"} <= names:
            columns = ["objectID", "primaryImage"]
            id_col, url_col = "objectID", "primaryImage"
        elif {"Object ID", "url"} <= names:
            columns = ["Object ID", "url"]
            id_col, url_col = "Object ID", "url"
        else:
            raise RuntimeError(f"{repo_path} has no object id and image URL columns")
        if public_col:
            columns.append(public_col)
        table = parquet_file.read(columns=columns)
    object_ids = table.column(id_col).to_pylist()
    flags = (
        table.column(public_col).to_pylist()
        if public_col
        else [True] * len(object_ids)
    )
    for object_id, url, is_public in zip(
        object_ids,
        table.column(url_col).to_pylist(),
        flags,
        strict=True,
    ):
        if public_col and not bool(is_public):
            continue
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


def dataset_revision() -> str:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Listing the full Met image set needs huggingface_hub. "
            "Install the data extra: pip install -e .[data]"
        ) from exc
    revision = HfApi().dataset_info(HF_DATASET).sha
    if not revision:
        raise RuntimeError("Hugging Face dataset metmuseum/openaccess has no revision")
    return str(revision)


def cache_marker(files: list[str], revision: str, row_count: int) -> str:
    payload = f"{revision}\n{row_count}\n" + "\n".join(files)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{MET_CACHE_VERSION}:{digest}"


def _cache_row_count() -> int:
    if not MET_CACHE_PATH.exists():
        return 0
    count = 0
    with MET_CACHE_PATH.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _cache_is_complete(files: list[str]) -> bool:
    if not MET_CACHE_PATH.exists() or not MET_CACHE_DONE_PATH.exists():
        return False
    marker = cache_marker(files, dataset_revision(), _cache_row_count())
    return MET_CACHE_DONE_PATH.read_text(encoding="utf-8").strip() == marker


def iter_cached_met_rows(
    limit: int | None = None,
    files: list[str] | None = None,
) -> Iterator[dict[str, Any]] | None:
    shard_files = files if files is not None else list_met_parquet_files()
    if not _cache_is_complete(shard_files):
        return None
    rows = _read_cached_rows(MET_CACHE_PATH)

    def _iterate() -> Iterator[dict[str, Any]]:
        yielded = 0
        for row in rows:
            image_url = primary_image_url(str(row.get("primaryImage") or ""))
            object_id = row.get("objectID")
            if not image_url or object_id is None:
                continue
            yield {"objectID": int(object_id), "primaryImage": image_url}
            yielded += 1
            if limit is not None and yielded >= limit:
                return

    return _iterate()


def fetch_met_image_rows(
    limit: int | None = None,
    revision: str | None = None,
) -> list[dict[str, Any]]:
    """List Hugging Face Met rows that have an image URL.

    The dataset viewer cannot page the complete set: some offsets fail with
    scan-size errors even at length 1. The catalog parquet shards expose
    `objectID`, `primaryImage`, and `isPublicDomain`. Column reads list every
    public-domain image row without downloading the embedded image bytes.
    The Met CSV no longer includes image URLs.
    """
    rows: list[dict[str, Any]] = []
    pinned = revision or dataset_revision()
    files = list_met_parquet_files(pinned)
    for index, repo_path in enumerate(files, 1):
        shard_rows = read_parquet_image_rows(repo_path, pinned)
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
    MET_CACHE_DONE_PATH.write_text(
        cache_marker(files, pinned, len(rows)) + "\n",
        encoding="utf-8",
    )
    print(f"cached {len(rows)} Met objects with primary images", flush=True)
    return rows


def iter_met_rows(limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield Met rows with a primary image from the Hugging Face parquet files."""
    revision = dataset_revision()
    files = list_met_parquet_files(revision)
    cached = iter_cached_met_rows(limit=limit, files=files)
    if cached is not None:
        yield from cached
        return
    yield from fetch_met_image_rows(limit=limit, revision=revision)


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


def _download_error_is_permanent(exc: requests.RequestException) -> bool:
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    return status in {400, 401, 404, 410}


def download_image(url: str, dest: Path, timeout: int = 60) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return dest
    last_error: requests.RequestException | None = None
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, DOWNLOAD_ATTEMPTS + 1):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            response.raise_for_status()
            tmp.write_bytes(response.content)
            tmp.replace(dest)
            return dest
        except requests.RequestException as exc:
            last_error = exc
            tmp.unlink(missing_ok=True)
            if _download_error_is_permanent(exc) or attempt == DOWNLOAD_ATTEMPTS:
                raise
            time.sleep(0.5 * attempt)
    raise last_error or RuntimeError(f"download failed: {url}")


MAX_IMAGE_SIDE = 1280


def open_image(path: Path) -> Image.Image:
    """Open a museum image, including files above Pillow's default pixel limit."""
    try:
        image = Image.open(path)
        image.load()
        return image
    except Image.DecompressionBombError:
        previous = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            image = Image.open(path)
            image.load()
            return image
        finally:
            Image.MAX_IMAGE_PIXELS = previous


def load_rgb(path: Path, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    with open_image(path) as image:
        rgb = image.convert("RGB")
    rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return rgb
