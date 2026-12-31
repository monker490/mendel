from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError

from mendel.data import MAX_IMAGE_SIDE, download_image, open_image, read_jsonl, write_jsonl
from mendel.val_repair import repair_val_records

PREPARE_WORKERS = 8


def image_is_readable(path: Path) -> bool:
    try:
        with open_image(path) as image:
            image.load()
        return True
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def local_image_path(image_dir: Path, object_id: int) -> Path:
    return image_dir / f"{object_id}.jpg"


def store_training_image(path: Path, max_side: int = MAX_IMAGE_SIDE) -> Path:
    """Keep the long side at the training cap so the full set fits the GPU disk."""
    with open_image(path) as image:
        rgb = image.convert("RGB")
        if max(rgb.size) <= max_side:
            return path
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        tmp = path.with_name(path.name + ".tmp.jpg")
        rgb.save(tmp, format="JPEG", quality=90)
    tmp.replace(path)
    return path


def _materialize_one(record: dict[str, Any], image_dir: Path) -> dict[str, Any] | None:
    object_id = int(record["object_id"])
    try:
        path = local_image_path(image_dir, object_id)
        path = download_image(record["image_url"], path)
        if not image_is_readable(path):
            path.unlink(missing_ok=True)
            path = download_image(record["image_url"], path)
        if not image_is_readable(path):
            path.unlink(missing_ok=True)
            raise OSError(f"unreadable image: {path}")
        path = store_training_image(path)
    except (requests.RequestException, OSError, ValueError) as exc:
        print(f"skip {object_id}: {exc}", flush=True)
        return None
    return {
        "object_id": object_id,
        "image_path": path.as_posix(),
        "prompt": record["prompt"],
    }


def materialize_records(
    records: list[dict[str, Any]],
    image_dir: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Download images and keep only label-free Paper 1 fields."""
    if limit is not None:
        prepared: list[dict[str, Any]] = []
        for record in records:
            if len(prepared) >= limit:
                break
            row = _materialize_one(record, image_dir)
            if row is not None:
                prepared.append(row)
        return prepared

    workers = min(PREPARE_WORKERS, max(1, len(records)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(lambda record: _materialize_one(record, image_dir), records))
    prepared = [row for row in rows if row is not None]
    if records and not prepared:
        raise RuntimeError(f"no images downloaded from {len(records)} split records")
    skipped = len(records) - len(prepared)
    if skipped:
        raise RuntimeError(
            f"downloaded only {len(prepared)} of {len(records)} split images"
        )
    return prepared


def prepare_split_file(
    split_path: Path,
    image_dir: Path,
    out_path: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    records = read_jsonl(split_path)
    if limit is None and split_path.name == "val.jsonl":
        records = repair_val_records(records)
    records = materialize_records(records, image_dir, limit=limit)
    write_jsonl(out_path, records)
    return records
