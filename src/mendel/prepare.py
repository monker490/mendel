from __future__ import annotations

from pathlib import Path
from typing import Any

import requests
from PIL import Image, UnidentifiedImageError

from mendel.data import download_image, read_jsonl, write_jsonl


def image_is_readable(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.load()
        return True
    except (UnidentifiedImageError, OSError, ValueError):
        return False


def local_image_path(image_dir: Path, object_id: int) -> Path:
    return image_dir / f"{object_id}.jpg"


def materialize_records(
    records: list[dict[str, Any]],
    image_dir: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Download images and keep only label-free Paper 1 fields."""
    prepared: list[dict[str, Any]] = []
    for record in records:
        if limit is not None and len(prepared) >= limit:
            break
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
        except (requests.RequestException, OSError) as exc:
            print(f"skip {object_id}: {exc}", flush=True)
            continue
        prepared.append(
            {
                "object_id": object_id,
                "image_path": path.as_posix(),
                "prompt": record["prompt"],
            }
        )
    return prepared


def prepare_split_file(
    split_path: Path,
    image_dir: Path,
    out_path: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    records = materialize_records(read_jsonl(split_path), image_dir, limit=limit)
    write_jsonl(out_path, records)
    return records
