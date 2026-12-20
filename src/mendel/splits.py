from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any


def stable_unit_interval(value: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(16**16)


def assign_split(group_key: str, seed: int, train: float, val: float) -> str:
    draw = stable_unit_interval(group_key, seed)
    if draw < train:
        return "train"
    if draw < train + val:
        return "val"
    return "test"


def build_split_records(
    rows: Iterable[Mapping[str, Any]],
    *,
    seed: int,
    train: float,
    val: float,
    prompt: str,
) -> dict[str, list[dict[str, Any]]]:
    """Keep only label-free training fields and split by shared image URL."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    seen_images: set[str] = set()

    for row in rows:
        image_url = (row.get("primaryImage") or "").strip()
        object_id = row.get("objectID")
        if not image_url or object_id is None:
            continue
        if image_url in seen_images:
            continue
        seen_images.add(image_url)
        split = assign_split(image_url, seed, train, val)
        splits[split].append(
            {
                "object_id": int(object_id),
                "image_url": image_url,
                "prompt": prompt,
            }
        )
    return splits
