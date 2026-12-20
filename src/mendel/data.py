from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from PIL import Image

USER_AGENT = "mendel-research/0.1 (museum open-access study)"


def iter_met_rows(limit: int | None = None) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Install the data extra to stream metmuseum/openaccess: pip install -e .[data]"
        ) from exc

    dataset = load_dataset("metmuseum/openaccess", split="train", streaming=True)
    yielded = 0
    for row in dataset:
        image_url = row.get("primaryImage")
        if not image_url:
            continue
        yield {
            "objectID": row["objectID"],
            "primaryImage": image_url,
        }
        yielded += 1
        if limit is not None and yielded >= limit:
            break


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


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")
