from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import requests
from PIL import Image

USER_AGENT = "mendel-research/0.1 (museum open-access study)"


ROWS_URL = "https://datasets-server.huggingface.co/rows"


def _auth_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    try:
        from huggingface_hub import get_token
    except ImportError:
        return headers
    token = get_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def iter_met_rows(limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Yield Met rows from the Hugging Face dataset viewer.

    The Hub parquet shards embed full images and are several gigabytes each.
    The viewer returns catalog fields and image URLs without downloading those shards.
    """
    offset = 0
    page_size = 100
    yielded = 0
    while True:
        remaining = None if limit is None else max(limit - yielded, 1)
        length = page_size if remaining is None else min(page_size, remaining + 20)
        if limit is not None and yielded >= limit:
            break
        response = None
        last_error: Exception | None = None
        for attempt in range(4):
            try:
                response = requests.get(
                    ROWS_URL,
                    params={
                        "dataset": "metmuseum/openaccess",
                        "config": "default",
                        "split": "train",
                        "offset": offset,
                        "length": length,
                    },
                    headers=_auth_headers(),
                    timeout=60,
                )
                response.raise_for_status()
                last_error = None
                break
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
            except requests.HTTPError as exc:
                last_error = exc
                status = int(getattr(exc.response, "status_code", 0) or 0)
                if status not in {429, 500, 502, 503, 504} or attempt == 3:
                    raise
                time.sleep(2**attempt)
        if response is None:
            raise last_error or RuntimeError("dataset viewer request failed")
        rows = [item["row"] for item in response.json().get("rows", [])]
        if not rows:
            break
        for row in rows:
            image_url = row.get("primaryImage")
            if not image_url:
                continue
            yield {
                "objectID": row["objectID"],
                "primaryImage": image_url,
            }
            yielded += 1
            if limit is not None and yielded >= limit:
                return
        offset += len(rows)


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
