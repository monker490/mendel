from pathlib import Path

import requests
from PIL import Image

from mendel.prepare import materialize_records


def _write_image(dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(dest)


def test_materialize_records_strips_urls_after_download(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        _write_image(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 34,
                "image_url": "https://images.example/34.jpg",
                "prompt": "Describe what you see.",
                "title": "should not survive",
            }
        ],
        tmp_path,
    )
    assert records == [
        {
            "object_id": 34,
            "image_path": (tmp_path / "34.jpg").as_posix(),
            "prompt": "Describe what you see.",
        }
    ]
    assert (tmp_path / "34.jpg").exists()


def test_materialize_records_skips_missing_images(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        if "missing" in url:
            raise requests.HTTPError("404")
        _write_image(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 1,
                "image_url": "https://images.example/missing.jpg",
                "prompt": "Describe what you see.",
            },
            {
                "object_id": 2,
                "image_url": "https://images.example/2.jpg",
                "prompt": "Describe what you see.",
            },
        ],
        tmp_path,
        limit=1,
    )
    assert [row["object_id"] for row in records] == [2]


def test_materialize_records_skips_unreadable_images(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if "bad" in url:
            dest.write_bytes(b"not-an-image")
        else:
            _write_image(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 1,
                "image_url": "https://images.example/bad.jpg",
                "prompt": "Describe what you see.",
            },
            {
                "object_id": 2,
                "image_url": "https://images.example/2.jpg",
                "prompt": "Describe what you see.",
            },
        ],
        tmp_path,
        limit=1,
    )
    assert [row["object_id"] for row in records] == [2]
    assert not (tmp_path / "1.jpg").exists()


def test_materialize_records_retries_unreadable_download(tmp_path: Path, monkeypatch) -> None:
    calls = {"n": 0}

    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        calls["n"] += 1
        if calls["n"] == 1:
            dest.write_bytes(b"not-an-image")
        else:
            _write_image(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 7,
                "image_url": "https://images.example/7.jpg",
                "prompt": "Describe what you see.",
            }
        ],
        tmp_path,
    )
    assert calls["n"] == 2
    assert [row["object_id"] for row in records] == [7]
    assert (tmp_path / "7.jpg").exists()
