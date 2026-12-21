from pathlib import Path

import requests

from mendel.prepare import materialize_records


def test_materialize_records_strips_urls_after_download(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-image")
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
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fake-image")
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
