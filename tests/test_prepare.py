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


def test_full_val_prepare_replaces_recovered_urls_and_drops_missing(tmp_path: Path, monkeypatch) -> None:
    from mendel.data import write_jsonl
    from mendel.prepare import prepare_split_file
    from mendel.val_repair import VAL_EXCLUDED_OBJECT_IDS, VAL_URL_REPLACEMENTS

    seen: list[str] = []

    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        seen.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color=(1, 2, 3)).save(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    split = tmp_path / "val.jsonl"
    write_jsonl(
        split,
        [
            {"object_id": 38112, "image_url": "https://images.example/old.jpg", "prompt": "Describe what you see."},
            {"object_id": 64448, "image_url": "https://images.example/missing.jpg", "prompt": "Describe what you see."},
            {"object_id": 1, "image_url": "https://images.example/1.jpg", "prompt": "Describe what you see."},
        ],
    )
    records = prepare_split_file(split, tmp_path / "images", tmp_path / "manifest.jsonl")
    assert [row["object_id"] for row in records] == [38112, 1]
    assert seen == [VAL_URL_REPLACEMENTS[38112], "https://images.example/1.jpg"]
    assert 64448 in VAL_EXCLUDED_OBJECT_IDS
    assert len(VAL_URL_REPLACEMENTS) == 49
    assert len(VAL_EXCLUDED_OBJECT_IDS) == 11


def test_store_training_image_accepts_pixels_above_pillow_limit(tmp_path: Path, monkeypatch) -> None:
    from mendel.prepare import image_is_readable, store_training_image

    path = tmp_path / "big.jpg"
    Image.new("RGB", (40, 40), color=(9, 8, 7)).save(path)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    assert image_is_readable(path)
    store_training_image(path, max_side=20)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 178956970)
    with Image.open(path) as image:
        assert max(image.size) == 20


def test_materialize_records_caps_long_side(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (2000, 1000), color=(12, 34, 56)).save(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 9,
                "image_url": "https://images.example/9.jpg",
                "prompt": "Describe what you see.",
            }
        ],
        tmp_path,
    )
    assert [row["object_id"] for row in records] == [9]
    with Image.open(tmp_path / "9.jpg") as image:
        assert max(image.size) == 1280


def test_full_prepare_keeps_split_order(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color=(1, 2, 3)).save(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = materialize_records(
        [
            {
                "object_id": 3,
                "image_url": "https://images.example/3.jpg",
                "prompt": "Describe what you see.",
            },
            {
                "object_id": 1,
                "image_url": "https://images.example/1.jpg",
                "prompt": "Describe what you see.",
            },
            {
                "object_id": 2,
                "image_url": "https://images.example/2.jpg",
                "prompt": "Describe what you see.",
            },
        ],
        tmp_path,
    )
    assert [row["object_id"] for row in records] == [3, 1, 2]


def test_full_prepare_fails_when_every_download_fails(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        raise requests.HTTPError("404")

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    try:
        materialize_records(
            [
                {
                    "object_id": 1,
                    "image_url": "https://images.example/missing.jpg",
                    "prompt": "Describe what you see.",
                }
            ],
            tmp_path,
        )
    except RuntimeError as exc:
        assert "no images downloaded" in str(exc)
    else:
        raise AssertionError("expected a full prepare with no images to fail")


def test_full_prepare_fails_when_most_downloads_fail(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        if url.endswith("/1.jpg"):
            dest.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (8, 8), color=(1, 2, 3)).save(dest)
            return dest
        raise requests.HTTPError("404")

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = [
        {
            "object_id": index,
            "image_url": f"https://images.example/{index}.jpg",
            "prompt": "Describe what you see.",
        }
        for index in (1, 2, 3)
    ]
    try:
        materialize_records(records, tmp_path)
    except RuntimeError as exc:
        assert "downloaded only 1 of 3" in str(exc)
    else:
        raise AssertionError("expected a mostly failed full prepare to stop")


def test_full_prepare_fails_when_any_download_is_missing(tmp_path: Path, monkeypatch) -> None:
    def fake_download(url: str, dest: Path, timeout: int = 60) -> Path:
        if url.endswith("/20.jpg"):
            raise requests.HTTPError("404")
        dest.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8), color=(1, 2, 3)).save(dest)
        return dest

    monkeypatch.setattr("mendel.prepare.download_image", fake_download)
    records = [
        {
            "object_id": index,
            "image_url": f"https://images.example/{index}.jpg",
            "prompt": "Describe what you see.",
        }
        for index in range(1, 21)
    ]
    try:
        materialize_records(records, tmp_path)
    except RuntimeError as exc:
        assert "downloaded only 19 of 20" in str(exc)
    else:
        raise AssertionError("expected a full prepare with a missing image to stop")
