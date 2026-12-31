from pathlib import Path

import pytest
import requests

from mendel.data import (
    cache_marker,
    download_image,
    fetch_met_image_rows,
    iter_met_rows,
    load_rgb,
    primary_image_url,
)


def test_load_rgb_caps_long_side(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    path = tmp_path / "wide.jpg"
    image_mod.new("RGB", (4000, 2000), color=(12, 34, 56)).save(path)
    image = load_rgb(path)
    assert max(image.size) == 1280
    assert image.size == (1280, 640)


def test_primary_image_url_rewrites_web_large_to_original() -> None:
    assert (
        primary_image_url("https://images.metmuseum.org/CRDImages/ad/web-large/204788.jpg")
        == "https://images.metmuseum.org/CRDImages/ad/original/204788.jpg"
    )
    assert primary_image_url("  ") == ""


def _isolate_cache(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("mendel.data.MET_CACHE_PATH", tmp_path / "primary-images.jsonl")
    monkeypatch.setattr("mendel.data.MET_CACHE_DONE_PATH", tmp_path / "primary-images.done")
    monkeypatch.setattr("mendel.data.dataset_revision", lambda: "test-rev")


def test_list_met_parquet_files_prefers_catalog_shards(monkeypatch) -> None:
    class FakeApi:
        def list_repo_files(self, dataset, repo_type, revision=None):
            assert dataset == "metmuseum/openaccess"
            assert repo_type == "dataset"
            assert revision == "test-rev"
            return [
                "default/train/00000.parquet",
                "default/train/openaccess-00001-of-00052.parquet",
                "default/train/openaccess-00000-of-00052.parquet",
                "README.md",
            ]

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    monkeypatch.setattr("mendel.data.dataset_revision", lambda: "test-rev")
    from mendel.data import list_met_parquet_files

    assert list_met_parquet_files() == [
        "default/train/openaccess-00000-of-00052.parquet",
        "default/train/openaccess-00001-of-00052.parquet",
    ]


def test_fetch_met_image_rows_reads_every_parquet_shard(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
    )

    def fake_read(repo_path: str, revision: str | None = None) -> list[dict]:
        assert revision == "test-rev"
        if repo_path.endswith("00000-of-00052.parquet"):
            return [
                {"objectID": 34, "primaryImage": "https://images.example/34.jpg"},
                {"objectID": 35, "primaryImage": "https://images.example/35.jpg"},
            ]
        return [{"objectID": 37, "primaryImage": "https://images.example/37.jpg"}]

    monkeypatch.setattr("mendel.data.read_parquet_image_rows", fake_read)
    rows = fetch_met_image_rows()
    assert [row["objectID"] for row in rows] == [34, 35, 37]
    marker = cache_marker(
        [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
        "test-rev",
        3,
    )
    assert (tmp_path / "primary-images.done").read_text(encoding="utf-8").strip() == marker
    assert list(iter_met_rows()) == rows


def test_cache_is_ignored_when_parquet_shards_change(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: ["default/train/openaccess-00000-of-00052.parquet"],
    )
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda _path, _revision=None: [{"objectID": 34, "primaryImage": "https://images.example/34.jpg"}],
    )
    first = list(iter_met_rows())
    assert [row["objectID"] for row in first] == [34]
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
    )
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda path, _revision=None: (
            [{"objectID": 34, "primaryImage": "https://images.example/34.jpg"}]
            if path.endswith("00000-of-00052.parquet")
            else [{"objectID": 37, "primaryImage": "https://images.example/37.jpg"}]
        ),
    )
    rows = list(iter_met_rows())
    assert [row["objectID"] for row in rows] == [34, 37]


def test_cache_is_ignored_when_dataset_revision_changes(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: ["default/train/openaccess-00000-of-00052.parquet"],
    )
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda _path, _revision=None: [{"objectID": 34, "primaryImage": "https://images.example/34.jpg"}],
    )
    assert [row["objectID"] for row in iter_met_rows()] == [34]
    monkeypatch.setattr("mendel.data.dataset_revision", lambda: "next-rev")
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda _path, _revision=None: [{"objectID": 35, "primaryImage": "https://images.example/35.jpg"}],
    )
    assert [row["objectID"] for row in iter_met_rows()] == [35]


def test_truncated_cache_is_ignored(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    files = ["default/train/openaccess-00000-of-00052.parquet"]
    monkeypatch.setattr("mendel.data.list_met_parquet_files", lambda _revision=None: files)
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda _path, _revision=None: [
            {"objectID": 34, "primaryImage": "https://images.example/34.jpg"},
            {"objectID": 35, "primaryImage": "https://images.example/35.jpg"},
        ],
    )
    assert [row["objectID"] for row in iter_met_rows()] == [34, 35]
    (tmp_path / "primary-images.jsonl").write_text(
        '{"objectID": 34, "primaryImage": "https://images.example/34.jpg"}\n',
        encoding="utf-8",
    )
    assert [row["objectID"] for row in iter_met_rows()] == [34, 35]


def test_stale_cache_version_is_ignored(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    cache = tmp_path / "primary-images.jsonl"
    cache.write_text(
        '{"objectID": 1, "primaryImage": "https://images.example/old.jpg"}\n',
        encoding="utf-8",
    )
    (tmp_path / "primary-images.done").write_text("ok\n", encoding="utf-8")
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: ["default/train/openaccess-00000-of-00052.parquet"],
    )
    monkeypatch.setattr(
        "mendel.data.read_parquet_image_rows",
        lambda _path, _revision=None: [{"objectID": 34, "primaryImage": "https://images.example/34.jpg"}],
    )
    rows = list(iter_met_rows())
    assert [row["objectID"] for row in rows] == [34]


def test_iter_met_rows_limit_stops_after_image_rows(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda _revision=None: [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
    )

    def fake_read(repo_path: str, revision: str | None = None) -> list[dict]:
        assert revision == "test-rev"
        if repo_path.endswith("00000-of-00052.parquet"):
            return [
                {"objectID": 34, "primaryImage": "https://images.example/34.jpg"},
                {"objectID": 37, "primaryImage": "https://images.example/37.jpg"},
            ]
        raise AssertionError("limit should stop before the second shard")

    monkeypatch.setattr("mendel.data.read_parquet_image_rows", fake_read)
    rows = list(iter_met_rows(limit=2))
    assert [row["objectID"] for row in rows] == [34, 37]
    assert not (tmp_path / "primary-images.done").exists()


def test_read_parquet_image_rows_skips_blank_urls(monkeypatch) -> None:
    class FakeColumn:
        def __init__(self, values):
            self._values = values

        def to_pylist(self):
            return list(self._values)

    class FakeTable:
        def column(self, name):
            if name == "Object ID":
                return FakeColumn([1, 34, 35])
            return FakeColumn(["", "https://images.metmuseum.org/CRDImages/ad/web-large/204788.jpg", None])

    class FakeParquetFile:
        def __init__(self, handle) -> None:
            self.handle = handle

        @property
        def schema(self):
            class Schema:
                names = ["Object ID", "url"]

            return Schema()

        def read(self, columns):
            assert columns == ["Object ID", "url"]
            return FakeTable()

    class FakeFS:
        def open(self, path, mode):
            class Handle:
                def __enter__(self_inner):
                    return self_inner

                def __exit__(self_inner, *args):
                    return None

            return Handle()

    monkeypatch.setattr("pyarrow.parquet.ParquetFile", FakeParquetFile)
    monkeypatch.setattr("huggingface_hub.HfFileSystem", FakeFS)
    monkeypatch.setattr("mendel.data.dataset_revision", lambda: "test-rev")
    from mendel.data import read_parquet_image_rows

    rows = read_parquet_image_rows("default/train/00000.parquet")
    assert rows == [
        {
            "objectID": 34,
            "primaryImage": "https://images.metmuseum.org/CRDImages/ad/original/204788.jpg",
        }
    ]


def test_read_parquet_image_rows_keeps_public_domain_catalog_urls(monkeypatch) -> None:
    class FakeColumn:
        def __init__(self, values):
            self._values = values

        def to_pylist(self):
            return list(self._values)

    class FakeTable:
        num_rows = 3

        def column(self, name):
            if name == "objectID":
                return FakeColumn([34, 35, 36])
            if name == "isPublicDomain":
                return FakeColumn([True, False, True])
            return FakeColumn(
                [
                    "https://images.metmuseum.org/CRDImages/ad/original/204788.jpg",
                    "https://images.metmuseum.org/CRDImages/ad/original/secret.jpg",
                    "",
                ]
            )

    class FakeParquetFile:
        def __init__(self, handle) -> None:
            self.handle = handle

        @property
        def schema(self):
            class Schema:
                names = ["objectID", "primaryImage", "isPublicDomain"]

            return Schema()

        def read(self, columns):
            assert columns == ["objectID", "primaryImage", "isPublicDomain"]
            return FakeTable()

    class FakeFS:
        def open(self, path, mode):
            assert path == (
                "datasets/metmuseum/openaccess@test-rev/"
                "default/train/openaccess-00000-of-00052.parquet"
            )

            class Handle:
                def __enter__(self_inner):
                    return self_inner

                def __exit__(self_inner, *args):
                    return None

            return Handle()

    monkeypatch.setattr("pyarrow.parquet.ParquetFile", FakeParquetFile)
    monkeypatch.setattr("huggingface_hub.HfFileSystem", FakeFS)
    monkeypatch.setattr("mendel.data.dataset_revision", lambda: "test-rev")
    from mendel.data import read_parquet_image_rows

    rows = read_parquet_image_rows("default/train/openaccess-00000-of-00052.parquet")
    assert rows == [
        {
            "objectID": 34,
            "primaryImage": "https://images.metmuseum.org/CRDImages/ad/original/204788.jpg",
        }
    ]


def test_download_image_retries_transient_errors(monkeypatch, tmp_path: Path) -> None:
    calls = {"n": 0}

    class FakeResponse:
        def __init__(self, status_code: int, content: bytes = b"jpeg") -> None:
            self.status_code = status_code
            self.content = content

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                error = requests.HTTPError(f"{self.status_code}")
                error.response = self
                raise error

    def fake_get(url, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(503)
        return FakeResponse(200, b"ok-image")

    monkeypatch.setattr("mendel.data.requests.get", fake_get)
    monkeypatch.setattr("mendel.data.time.sleep", lambda _seconds: None)
    dest = tmp_path / "34.jpg"
    download_image("https://images.example/34.jpg", dest)
    assert calls["n"] == 2
    assert dest.read_bytes() == b"ok-image"
    assert not (tmp_path / "34.jpg.part").exists()


def test_download_image_retries_forbidden_responses(monkeypatch, tmp_path: Path) -> None:
    calls = {"n": 0}

    class FakeResponse:
        def __init__(self, status_code: int, content: bytes = b"jpeg") -> None:
            self.status_code = status_code
            self.content = content

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                error = requests.HTTPError(f"{self.status_code}")
                error.response = self
                raise error

    def fake_get(url, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeResponse(403)
        return FakeResponse(200, b"ok-image")

    monkeypatch.setattr("mendel.data.requests.get", fake_get)
    monkeypatch.setattr("mendel.data.time.sleep", lambda _seconds: None)
    dest = tmp_path / "35.jpg"
    download_image("https://images.example/35.jpg", dest)
    assert calls["n"] == 2
    assert dest.read_bytes() == b"ok-image"
