from pathlib import Path

import pytest

from mendel.data import fetch_met_image_rows, iter_met_rows, load_rgb, primary_image_url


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


def test_list_met_parquet_files_prefers_catalog_shards(monkeypatch) -> None:
    class FakeApi:
        def list_repo_files(self, dataset, repo_type):
            assert dataset == "metmuseum/openaccess"
            assert repo_type == "dataset"
            return [
                "default/train/00000.parquet",
                "default/train/openaccess-00001-of-00052.parquet",
                "default/train/openaccess-00000-of-00052.parquet",
                "README.md",
            ]

    monkeypatch.setattr("huggingface_hub.HfApi", FakeApi)
    from mendel.data import list_met_parquet_files

    assert list_met_parquet_files() == [
        "default/train/openaccess-00000-of-00052.parquet",
        "default/train/openaccess-00001-of-00052.parquet",
    ]


def test_fetch_met_image_rows_reads_every_parquet_shard(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda: [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
    )

    def fake_read(repo_path: str) -> list[dict]:
        if repo_path.endswith("00000-of-00052.parquet"):
            return [
                {"objectID": 34, "primaryImage": "https://images.example/34.jpg"},
                {"objectID": 35, "primaryImage": "https://images.example/35.jpg"},
            ]
        return [{"objectID": 37, "primaryImage": "https://images.example/37.jpg"}]

    monkeypatch.setattr("mendel.data.read_parquet_image_rows", fake_read)
    rows = fetch_met_image_rows()
    assert [row["objectID"] for row in rows] == [34, 35, 37]
    assert (tmp_path / "primary-images.done").exists()
    assert list(iter_met_rows()) == rows


def test_iter_met_rows_limit_stops_after_image_rows(monkeypatch, tmp_path: Path) -> None:
    _isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "mendel.data.list_met_parquet_files",
        lambda: [
            "default/train/openaccess-00000-of-00052.parquet",
            "default/train/openaccess-00001-of-00052.parquet",
        ],
    )

    def fake_read(repo_path: str) -> list[dict]:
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
    from mendel.data import read_parquet_image_rows

    rows = read_parquet_image_rows("default/train/openaccess-00000-of-00052.parquet")
    assert rows == [
        {
            "objectID": 34,
            "primaryImage": "https://images.metmuseum.org/CRDImages/ad/original/204788.jpg",
        }
    ]
