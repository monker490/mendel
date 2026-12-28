from pathlib import Path

import pytest
import requests

from mendel.data import iter_met_rows, load_rgb


def test_load_rgb_caps_long_side(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    path = tmp_path / "wide.jpg"
    image_mod.new("RGB", (4000, 2000), color=(12, 34, 56)).save(path)
    image = load_rgb(path)
    assert max(image.size) == 1280
    assert image.size == (1280, 640)


def test_iter_met_rows_retries_transient_connection_errors(monkeypatch) -> None:
    calls = {"n": 0}

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return {
                "rows": [
                    {
                        "row": {
                            "objectID": 7,
                            "primaryImage": "https://example.test/7.jpg",
                        }
                    }
                ]
            }

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.ConnectionError("Network is unreachable")
        return FakeResponse()

    monkeypatch.setattr("mendel.data.requests.get", fake_get)
    monkeypatch.setattr("mendel.data.time.sleep", lambda _seconds: None)
    rows = list(iter_met_rows(limit=1))
    assert rows == [{"objectID": 7, "primaryImage": "https://example.test/7.jpg"}]
    assert calls["n"] == 3


def test_iter_met_rows_retries_transient_http_errors(monkeypatch) -> None:
    calls = {"n": 0}

    class FakeResponse:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                error = requests.HTTPError(f"{self.status_code} error")
                error.response = self
                raise error

        def json(self) -> dict:
            return {
                "rows": [
                    {
                        "row": {
                            "objectID": 7,
                            "primaryImage": "https://example.test/7.jpg",
                        }
                    }
                ]
            }

    def fake_get(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] < 3:
            return FakeResponse(503)
        return FakeResponse(200)

    monkeypatch.setattr("mendel.data.requests.get", fake_get)
    monkeypatch.setattr("mendel.data.time.sleep", lambda _seconds: None)
    rows = list(iter_met_rows(limit=1))
    assert rows == [{"objectID": 7, "primaryImage": "https://example.test/7.jpg"}]
    assert calls["n"] == 3
