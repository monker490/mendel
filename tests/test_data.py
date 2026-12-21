from pathlib import Path

import pytest

from mendel.data import load_rgb


def test_load_rgb_caps_long_side(tmp_path: Path) -> None:
    image_mod = pytest.importorskip("PIL.Image")
    path = tmp_path / "wide.jpg"
    image_mod.new("RGB", (4000, 2000), color=(12, 34, 56)).save(path)
    image = load_rgb(path)
    assert max(image.size) == 1280
    assert image.size == (1280, 640)
