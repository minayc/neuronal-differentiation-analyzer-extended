"""Tests for src/image_io.py (Phase 1a)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from image_io import load_image, minmax_normalise, count_grey_levels  # noqa: E402


@pytest.fixture
def low_range_16bit_tif(tmp_path):
    """16-bit TIFF whose values (200..1700) would collapse to 7 levels in 8-bit."""
    arr = np.linspace(200, 1700, 200 * 200).reshape(200, 200).astype(np.uint16)
    path = tmp_path / "low_range.tif"
    tifffile.imwrite(str(path), arr)
    return path, arr


def test_full_16bit_keeps_all_levels(low_range_16bit_tif):
    path, arr = low_range_16bit_tif
    assert count_grey_levels(path, "full_16bit") == np.unique(arr).size


def test_legacy_8bit_collapses_levels(low_range_16bit_tif):
    """Documents the original bug: 16-bit -> 8-bit leaves only a few levels."""
    path, _ = low_range_16bit_tif
    assert count_grey_levels(path, "legacy_8bit") <= 8


def test_load_image_returns_float_in_unit_range(low_range_16bit_tif):
    path, _ = low_range_16bit_tif
    for mode in ("full_16bit", "legacy_8bit"):
        img = load_image(path, bit_depth=mode)
        assert img.dtype == np.float32
        assert img.shape == (200, 200)
        assert img.min() == 0.0 and img.max() == 1.0


def test_load_image_png_and_rgb(tmp_path):
    rgb = np.zeros((50, 60, 3), dtype=np.uint8)
    rgb[10:20, 10:20] = 255
    path = tmp_path / "rgb.png"
    Image.fromarray(rgb).save(path)
    img = load_image(path)
    assert img.shape == (50, 60)
    assert img.max() == 1.0


def test_load_image_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.tif")


def test_load_image_unknown_mode_raises(low_range_16bit_tif):
    path, _ = low_range_16bit_tif
    with pytest.raises(ValueError):
        load_image(path, bit_depth="12bit")


def test_minmax_normalise_constant_array_is_zero():
    out = minmax_normalise(np.full((5, 5), 7.0))
    assert np.all(out == 0.0)


def test_load_image_lzw_tiff_falls_back_to_pillow(tmp_path):
    """LIVECell TIFFs are LZW-compressed; they must load without `imagecodecs`."""
    arr = (np.arange(64 * 64).reshape(64, 64) % 251).astype(np.uint8)
    path = tmp_path / "lzw.tif"
    Image.fromarray(arr).save(path, compression="tiff_lzw")
    img = load_image(path)
    assert img.shape == (64, 64)
    assert img.max() == 1.0
