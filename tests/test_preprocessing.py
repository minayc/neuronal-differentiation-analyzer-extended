"""Tests for src/preprocessing.py and scripts/select_sample.py (Phase 1a)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from preprocessing import PreprocessParams, preprocess, load_and_preprocess  # noqa: E402
from select_sample import select_sample  # noqa: E402

STORED = [  # (raw TIFF, PNG written by the original notebook)
    ("data/CoND/differentiated/ph001.tif", "data/preprocessed_CoND/differentiated_ph001_pre.png"),
    ("data/CoND/undifferentiated/ph530.tif", "data/preprocessed_CoND/undifferentiated_ph530_pre.png"),
    ("data/CoND/time_course/ratio_data_dish1/0day/ph001.tif", "data/preprocessed_CoND/d1_t00_ph001_pre.png"),
]


@pytest.mark.parametrize("raw, stored", STORED)
def test_legacy_mode_reproduces_original_notebook(raw, stored):
    """legacy_8bit + default params must reproduce the notebook's stored output.

    Allowed: at most 1 grey level difference in under 0.1% of pixels, which
    comes from OpenCV version differences (the notebook ran OpenCV 4.9).
    """
    if not (ROOT / raw).exists() or not (ROOT / stored).exists():
        pytest.skip("CoND data not present")
    ours = load_and_preprocess(ROOT / raw, bit_depth="legacy_8bit")
    theirs = np.array(Image.open(ROOT / stored))
    diff = np.abs(ours.astype(int) - theirs.astype(int))
    assert diff.max() <= 1
    assert (diff > 0).mean() < 0.001


def test_preprocess_output_shape_and_dtype():
    img = np.random.default_rng(0).random((120, 90)).astype(np.float32)
    out = preprocess(img, PreprocessParams(target_h=200, target_w=200))
    assert out.shape == (200, 200)
    assert out.dtype == np.uint8


def test_preprocess_rejects_non_2d():
    with pytest.raises(ValueError):
        preprocess(np.zeros((10, 10, 3), dtype=np.float32))


def test_params_from_config_reads_values():
    cfg = {"preprocessing": {"target_size": [128, 64], "clahe_clip_limit": 1.5,
                             "clahe_tile": 4, "blur_kernel": 0}}
    p = PreprocessParams.from_config(cfg)
    assert (p.target_h, p.target_w, p.clahe_clip_limit, p.clahe_tile, p.blur_kernel) == (128, 64, 1.5, 4, 0)


def test_params_from_empty_config_uses_notebook_defaults():
    assert PreprocessParams.from_config({}) == PreprocessParams()


def test_select_sample_is_deterministic_and_one_per_day():
    images = pd.DataFrame([{"path": f"d{dish}/day{day}/img{k}.tif", "dish": dish, "day": day}
                           for dish in (1, 2) for day in (0, 2, 4) for k in range(5)])
    a = select_sample(images, seed=42)
    b = select_sample(images, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert sorted(a["day"].tolist()) == [0, 2, 4]
