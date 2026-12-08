"""Tests for src/segmentation.py (Phase 1c)."""

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import segmentation as seg  # noqa: E402


@pytest.fixture
def two_cells():
    """Phase-contrast-like image: two textured blobs joined by a thin neurite."""
    rng = np.random.default_rng(0)
    img = np.full((200, 200), 120.0)
    yy, xx = np.mgrid[:200, :200]
    for cy, cx in [(60, 60), (140, 140)]:
        blob = (yy - cy) ** 2 + (xx - cx) ** 2 < 20 ** 2
        img[blob] = 120 + rng.normal(0, 40, blob.sum())
    for t in range(60, 141):                       # 3-px wide diagonal neurite
        img[t - 1:t + 2, t - 1:t + 2] = 30
    return np.clip(img, 0, 255).astype(np.uint8)


def _check_result(r, shape):
    assert r.cell_labels.shape == shape and r.cell_labels.dtype == np.int32
    assert r.soma_labels.shape == shape and r.soma_labels.dtype == np.int32
    assert r.neurite.shape == shape and r.neurite.dtype == bool


def test_watershed_legacy_matches_original_function(two_cells):
    sys.path.insert(0, str(ROOT / "src"))
    from pipeline_utils import segment_image
    r = seg.segment(two_cells, "watershed_legacy")
    _check_result(r, two_cells.shape)
    np.testing.assert_array_equal(r.cell_labels > 0, segment_image(two_cells / 255.0))


def test_classical_v2_finds_two_somas_and_a_neurite(two_cells):
    r = seg.segment(two_cells, "classical_v2")
    _check_result(r, two_cells.shape)
    assert r.soma_labels.max() == 2
    assert r.neurite[100, 100]                     # middle of the neurite
    assert r.soma_labels[60, 60] > 0 and r.soma_labels[140, 140] > 0
    assert not (r.neurite & (r.soma_labels > 0)).any()


def test_split_touching_separates_two_overlapping_discs():
    yy, xx = np.mgrid[:100, :100]
    mask = ((yy - 50) ** 2 + (xx - 35) ** 2 < 15 ** 2) | ((yy - 50) ** 2 + (xx - 62) ** 2 < 15 ** 2)
    assert seg.split_touching(mask, min_distance=10).max() == 2


def test_grow_cells_assigns_neurite_to_its_soma():
    cell = np.zeros((20, 40), bool)
    cell[5:15, 2:12] = True          # soma
    cell[9:11, 12:30] = True         # neurite attached to it
    soma = np.zeros((20, 40), np.int32)
    soma[5:15, 2:12] = 1
    cells = seg.grow_cells(cell, soma)
    assert cells.max() == 1 and cells[10, 25] == 1


def test_empty_image_gives_empty_segmentation():
    r = seg.segment(np.full((64, 64), 128, np.uint8), "classical_v2")
    assert r.cell_labels.max() == 0 and r.soma_labels.max() == 0 and not r.neurite.any()


def test_unknown_method_raises(two_cells):
    with pytest.raises(ValueError):
        seg.segment(two_cells, "magic")


def test_params_from_config_matches_config_file():
    cfg = yaml.safe_load((ROOT / "config/config_extended.yaml").read_text())
    assert cfg["segmentation"]["method"] in seg.METHODS
    assert isinstance(seg.params_from_config("classical_v2", cfg), seg.ClassicalParams)
    assert isinstance(seg.params_from_config("cellpose", cfg), seg.CellposeParams)
    assert seg.params_from_config("watershed_legacy", cfg) is None


def test_cellpose_runs_if_installed(two_cells):
    pytest.importorskip("cellpose")
    r = seg.segment(two_cells, "cellpose", seg.CellposeParams(diameter=40))
    _check_result(r, two_cells.shape)
