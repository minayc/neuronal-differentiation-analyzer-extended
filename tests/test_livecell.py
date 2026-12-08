"""Tests for src/livecell.py (Phase 1b)."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from livecell import load_annotations, instance_mask  # noqa: E402


def _write_coco(tmp_path):
    coco = {
        "images": [{"id": 1, "file_name": "a.tif", "height": 20, "width": 30}],
        "annotations": [
            # square 2..8 x 2..8
            {"id": 10, "image_id": 1, "iscrowd": 0, "category_id": 1,
             "segmentation": [[2, 2, 8, 2, 8, 8, 2, 8]]},
            # rectangle x 15..25, y 5..12
            {"id": 11, "image_id": 1, "iscrowd": 0, "category_id": 1,
             "segmentation": [[15, 5, 25, 5, 25, 12, 15, 12]]},
            # crowd annotation must be ignored
            {"id": 12, "image_id": 1, "iscrowd": 1, "category_id": 1,
             "segmentation": {"counts": "abc", "size": [20, 30]}},
        ],
        "categories": [{"id": 1, "name": "cell"}],
    }
    path = tmp_path / "coco.json"
    path.write_text(json.dumps(coco))
    return path


def test_load_annotations_groups_polygons_by_file(tmp_path):
    ann = load_annotations(_write_coco(tmp_path))
    assert list(ann) == ["a.tif"]
    assert ann["a.tif"]["height"] == 20 and ann["a.tif"]["width"] == 30
    assert len(ann["a.tif"]["polygons"]) == 2          # crowd annotation skipped


def test_instance_mask_labels_each_cell(tmp_path):
    ann = load_annotations(_write_coco(tmp_path))
    mask = instance_mask(ann["a.tif"])
    assert mask.shape == (20, 30) and mask.dtype == np.int32
    assert set(np.unique(mask)) == {0, 1, 2}
    assert mask[5, 5] == 1 and mask[8, 20] == 2 and mask[0, 0] == 0


def test_instance_mask_empty_image(tmp_path):
    entry = {"height": 4, "width": 4, "polygons": []}
    assert instance_mask(entry).sum() == 0
