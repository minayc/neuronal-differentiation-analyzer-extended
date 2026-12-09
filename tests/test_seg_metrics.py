"""Tests for src/seg_metrics.py and src/experiment_log.py (Phase 1d)."""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from seg_metrics import (foreground_scores, instance_iou_matrix, instance_scores,  # noqa: E402
                         count_error, all_scores)
from experiment_log import log_run, COLUMNS  # noqa: E402


def _two_squares():
    gt = np.zeros((20, 20), np.int32)
    gt[2:8, 2:8] = 1
    gt[12:18, 12:18] = 2
    return gt


def test_perfect_prediction_scores_one():
    gt = _two_squares()
    s = all_scores(gt, gt)
    assert s["dice_fg"] == 1.0 and s["iou_fg"] == 1.0 and s["f1_inst"] == 1.0
    assert s["count_err"] == 0.0


def test_foreground_scores_known_values():
    gt = np.zeros((10, 10), np.int32); gt[:, :5] = 1           # 50 px
    pred = np.zeros((10, 10), np.int32); pred[:, :]  = 1        # 100 px, overlap 50
    dice, iou = foreground_scores(pred, gt)
    assert dice == pytest.approx(2 * 50 / 150) and iou == pytest.approx(0.5)


def test_merged_prediction_matches_nothing():
    gt = _two_squares()
    pred = np.zeros_like(gt); pred[2:18, 2:18] = 1              # one blob covering both
    p, r, f1 = instance_scores(pred, gt)
    assert (p, r, f1) == (0.0, 0.0, 0.0)
    assert count_error(pred, gt) == pytest.approx(-0.5)


def test_iou_matrix_shape_and_values():
    gt = _two_squares()
    pred = gt.copy(); pred[2:8, 2:5] = 0                        # first cell half missing
    iou = instance_iou_matrix(pred, gt)
    assert iou.shape == (2, 2)
    assert iou[0, 0] == pytest.approx(0.5) and iou[1, 1] == 1.0 and iou[0, 1] == 0.0


def test_empty_prediction():
    gt = _two_squares()
    s = all_scores(np.zeros_like(gt), gt)
    assert s["dice_fg"] == 0.0 and s["recall_inst"] == 0.0 and s["count_err"] == -1.0


def test_log_run_appends_rows(tmp_path):
    path = tmp_path / "experiments" / "log.csv"
    for _ in range(2):
        log_run(path, phase="t", step="s", method="m", dataset="d", split="x", n_images=3,
                params={"a": 1}, metrics={"dice": (0.5, 0.1), "f1": (0.2, 0.0)})
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 4 and list(rows[0]) == COLUMNS
    assert rows[0]["metric"] == "dice" and float(rows[0]["mean"]) == 0.5
