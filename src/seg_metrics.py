"""
seg_metrics.py

Segmentation metrics against ground-truth instance masks (Phase 1d).

- Pixel level (cells vs background): Dice and IoU of the foreground.
- Instance level: a predicted cell matches a ground-truth cell when their IoU
  is above 0.5 (at that threshold each cell can match at most one other cell,
  so no assignment algorithm is needed). Precision, recall and F1 follow.
- Cell-count error: (predicted - true) / true.
"""

import numpy as np


def foreground_scores(pred_labels, gt_labels):
    p = np.asarray(pred_labels) > 0
    g = np.asarray(gt_labels) > 0
    inter = np.logical_and(p, g).sum()
    total = p.sum() + g.sum()
    union = np.logical_or(p, g).sum()
    dice = 2.0 * inter / total if total else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)


def instance_iou_matrix(pred_labels, gt_labels):
    """IoU between every predicted and every ground-truth instance.

    Returns an array of shape (n_pred, n_gt); labels must be 1..n (0 = background).
    """
    pred = np.asarray(pred_labels, dtype=np.int64).ravel()
    gt = np.asarray(gt_labels, dtype=np.int64).ravel()
    n_pred, n_gt = int(pred.max()), int(gt.max())
    if n_pred == 0 or n_gt == 0:
        return np.zeros((n_pred, n_gt))
    joint = np.bincount(pred * (n_gt + 1) + gt, minlength=(n_pred + 1) * (n_gt + 1))
    joint = joint.reshape(n_pred + 1, n_gt + 1)
    inter = joint[1:, 1:].astype(float)
    area_pred = joint[1:, :].sum(axis=1, keepdims=True)
    area_gt = joint[:, 1:].sum(axis=0, keepdims=True)
    union = area_pred + area_gt - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def instance_scores(pred_labels, gt_labels, iou_threshold=0.5):
    """Precision, recall and F1 of instance matching at IoU > threshold."""
    iou = instance_iou_matrix(pred_labels, gt_labels)
    n_pred, n_gt = iou.shape
    tp = int((iou > iou_threshold).sum()) if iou.size else 0
    precision = tp / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    recall = tp / n_gt if n_gt else (1.0 if n_pred == 0 else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return float(precision), float(recall), float(f1)


def count_error(pred_labels, gt_labels):
    """Relative error in the number of cells: (predicted - true) / true."""
    n_pred = len(np.unique(pred_labels[np.asarray(pred_labels) > 0]))
    n_gt = len(np.unique(gt_labels[np.asarray(gt_labels) > 0]))
    return float((n_pred - n_gt) / n_gt) if n_gt else float(n_pred)


def all_scores(pred_labels, gt_labels):
    dice, iou = foreground_scores(pred_labels, gt_labels)
    precision, recall, f1 = instance_scores(pred_labels, gt_labels)
    return {"dice_fg": dice, "iou_fg": iou, "precision_inst": precision,
            "recall_inst": recall, "f1_inst": f1, "count_err": count_error(pred_labels, gt_labels)}
