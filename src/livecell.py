"""
livecell.py

Ground-truth masks from LIVECell (Edlund et al., 2021, Nature Methods;
CC BY-NC 4.0) for evaluating segmentation on SH-SY5Y phase-contrast images.

LIVECell annotations are COCO-style polygons, one per cell. Each polygon
outlines the whole cell; there is no separate soma / neurite label.

The data are downloaded by scripts/download_livecell.py into
data/external/livecell/ and are not part of this repository.
"""

import json
from pathlib import Path

import numpy as np
from skimage.draw import polygon as draw_polygon


def load_annotations(json_path):
    """Read a LIVECell COCO json.

    Returns a dict: file_name -> {"height", "width", "polygons"}, where
    "polygons" is a list (one item per cell) of lists of flat [x1, y1, x2, y2, ...]
    coordinate arrays.
    """
    with open(json_path) as f:
        coco = json.load(f)
    images = coco["images"]
    annotations = coco["annotations"]
    if isinstance(images, dict):
        images = list(images.values())
    if isinstance(annotations, dict):
        annotations = list(annotations.values())

    by_id = {im["id"]: {"file_name": im["file_name"], "height": im["height"],
                        "width": im["width"], "polygons": []} for im in images}
    for ann in annotations:
        seg = ann.get("segmentation")
        if not isinstance(seg, list) or ann.get("iscrowd", 0):
            continue                       # RLE / crowd annotations are not used
        by_id[ann["image_id"]]["polygons"].append(seg)
    return {v["file_name"]: v for v in by_id.values()}


def instance_mask(entry):
    """Rasterise one image's polygons into an int32 label image (0 = background).

    Where two cells overlap, the later annotation wins.
    """
    h, w = entry["height"], entry["width"]
    labels = np.zeros((h, w), dtype=np.int32)
    for k, parts in enumerate(entry["polygons"], start=1):
        for flat in parts:
            xy = np.asarray(flat, dtype=float).reshape(-1, 2)
            if len(xy) < 3:
                continue
            rr, cc = draw_polygon(xy[:, 1], xy[:, 0], shape=(h, w))
            labels[rr, cc] = k
    return labels
