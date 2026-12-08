"""
segmentation.py

Segmentation methods for Phase 1, selectable by name (config key
`segmentation.method`). Every method takes a preprocessed uint8 image and
returns a `Segmentation`:

- ``cell_labels``  int32 instance labels of whole cells (soma + neurites), 0 = background
- ``soma_labels``  int32 instance labels of somas (cell bodies), 0 = background
- ``neurite``      bool mask of neurite pixels (cell minus soma)

Methods
-------
``watershed_legacy``
    The original capstone segmentation (`pipeline_utils.segment_image`),
    unchanged. It produces one binary mask; every connected region is treated
    as a soma and the whole mask is skeletonised for neurites, exactly as the
    original feature extraction did.
``classical_v2``
    Improved classical pipeline: whole-cell foreground from local texture,
    somas as the thick part of the foreground (morphological opening removes
    thin neurites), touching somas split by a distance-transform watershed,
    whole cells grown from the somas, neurites = cell minus soma.
``cellpose``
    Pretrained Cellpose model (whole cells), followed by the same
    soma / neurite split as ``classical_v2``. Heavy (PyTorch): offline only,
    never imported by the app.
"""

from dataclasses import dataclass, asdict

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology
from skimage.feature import peak_local_max
from skimage.segmentation import relabel_sequential, watershed

METHODS = ("watershed_legacy", "classical_v2", "cellpose")


@dataclass
class Segmentation:
    cell_labels: np.ndarray
    soma_labels: np.ndarray
    neurite: np.ndarray


@dataclass(frozen=True)
class ClassicalParams:
    texture_window: int = 7          # side of the local-std window (px)
    threshold_scale: float = 1.0     # multiplies the Otsu threshold on local std
    min_cell_area: int = 150         # smaller foreground objects are noise (px)
    fill_holes_area: int = 300       # holes smaller than this are filled (px)
    soma_radius: int = 5             # opening radius; thinner structures are neurites (px)
    min_soma_area: int = 80          # smaller "somas" are discarded (px)
    soma_min_distance: int = 12      # min distance between soma centres when splitting (px)


@dataclass(frozen=True)
class CellposeParams:
    model_type: str = "cyto"         # "cyto" was not trained on LIVECell; "cyto3" probably was
    diameter: float = 30.0           # expected cell diameter in pixels (0 = let Cellpose estimate)
    soma_radius: int = 5
    min_soma_area: int = 80
    soma_min_distance: int = 12


# ---------------------------------------------------------------- legacy

def watershed_legacy(img_uint8):
    """Original capstone segmentation, unchanged (see pipeline_utils.segment_image)."""
    try:
        from .pipeline_utils import segment_image
    except ImportError:
        from pipeline_utils import segment_image
    binary = segment_image(img_uint8.astype(np.float32) / 255.0)
    regions = measure.label(binary).astype(np.int32)
    return Segmentation(cell_labels=regions, soma_labels=regions.copy(), neurite=binary.copy())


# ---------------------------------------------------------------- shared helpers

def _remove_small_objects(mask, min_size):
    """Remove objects with fewer than `min_size` pixels (works across scikit-image versions)."""
    try:
        return morphology.remove_small_objects(mask, max_size=min_size - 1)
    except TypeError:
        return morphology.remove_small_objects(mask, min_size=min_size)


def _remove_small_holes(mask, area):
    """Fill holes with fewer than `area` pixels (works across scikit-image versions)."""
    try:
        return morphology.remove_small_holes(mask, max_size=area - 1)
    except TypeError:
        return morphology.remove_small_holes(mask, area_threshold=area)


def split_soma_neurite(cell_mask, soma_radius, min_soma_area, soma_min_distance):
    """Split a whole-cell mask into soma instances and neurite pixels.

    Somas are what survives a morphological opening with a disk of
    `soma_radius` (thin processes do not). Touching somas are separated by a
    watershed on the distance transform.
    """
    cell_mask = np.asarray(cell_mask, dtype=bool)
    soma_mask = ndi.binary_opening(cell_mask, structure=morphology.disk(soma_radius))
    soma_mask = _remove_small_objects(soma_mask, min_soma_area)
    soma_labels = split_touching(soma_mask, soma_min_distance)
    neurite = cell_mask & (soma_labels == 0)
    return soma_labels, neurite


def split_touching(mask, min_distance):
    """Instance labels for a binary mask; touching blobs split by distance watershed."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)
    distance = ndi.distance_transform_edt(mask)
    components = measure.label(mask)
    coords = peak_local_max(distance, min_distance=min_distance, labels=components,
                            exclude_border=False)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(-distance, markers, mask=mask)
    # components that received no marker keep their own label
    missing = mask & (labels == 0)
    if missing.any():
        extra = measure.label(missing)
        extra[extra > 0] += labels.max()
        labels = np.where(missing, extra, labels)
    return _relabel(labels)


def _relabel(labels):
    """Consecutive labels 1..n, int32."""
    out, _, _ = relabel_sequential(np.asarray(labels).astype(np.int32))
    return out.astype(np.int32)


def grow_cells(cell_mask, soma_labels):
    """Whole-cell instances: each foreground pixel joins the nearest soma
    within its connected component; components without a soma become their
    own cell."""
    cell_mask = np.asarray(cell_mask, dtype=bool)
    if not cell_mask.any():
        return np.zeros(cell_mask.shape, dtype=np.int32)
    if soma_labels.max() == 0:
        return _relabel(measure.label(cell_mask))
    distance = ndi.distance_transform_edt(soma_labels == 0)
    cells = watershed(distance, soma_labels, mask=cell_mask)
    orphan = cell_mask & (cells == 0)
    if orphan.any():
        extra = measure.label(orphan)
        extra[extra > 0] += cells.max()
        cells = np.where(orphan, extra, cells)
    return _relabel(cells)


# ---------------------------------------------------------------- classical_v2

def foreground_mask(img_uint8, p=ClassicalParams()):
    """Cells vs background from local texture (phase-contrast background is flat)."""
    img = img_uint8.astype(np.float32) / 255.0
    mean = ndi.uniform_filter(img, p.texture_window)
    mean_sq = ndi.uniform_filter(img * img, p.texture_window)
    local_std = np.sqrt(np.clip(mean_sq - mean * mean, 0, None))
    thresh = filters.threshold_otsu(local_std) * p.threshold_scale
    mask = local_std > thresh
    # local std spreads every structure by about half a window on each side;
    # shrink back so thin neurites stay thin and are not mistaken for somas
    half = p.texture_window // 2
    if half > 0:
        mask = ndi.binary_erosion(mask, structure=morphology.disk(half))
    mask = _remove_small_objects(mask, p.min_cell_area)
    mask = _remove_small_holes(mask, p.fill_holes_area)
    return mask


def classical_v2(img_uint8, p=ClassicalParams()):
    cell_mask = foreground_mask(img_uint8, p)
    soma_labels, neurite = split_soma_neurite(cell_mask, p.soma_radius, p.min_soma_area,
                                              p.soma_min_distance)
    cell_labels = grow_cells(cell_mask, soma_labels)
    return Segmentation(cell_labels=cell_labels, soma_labels=soma_labels, neurite=neurite)


# ---------------------------------------------------------------- cellpose

_CELLPOSE_CACHE = {}


def cellpose(img_uint8, p=CellposeParams()):
    """Pretrained Cellpose (offline only). Requires `pip install "cellpose<4"`."""
    from cellpose import models   # heavy import, deliberately lazy
    if p.model_type not in _CELLPOSE_CACHE:
        _CELLPOSE_CACHE[p.model_type] = models.CellposeModel(gpu=False, model_type=p.model_type)
    model = _CELLPOSE_CACHE[p.model_type]
    masks, _, _ = model.eval(img_uint8, diameter=p.diameter or None, channels=[0, 0])
    cell_labels = _relabel(np.asarray(masks))
    soma_labels, neurite = split_soma_neurite(cell_labels > 0, p.soma_radius, p.min_soma_area,
                                              p.soma_min_distance)
    return Segmentation(cell_labels=cell_labels, soma_labels=soma_labels, neurite=neurite)


# ---------------------------------------------------------------- dispatcher

def params_from_config(method, cfg):
    """Build the parameter object for `method` from `segmentation.<method>` in a config dict."""
    section = ((cfg or {}).get("segmentation", {}) or {}).get(method, {}) or {}
    if method == "classical_v2":
        return ClassicalParams(**section)
    if method == "cellpose":
        return CellposeParams(**section)
    return None


def segment(img_uint8, method="classical_v2", params=None):
    """Run a segmentation method by name."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "watershed_legacy":
        return watershed_legacy(img_uint8)
    if method == "classical_v2":
        return classical_v2(img_uint8, params or ClassicalParams())
    return cellpose(img_uint8, params or CellposeParams())


def params_as_dict(params):
    return asdict(params) if params is not None else {}
