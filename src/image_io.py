"""
image_io.py

Image loading for the extended pipeline.

Phase-contrast TIFFs in CoND are 16-bit. The original notebook
(`notebooks/pipeline_CoND.ipynb`) read them with `cv2.IMREAD_GRAYSCALE`,
which converts them to 8-bit by dividing by 256. For low-intensity images
this leaves only a handful of grey levels (see the Phase 0 audit).

`load_image` therefore supports two modes, selected by config
(`io.bit_depth`):

- ``"full_16bit"`` (default): read the raw pixel values at their native bit
  depth, then min-max normalise to [0, 1].
- ``"legacy_8bit"``: reproduce the original notebook exactly
  (`cv2.IMREAD_GRAYSCALE`, then min-max normalise). Kept so that the
  original results can be reproduced and compared.
"""

from pathlib import Path

import numpy as np

BIT_DEPTH_MODES = ("full_16bit", "legacy_8bit")


def _read_raw(path):
    """Read an image at its native bit depth as a 2-D float32 array."""
    suffix = path.suffix.lower()
    arr = None
    if suffix in (".tif", ".tiff"):
        import tifffile
        try:
            arr = tifffile.imread(str(path))
        except ValueError:
            # e.g. LZW-compressed TIFFs (LIVECell) when `imagecodecs` is not
            # installed; Pillow decodes these natively.
            arr = None
    if arr is None:
        from PIL import Image
        with Image.open(str(path)) as img:
            arr = np.asarray(img)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 3:                       # RGB(A) -> grayscale
        arr = arr[..., :3].mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {arr.shape}: {path}")
    return arr


def _read_legacy_8bit(path):
    """Read exactly as the original notebook did (16-bit -> 8-bit via OpenCV)."""
    import cv2
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError(f"Cannot load: {path}")
    return arr.astype(np.float32)


def minmax_normalise(arr):
    """Scale an array to [0, 1]; a constant array becomes all zeros."""
    arr = np.asarray(arr, dtype=np.float32)
    lo, hi = float(arr.min()), float(arr.max())
    if hi > lo:
        return (arr - lo) / (hi - lo)
    return np.zeros_like(arr)


def load_image(path, bit_depth="full_16bit"):
    """Load a grayscale image as float32 in [0, 1].

    Parameters
    ----------
    path : str or Path
    bit_depth : {"full_16bit", "legacy_8bit"}

    Raises
    ------
    FileNotFoundError if the file does not exist.
    ValueError for an unknown mode or an unreadable image.
    """
    path = Path(path)
    if bit_depth not in BIT_DEPTH_MODES:
        raise ValueError(f"bit_depth must be one of {BIT_DEPTH_MODES}, got {bit_depth!r}")
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    raw = _read_raw(path) if bit_depth == "full_16bit" else _read_legacy_8bit(path)
    return minmax_normalise(raw)


def count_grey_levels(path, bit_depth="full_16bit"):
    """Number of distinct intensity values after loading (before normalisation).

    Used to document how much information each loading mode keeps.
    """
    path = Path(path)
    raw = _read_raw(path) if bit_depth == "full_16bit" else _read_legacy_8bit(path)
    return int(np.unique(raw).size)
