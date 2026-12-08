"""
preprocessing.py

One preprocessing path for every consumer (experiments, figures and the app),
so that the features a model is trained on are computed exactly like the
features it sees at prediction time.

The parameters default to those of the original notebook
(`notebooks/pipeline_CoND.ipynb`, Module 1):
resize (bilinear) -> uint8 -> CLAHE (clip 2.0, 8x8 tiles) -> 3x3 Gaussian blur.

With ``bit_depth="legacy_8bit"`` this function reproduces the stored files in
`data/preprocessed_CoND/` (identical, or at most 1 grey level off in a few
pixels because of OpenCV version differences; see tests/test_preprocessing.py).
"""

from dataclasses import dataclass, asdict

import numpy as np

try:                                   # imported as package (app, scripts)
    from .image_io import load_image
except ImportError:                    # imported with src/ on sys.path (tests)
    from image_io import load_image


@dataclass(frozen=True)
class PreprocessParams:
    target_h: int = 200
    target_w: int = 200
    clahe_clip_limit: float = 2.0
    clahe_tile: int = 8
    blur_kernel: int = 3          # odd size of the Gaussian kernel; 0 = no blur

    @classmethod
    def from_config(cls, cfg):
        """Build from the `preprocessing` section of a YAML config (dict)."""
        section = (cfg or {}).get("preprocessing", {})
        size = section.get("target_size", [cls.target_h, cls.target_w])
        return cls(
            target_h=int(size[0]),
            target_w=int(size[1]),
            clahe_clip_limit=float(section.get("clahe_clip_limit", cls.clahe_clip_limit)),
            clahe_tile=int(section.get("clahe_tile", cls.clahe_tile)),
            blur_kernel=int(section.get("blur_kernel", cls.blur_kernel)),
        )

    def as_dict(self):
        return asdict(self)


def preprocess(img_float, params=PreprocessParams()):
    """Preprocess a float image in [0, 1] and return a uint8 array.

    resize -> scale to uint8 -> CLAHE -> Gaussian blur.
    """
    import cv2

    img = np.asarray(img_float, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {img.shape}")
    img = cv2.resize(img, (params.target_w, params.target_h), interpolation=cv2.INTER_LINEAR)
    img_uint8 = (img * 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=params.clahe_clip_limit,
                            tileGridSize=(params.clahe_tile, params.clahe_tile))
    img_uint8 = clahe.apply(img_uint8)
    if params.blur_kernel:
        k = params.blur_kernel
        img_uint8 = cv2.GaussianBlur(img_uint8, (k, k), 0)
    return img_uint8


def load_and_preprocess(path, bit_depth="full_16bit", params=PreprocessParams()):
    """Load an image from disk and preprocess it in one call."""
    return preprocess(load_image(path, bit_depth=bit_depth), params)
