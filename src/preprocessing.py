"""Preprocessing: aspect-preserving resize, pixel normalization, colour spaces."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DEFAULT_MAX_SIDE = 512
DEFAULT_BLUR_KSIZE = 5


@dataclass
class PreprocessResult:
    resized_bgr: np.ndarray      # uint8, working-size image (BGR)
    scale: float                 # working_size / original_size (<= 1.0)
    normalized: np.ndarray       # float32 in [0, 1], same shape as resized_bgr
    gray: np.ndarray             # uint8, single channel
    rgb: np.ndarray              # uint8, for display
    hsv: np.ndarray              # uint8
    lab: np.ndarray              # uint8, computed from a lightly blurred image
    blurred_bgr: np.ndarray      # uint8, Gaussian-smoothed copy used for analysis


def resize_keep_aspect(img: np.ndarray, max_side: int = DEFAULT_MAX_SIDE):
    """Resize so the longest side is ``max_side`` (never upscales).

    Returns ``(resized_image, scale)`` where scale = new_size / old_size.
    The aspect ratio is preserved because both axes use the same scale.
    """
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale == 1.0:
        return img.copy(), 1.0
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def normalize_pixels(img_uint8: np.ndarray) -> np.ndarray:
    """Min-max normalization: uint8 [0, 255] -> float32 [0.0, 1.0]."""
    return img_uint8.astype(np.float32) / 255.0


def standardize_pixels(img_uint8: np.ndarray) -> np.ndarray:
    """Z-score normalization per channel (mean 0, std 1). Shown for demonstration."""
    f = img_uint8.astype(np.float32)
    mean = f.mean(axis=(0, 1), keepdims=True)
    std = f.std(axis=(0, 1), keepdims=True) + 1e-8
    return (f - mean) / std


def convert_color_spaces(img_bgr: np.ndarray) -> dict:
    """Return gray / RGB / HSV / LAB versions of a BGR image."""
    return {
        "gray": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY),
        "rgb": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB),
        "hsv": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV),
        "lab": cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB),
    }


def preprocess(
    img_bgr: np.ndarray,
    max_side: int = DEFAULT_MAX_SIDE,
    blur_ksize: int = DEFAULT_BLUR_KSIZE,
) -> PreprocessResult:
    """Full preprocessing chain used by the app."""
    resized, scale = resize_keep_aspect(img_bgr, max_side)
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    blurred = cv2.GaussianBlur(resized, (k, k), 0)  # suppresses JPEG noise / fabric texture
    spaces = convert_color_spaces(resized)
    lab_blurred = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    return PreprocessResult(
        resized_bgr=resized,
        scale=scale,
        normalized=normalize_pixels(resized),
        gray=spaces["gray"],
        rgb=spaces["rgb"],
        hsv=spaces["hsv"],
        lab=lab_blurred,
        blurred_bgr=blurred,
    )
