"""Image statistics and foreground/background estimates."""
from __future__ import annotations

import numpy as np


def mean_brightness(gray: np.ndarray) -> float:
    """Mean pixel value of the grayscale image, on a 0 (black) to 255 (white) scale."""
    return float(gray.mean())


def foreground_background_percentages(mask: np.ndarray):
    """Share of pixels inside / outside the estimated garment mask (in %)."""
    fg = 100.0 * np.count_nonzero(mask) / mask.size
    return float(fg), float(100.0 - fg)


def scale_bbox(bbox, scale: float):
    """Convert a working-size bbox back to original-image pixel coordinates."""
    if bbox is None:
        return None
    x, y, w, h = bbox
    inv = 1.0 / scale
    return (int(round(x * inv)), int(round(y * inv)), int(round(w * inv)), int(round(h * inv)))
