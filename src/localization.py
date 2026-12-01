"""Garment localization using traditional image processing.

Default method ("color_distance")
---------------------------------
1. Assume the image border is mostly background and take its median colour
   (in CIELAB space, where distances roughly match perceived colour difference).
2. For every pixel compute its colour distance to that background colour.
3. Threshold the distance map with Otsu's method (with a minimum floor so
   noise is not mistaken for a garment).
4. Clean the binary mask with morphological closing/opening.
5. Keep the largest connected region (plus other big regions, e.g. separate
   sleeves) and take its bounding rectangle. Large enclosed holes (e.g. the
   gap between an arm and the torso) are kept as background.

Alternative method ("grabcut")
------------------------------
OpenCV's GrabCut, initialised with a rectangle inset from the image border.
If GrabCut fails on an image, the code falls back to the colour-distance
method and adds a warning.

Both are heuristics. They work best on a plain, evenly lit background and fail
on cluttered scenes, strong shadows, and garments coloured like the background.
This is an *estimate*, not semantic segmentation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .preprocessing import PreprocessResult

BBox = Tuple[int, int, int, int]  # x, y, w, h

DEFAULT_MIN_DELTA = 12.0      # minimum colour distance counted as "different from background"
BORDER_FRACTION = 0.04        # border strip thickness used to sample the background
COMPLEX_BG_SPREAD = 18.0      # border colour spread above this => background not uniform
LOW_CONTRAST_DELTA = 25.0     # mean garment distance below this => similar to background
MIN_AREA_FRACTION = 0.01      # regions smaller than 1% of the image are ignored
KEEP_FRACTION = 0.10          # keep regions >= 10% of the largest one (e.g. sleeves)
MIN_HOLE_FRACTION = 0.005     # holes smaller than 0.5% of the image are filled in

METHODS = ("color_distance", "grabcut")


@dataclass
class LocalizationResult:
    mask: np.ndarray                      # uint8 {0, 255}, same size as working image
    bbox: Optional[BBox]                  # (x, y, w, h) in working-image pixels, or None
    method: str
    threshold: Optional[float]            # colour-distance threshold (color_distance only)
    background_bgr: Tuple[int, int, int]  # estimated background colour
    border_spread: float                  # how uniform the border is (lower = more uniform)
    distance_map: np.ndarray              # float32 colour-distance map
    warnings: List[str] = field(default_factory=list)


def estimate_background_color(lab: np.ndarray, border_frac: float = BORDER_FRACTION):
    """Median LAB colour of the border strips, plus how much the border varies."""
    h, w = lab.shape[:2]
    b = max(2, int(round(min(h, w) * border_frac)))
    border = np.vstack(
        [
            lab[:b].reshape(-1, 3),
            lab[-b:].reshape(-1, 3),
            lab[:, :b].reshape(-1, 3),
            lab[:, -b:].reshape(-1, 3),
        ]
    ).astype(np.float32)
    bg = np.median(border, axis=0)
    spread = float(np.median(np.linalg.norm(border - bg, axis=1)))
    return bg, spread


def color_distance_map(lab: np.ndarray, bg_lab: np.ndarray) -> np.ndarray:
    """Euclidean distance of every pixel to the background colour in LAB space."""
    return np.linalg.norm(lab.astype(np.float32) - bg_lab.astype(np.float32), axis=2)


def threshold_distance(dist: np.ndarray, min_delta: float = DEFAULT_MIN_DELTA):
    """Otsu threshold on the distance map, floored at ``min_delta``."""
    d8 = np.clip(dist, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(float(otsu), float(min_delta))
    return (dist > t).astype(np.uint8) * 255, t


def grabcut_mask(img_bgr: np.ndarray, margin_frac: float = 0.05, iterations: int = 5):
    """Foreground mask from GrabCut, initialised with an inset rectangle."""
    h, w = img_bgr.shape[:2]
    mx, my = int(w * margin_frac), int(h * margin_frac)
    rect = (mx, my, w - 2 * mx, h - 2 * my)
    gc_mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, gc_mask, rect, bgd, fgd, iterations, cv2.GC_INIT_WITH_RECT)
    return np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Close small holes, then remove small specks (kernel scales with image size)."""
    h, w = mask.shape[:2]
    k = max(3, int(min(h, w) * 0.02)) | 1  # force odd
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=1)
    return out


def select_garment(mask: np.ndarray):
    """Pick the garment contour(s) from a binary mask.

    Keeps the largest outer contour plus other big ones, fills them, then
    carves large interior holes back out as background.

    Returns ``(filled_mask, bbox)`` or ``None`` if nothing garment-sized exists.
    """
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hier is None:
        return None
    hier = hier[0]
    outer = [i for i in range(len(contours)) if hier[i][3] == -1]
    areas = {i: cv2.contourArea(contours[i]) for i in outer}
    largest = max(areas.values())
    if largest < MIN_AREA_FRACTION * mask.size:
        return None
    kept = [i for i in outer if areas[i] >= KEEP_FRACTION * largest]

    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [contours[i] for i in kept], -1, 255, thickness=cv2.FILLED)

    # carve real holes (e.g. gap between arm and torso) back out
    holes = [
        contours[j]
        for j in range(len(contours))
        if hier[j][3] in kept
        and cv2.contourArea(contours[j]) >= MIN_HOLE_FRACTION * mask.size
    ]
    cv2.drawContours(filled, holes, -1, 0, thickness=cv2.FILLED)

    x, y, w, h = cv2.boundingRect(np.vstack([contours[i] for i in kept]))
    return filled, (int(x), int(y), int(w), int(h))


def localize_garment(
    prep: PreprocessResult,
    method: str = "color_distance",
    min_delta: float = DEFAULT_MIN_DELTA,
) -> LocalizationResult:
    """Estimate the garment mask and bounding box on the working-size image."""
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}.")

    bg_lab, spread = estimate_background_color(prep.lab)
    dist = color_distance_map(prep.lab, bg_lab)
    bg_bgr = cv2.cvtColor(
        np.clip(np.round(bg_lab), 0, 255).astype(np.uint8).reshape(1, 1, 3),
        cv2.COLOR_LAB2BGR,
    )[0, 0]
    bg_bgr = (int(bg_bgr[0]), int(bg_bgr[1]), int(bg_bgr[2]))

    warnings: List[str] = []
    if spread > COMPLEX_BG_SPREAD:
        warnings.append(
            "Background looks non-uniform (cluttered or gradient). "
            "The bounding box may include background objects."
        )

    threshold = None
    if method == "grabcut":
        try:
            raw = grabcut_mask(prep.resized_bgr)
        except cv2.error:
            warnings.append(
                "GrabCut failed on this image; fell back to colour distance."
            )
            method = "color_distance"
            raw, threshold = threshold_distance(dist, min_delta)
    else:
        raw, threshold = threshold_distance(dist, min_delta)

    cleaned = clean_mask(raw)
    selection = select_garment(cleaned)

    def result(mask, bbox):
        return LocalizationResult(
            mask=mask,
            bbox=bbox,
            method=method,
            threshold=threshold,
            background_bgr=bg_bgr,
            border_spread=spread,
            distance_map=dist,
            warnings=warnings,
        )

    if selection is None:
        warnings.append(
            "No garment-sized region found. The garment may be very similar in "
            "colour to the background."
        )
        return result(np.zeros_like(cleaned), None)

    mask, bbox = selection
    x, y, w, h = bbox
    H, W = mask.shape[:2]

    fg_fraction = np.count_nonzero(mask) / mask.size
    if fg_fraction > 0.90:
        warnings.append(
            "Foreground covers over 90% of the image; the background was probably "
            "not separated from the garment."
        )
    elif fg_fraction < 0.03:
        warnings.append("Detected region is very small; the result is unreliable.")

    touches = sum([x <= 1, y <= 1, x + w >= W - 1, y + h >= H - 1])
    if touches >= 3:
        warnings.append(
            "The detected region touches most image edges: the garment may be "
            "cropped, or the background is not uniform."
        )

    inside_mean = float(dist[mask > 0].mean()) if np.any(mask) else 0.0
    if inside_mean < LOW_CONTRAST_DELTA:
         warnings.append(
            "Low colour contrast between garment and background; the box may be "
            "incomplete."
        )

    return result(mask, bbox)