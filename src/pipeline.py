"""End-to-end pipeline: validate -> preprocess -> localize -> analyse -> render."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import analysis, localization, preprocessing, validation, visualization

METHOD_NOTES = {
    "color_distance": (
        "Heuristic: median border colour = background; pixels whose LAB colour "
        "distance exceeds an Otsu threshold (with a minimum floor) are foreground; "
        "mask cleaned with morphology; largest region(s) give the bounding box."
    ),
    "grabcut": (
        "Heuristic: OpenCV GrabCut initialised with a rectangle inset 5% from the "
        "image border; pixels labelled (probable) foreground form the mask."
    ),
}
ESTIMATE_DISCLAIMER = (
    "Foreground/background split is a heuristic estimate, not semantic segmentation."
)


@dataclass
class AnalysisResult:
    info: validation.ImageInfo
    original_bgr: np.ndarray
    prep: preprocessing.PreprocessResult
    loc: localization.LocalizationResult
    processed_bgr: np.ndarray
    mask_bgr: np.ndarray
    report: dict


def analyze_image(
    file_bytes: bytes,
    filename: str,
    max_side: int = preprocessing.DEFAULT_MAX_SIDE,
    method: str = "color_distance",
    min_delta: float = localization.DEFAULT_MIN_DELTA,
) -> AnalysisResult:
    """Run the whole pipeline on one uploaded file.

    Raises ``ImageValidationError`` for unsupported / corrupted files.
    Processing time covers preprocessing, localization, analysis and rendering
    (not file decoding).
    """
    original_bgr, info = validation.validate_and_load(file_bytes, filename)

    start = time.perf_counter()
    prep = preprocessing.preprocess(original_bgr, max_side=max_side)
    loc = localization.localize_garment(prep, method=method, min_delta=min_delta)
    fg_pct, bg_pct = analysis.foreground_background_percentages(loc.mask)
    brightness = analysis.mean_brightness(prep.gray)
    processed = visualization.render_processed(prep.resized_bgr, loc.mask, loc.bbox)
    mask_bgr = visualization.mask_to_bgr(loc.mask)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    work_h, work_w = prep.resized_bgr.shape[:2]
    bbox_orig = analysis.scale_bbox(loc.bbox, prep.scale)
    report = {
        "filename": info.filename,
        "width": info.width,
        "height": info.height,
        "format": info.file_format,
        "file_size_kb": round(info.file_size_kb, 2),
        "working_width": work_w,
        "working_height": work_h,
        "mean_brightness_0_255": round(brightness, 2),
        "bbox_working_xywh": list(loc.bbox) if loc.bbox else None,
        "bbox_original_xywh": list(bbox_orig) if bbox_orig else None,
        "foreground_pct": round(fg_pct, 2),
        "background_pct": round(bg_pct, 2),
        "method": loc.method,
        "method_description": METHOD_NOTES[loc.method],
        "estimate_note": ESTIMATE_DISCLAIMER,
        "threshold": round(loc.threshold, 2) if loc.threshold is not None else None,
        "background_colour_bgr": list(loc.background_bgr),
        "processing_time_ms": round(elapsed_ms, 2),
        "warnings": list(loc.warnings),
    }
    return AnalysisResult(info, original_bgr, prep, loc, processed, mask_bgr, report)
