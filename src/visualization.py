"""Drawing helpers and side-by-side comparison figures."""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
from matplotlib.figure import Figure

BBox = Tuple[int, int, int, int]


def to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def overlay_mask(img_bgr: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.35):
    """Blend a coloured overlay over the masked region."""
    out = img_bgr.copy()
    colored = np.zeros_like(img_bgr)
    colored[:] = color
    blended = cv2.addWeighted(img_bgr, 1 - alpha, colored, alpha, 0)
    out[mask > 0] = blended[mask > 0]
    return out


def draw_bbox(img_bgr: np.ndarray, bbox: Optional[BBox], color=(0, 200, 0), label: str = "garment (estimate)"):
    """Draw a bounding box with a small label."""
    out = img_bgr.copy()
    if bbox is None:
        return out
    x, y, w, h = bbox
    thickness = max(2, int(round(min(out.shape[:2]) / 200)))
    cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    font_scale = max(0.4, min(out.shape[:2]) / 900)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    ty = y - 6 if y - th - 8 > 0 else y + th + 8
    cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 4), color, -1)
    cv2.putText(out, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def render_processed(resized_bgr: np.ndarray, mask: np.ndarray, bbox: Optional[BBox]):
    """Working-size image with mask tint and bounding box."""
    return draw_bbox(overlay_mask(resized_bgr, mask), bbox)


def mask_to_bgr(mask: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)


def comparison_figure(original_bgr: np.ndarray, processed_bgr: np.ndarray, title: str = "") -> Figure:
    """Matplotlib figure: original on the left, processed on the right."""
    fig = Figure(figsize=(11, 5.2), dpi=110)
    ax_l, ax_r = fig.subplots(1, 2)
    oh, ow = original_bgr.shape[:2]
    ph, pw = processed_bgr.shape[:2]
    ax_l.imshow(to_rgb(original_bgr))
    ax_l.set_title(f"Original ({ow}×{oh})")
    ax_r.imshow(to_rgb(processed_bgr))
    ax_r.set_title(f"Processed ({pw}×{ph}) – estimated mask + box")
    for ax in (ax_l, ax_r):
        ax.axis("off")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
