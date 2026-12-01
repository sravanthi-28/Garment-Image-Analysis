"""Basic tests using a synthetic T-shirt-like image (no real photos needed)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.pipeline import analyze_image  # noqa: E402
from src.validation import ImageValidationError  # noqa: E402

TRUE_BOX = (80, 100, 440, 350)  # x, y, w, h of the synthetic shirt


def make_shirt_png(bg=235, shirt=(180, 90, 30)) -> bytes:
    rng = np.random.default_rng(0)
    img = np.full((500, 600, 3), bg, np.uint8)
    pts = np.array(
        [(150, 120), (250, 100), (350, 100), (450, 120), (520, 220), (450, 260),
         (420, 230), (420, 450), (180, 450), (180, 230), (150, 260), (80, 220)],
        np.int32,
    )
    cv2.fillPoly(img, [pts], shirt)
    noisy = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", noisy)
    assert ok
    return buf.tobytes()


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter)


@pytest.mark.parametrize("method", ["color_distance", "grabcut"])
def test_localizes_synthetic_shirt(method):
    res = analyze_image(make_shirt_png(), "shirt.png", method=method)
    assert res.report["bbox_original_xywh"] is not None
    assert iou(tuple(res.report["bbox_original_xywh"]), TRUE_BOX) > 0.80
    assert 20 < res.report["foreground_pct"] < 70
    assert abs(res.report["foreground_pct"] + res.report["background_pct"] - 100) < 0.01
    assert res.report["processing_time_ms"] > 0


def test_report_fields_present():
    r = analyze_image(make_shirt_png(), "shirt.png").report
    for key in ("width", "height", "format", "file_size_kb", "mean_brightness_0_255",
                "bbox_original_xywh", "foreground_pct", "background_pct", "processing_time_ms"):
        assert key in r


def test_large_image_is_resized_keeping_aspect_ratio():
    big = cv2.resize(cv2.imdecode(np.frombuffer(make_shirt_png(), np.uint8), 1), (1800, 1500))
    ok, buf = cv2.imencode(".jpg", big)
    res = analyze_image(buf.tobytes(), "big.jpg", max_side=512)
    assert max(res.prep.resized_bgr.shape[:2]) == 512
    assert abs(res.prep.resized_bgr.shape[1] / res.prep.resized_bgr.shape[0] - 1800 / 1500) < 0.01


def test_corrupted_file_is_rejected_gracefully():
    with pytest.raises(ImageValidationError):
        analyze_image(b"this is not an image", "broken.jpg")


def test_unsupported_extension_rejected():
    with pytest.raises(ImageValidationError):
        analyze_image(make_shirt_png(), "shirt.gif")


def test_truncated_file_rejected():
    data = make_shirt_png()
    with pytest.raises(ImageValidationError):
        analyze_image(data[: len(data) // 3], "cut.png")


def test_tiny_image_rejected():
    ok, buf = cv2.imencode(".png", np.zeros((20, 20, 3), np.uint8))
    with pytest.raises(ImageValidationError):
        analyze_image(buf.tobytes(), "tiny.png")


def test_blank_image_does_not_crash():
    ok, buf = cv2.imencode(".png", np.full((300, 300, 3), 200, np.uint8))
    res = analyze_image(buf.tobytes(), "blank.png")
    assert res.report["bbox_original_xywh"] is None
    assert res.report["warnings"]
