"""Image validation: file type, readability and dimensions.

Everything that can go wrong with an uploaded file is turned into an
``ImageValidationError`` with a human-readable message, so the UI can show a
friendly error instead of crashing.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
ALLOWED_FORMATS = {"JPEG", "PNG"}  # real format detected by Pillow, not the extension
MIN_SIDE_PX = 100
MAX_SIDE_PX = 8000
MAX_FILE_MB = 20


class ImageValidationError(ValueError):
    """Raised with a user-friendly message when an image is rejected."""


@dataclass(frozen=True)
class ImageInfo:
    filename: str
    width: int
    height: int
    file_format: str
    file_size_bytes: int

    @property
    def file_size_kb(self) -> float:
        return self.file_size_bytes / 1024.0


def validate_and_load(file_bytes: bytes, filename: str) -> Tuple[np.ndarray, ImageInfo]:
    """Validate an uploaded file and return it as a BGR uint8 array plus metadata.

    Checks performed (in order):
      1. extension is jpg / jpeg / png
      2. file is not empty and not larger than ``MAX_FILE_MB``
      3. Pillow can open and verify it (catches corrupted / truncated files)
      4. the *real* format is JPEG or PNG (catches renamed files, e.g. a GIF named .jpg)
      5. width and height are within [MIN_SIDE_PX, MAX_SIDE_PX]

    Transparent PNGs are flattened onto a white background, and EXIF
    orientation is applied so phone photos are not rotated.
    """
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported file type '{ext or 'none'}'. Please upload JPG, JPEG or PNG."
        )
    if not file_bytes:
        raise ImageValidationError("The file is empty.")
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_MB:
        raise ImageValidationError(
            f"File is {size_mb:.1f} MB; the limit is {MAX_FILE_MB} MB."
        )

    # Step 3a: cheap integrity check (does not decode all pixels)
    try:
        with Image.open(io.BytesIO(file_bytes)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The file is corrupted or is not a readable image."
        ) from exc

    # Step 3b: full decode (verify() leaves the file unusable, so reopen)
    try:
        pil = Image.open(io.BytesIO(file_bytes))
        real_format = pil.format
        pil = ImageOps.exif_transpose(pil)
        pil.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError(
            "The image could not be decoded (it may be truncated or corrupted)."
        ) from exc

    if real_format not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f"File content is {real_format}, not JPEG/PNG, despite its extension."
        )

    # Flatten transparency onto white, otherwise convert straight to RGB.
    has_alpha = pil.mode in ("RGBA", "LA") or (
        pil.mode == "P" and "transparency" in pil.info
    )
    if has_alpha:
        rgba = pil.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        pil = Image.alpha_composite(canvas, rgba).convert("RGB")
    else:
        pil = pil.convert("RGB")

    width, height = pil.size
    if min(width, height) < MIN_SIDE_PX:
        raise ImageValidationError(
            f"Image is too small ({width}×{height}px). Minimum side is {MIN_SIDE_PX}px."
        )
    if max(width, height) > MAX_SIDE_PX:
        raise ImageValidationError(
            f"Image is too large ({width}×{height}px). Maximum side is {MAX_SIDE_PX}px."
        )

    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    info = ImageInfo(
        filename=filename,
        width=width,
        height=height,
        file_format=real_format,
        file_size_bytes=len(file_bytes),
    )
    return bgr, info
