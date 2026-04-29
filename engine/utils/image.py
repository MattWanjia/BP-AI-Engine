"""
Image conversion and encoding utilities.

Pure functions; no framework imports.  Used by the storage layer (JPEG
encoding) and by future segmentation / VLM modules (BGR↔RGB conversion,
resizing for model input).
"""

from __future__ import annotations

import numpy as np


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image (OpenCV convention) to RGB."""
    return image[:, :, ::-1].copy()


def resize_keeping_aspect(
    image:       np.ndarray,
    target_size: int = 640,
) -> tuple[np.ndarray, float]:
    """
    Resize so the longest side equals target_size, preserving aspect ratio.

    Returns (resized_image, scale_factor).  scale_factor < 1 means the image
    was shrunk; multiply detection coordinates by 1/scale_factor to map them
    back to the original resolution.
    """
    import cv2

    h, w   = image.shape[:2]
    scale  = target_size / max(h, w)
    new_w  = int(round(w * scale))
    new_h  = int(round(h * scale))
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return resized, scale


def encode_jpeg(image: np.ndarray, quality: int = 85) -> bytes:
    """Encode a BGR numpy array as JPEG bytes."""
    import cv2

    ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(image: np.ndarray) -> bytes:
    """Encode a numpy array (any depth) as lossless PNG bytes."""
    import cv2

    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
