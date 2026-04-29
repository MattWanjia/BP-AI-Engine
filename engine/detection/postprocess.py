"""
Bounding box utilities and detection postprocessing helpers.

These are pure functions with no state so they can be used anywhere in the
pipeline without importing heavy framework modules.
"""

from __future__ import annotations

from ..core.types import Detection


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def bbox_area(bbox_xyxy: list[float]) -> float:
    """Return the area of a bounding box in pixel² (0 if degenerate)."""
    x1, y1, x2, y2 = bbox_xyxy
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a: list[float], b: list[float]) -> float:
    """
    Compute Intersection-over-Union for two xyxy bounding boxes.

    Returns 0.0 for non-overlapping or degenerate boxes.
    """
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    inter = (ix2 - ix1) * (iy2 - iy1)
    union = bbox_area(a) + bbox_area(b) - inter
    return inter / max(union, 1e-9)


def clip_bbox(bbox_xyxy: list[float], width: int, height: int) -> list[float]:
    """Clamp a bounding box to the frame dimensions."""
    x1, y1, x2, y2 = bbox_xyxy
    return [
        max(0.0, min(float(x1), float(width))),
        max(0.0, min(float(y1), float(height))),
        max(0.0, min(float(x2), float(width))),
        max(0.0, min(float(y2), float(height))),
    ]


# ---------------------------------------------------------------------------
# Detection filters
# ---------------------------------------------------------------------------

def filter_detections(
    detections: list[Detection],
    min_confidence: float = 0.0,
    min_area_px: float = 100.0,
    frame_width: int = 0,
    frame_height: int = 0,
) -> list[Detection]:
    """
    Filter a raw detection list by confidence and minimum bounding box area.

    If frame_width/frame_height are provided, coordinates are also clamped.
    """
    out: list[Detection] = []
    for det in detections:
        if det.confidence < min_confidence:
            continue
        bbox = det.bbox_xyxy
        if frame_width and frame_height:
            bbox = clip_bbox(bbox, frame_width, frame_height)
        if bbox_area(bbox) < min_area_px:
            continue
        out.append(det if bbox == det.bbox_xyxy else det.model_copy(update={"bbox_xyxy": bbox}))
    return out
