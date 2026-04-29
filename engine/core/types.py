"""
Canonical data models shared across the entire engine.

FramePacket is a dataclass (mutable, carries a numpy array) because it lives
only within the processing pipeline and is never serialized over the wire.

All other models are Pydantic BaseModel so they serialize cleanly to JSON for
WebSocket broadcasts and REST responses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from pydantic import BaseModel

from .enums import TrackState, EventStatus, EventSeverity


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------

@dataclass
class FramePacket:
    """
    A single decoded video frame with timing metadata.

    pts_ms is sourced from the GStreamer buffer PTS when available, or falls
    back to wall-clock time.  The Qt app uses pts_ms to synchronise bounding
    boxes with its own rendered frame.

    The image array is in BGR format (OpenCV convention) because YOLO and
    cv2 both expect that natively.
    """
    camera_id:  str
    frame_id:   int
    pts_ms:     int          # Presentation timestamp in milliseconds
    width:      int
    height:     int
    image:      np.ndarray   # H×W×3 uint8, BGR
    source_fps: float


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

class Detection(BaseModel):
    """Raw inference output for a single object in a frame."""
    camera_id:  str
    frame_id:   int
    pts_ms:     int
    class_id:   int
    class_name: str
    confidence: float
    bbox_xyxy:  list[float]   # [x1, y1, x2, y2] in pixel coordinates


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------

class Track(BaseModel):
    """
    Stable identity across frames, produced by the tracker.

    first_seen / last_seen carry PTS values so the event engine and Qt app
    know the temporal span of each track without a separate clock lookup.
    """
    camera_id:         str
    track_id:          int
    class_name:        str
    confidence:        float
    bbox_xyxy:         list[float]
    first_seen_pts_ms: int
    last_seen_pts_ms:  int
    age_frames:        int
    state:             TrackState


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

class Event(BaseModel):
    """
    A semantic event derived from one or more tracks.

    Events have a lifecycle: OPEN when a track first appears, CLOSED when it
    disappears (after a configurable timeout).  Phase 3 adds escalation states.
    """
    event_id:           str
    camera_id:          str
    type:               str
    severity:           EventSeverity
    status:             EventStatus
    start_pts_ms:       int
    last_update_pts_ms: int
    track_ids:          list[int]
    summary:            Optional[str] = None


# ---------------------------------------------------------------------------
# Camera configuration
# ---------------------------------------------------------------------------

class CameraConfig(BaseModel):
    """
    Per-camera runtime configuration.  POSTed via the REST API and persisted
    in SQLite.  Drives the GstWorker and YOLODetector for that camera.

    Feature flags mirror the EngineConfig booleans in BPCameraApp.  All
    default to True so existing registrations keep full behaviour unless the
    app explicitly sends False.  The engine checks these in process_frame()
    before each pipeline stage so disabled features consume zero CPU/GPU.
    """
    camera_id:            str
    rtsp_url:             str
    enabled:              bool        = True
    inference_fps:        float       = 5.0
    confidence_threshold: float       = 0.5
    # None means accept all classes; restrict to save inference time
    target_classes:       Optional[list[str]] = None

    # ── Per-feature pipeline gates ─────────────────────────────────────────
    # When False the corresponding stage in process_frame() is skipped,
    # freeing the CPU/GPU resources that stage would have consumed.
    object_tracking_enabled:         bool = True   # IOUTracker
    classification_enabled:          bool = True   # Phase 2
    segmentation_enabled:            bool = True   # Phase 2
    face_detection_enabled:          bool = True   # Phase 2
    face_recognition_enabled:        bool = True   # Phase 2
    face_liveness_detection_enabled: bool = True   # Phase 2


# ---------------------------------------------------------------------------
# Phase 2 placeholder: Segmentation
# ---------------------------------------------------------------------------

class SegmentationResult(BaseModel):
    """Result of a triggered segmentation pass (Phase 2)."""
    camera_id:    str
    frame_id:     int
    pts_ms:       int
    track_id:     int
    class_name:   str
    bbox_xyxy:    list[float]
    # Relative path to saved mask PNG; None while Phase 2 is not implemented
    mask_ref:     Optional[str]  = None
    mask_area:    Optional[float] = None
    zone_overlap: dict[str, float] = {}


# ---------------------------------------------------------------------------
# Phase 3 placeholder: VLM analysis
# ---------------------------------------------------------------------------

class AnalysisResult(BaseModel):
    """Structured output from a VLM analysis pass (Phase 3)."""
    event_id:             str
    camera_id:            str
    summary:              str
    risk_level:           str
    recommended_actions:  list[str]
    confidence_note:      Optional[str] = None
