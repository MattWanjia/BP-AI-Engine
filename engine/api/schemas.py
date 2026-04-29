"""
API-layer request/response schemas.

These are separate from the core domain models so the API contract can evolve
independently.  For example, a CameraCreateRequest might accept a friendly
label field that is not stored in CameraConfig, or a response might include
computed fields that don't live in the domain model.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Camera management
# ---------------------------------------------------------------------------

class CameraCreateRequest(BaseModel):
    """Body for POST /cameras."""
    camera_id:            str
    rtsp_url:             str
    enabled:              bool              = True
    inference_fps:        float             = Field(5.0,  gt=0, le=60)
    confidence_threshold: float             = Field(0.5,  ge=0.0, le=1.0)
    target_classes:       Optional[list[str]] = None
    # Feature-pipeline gates — mirror EngineConfig booleans from BPCameraApp
    object_tracking_enabled:         bool = True
    classification_enabled:          bool = True
    segmentation_enabled:            bool = True
    face_detection_enabled:          bool = True
    face_recognition_enabled:        bool = True
    face_liveness_detection_enabled: bool = True


class CameraUpdateRequest(BaseModel):
    """Body for PATCH /cameras/{camera_id}.  All fields optional."""
    rtsp_url:             Optional[str]       = None
    enabled:              Optional[bool]      = None
    inference_fps:        Optional[float]     = Field(None, gt=0, le=60)
    confidence_threshold: Optional[float]     = Field(None, ge=0.0, le=1.0)
    target_classes:       Optional[list[str]] = None
    # Feature-pipeline gates — set to False to skip that stage and free resources
    object_tracking_enabled:         Optional[bool] = None
    classification_enabled:          Optional[bool] = None
    segmentation_enabled:            Optional[bool] = None
    face_detection_enabled:          Optional[bool] = None
    face_recognition_enabled:        Optional[bool] = None
    face_liveness_detection_enabled: Optional[bool] = None


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status:          str   # "ok"
    loaded_cameras:  int
    active_streams:  int
    ws_clients:      int
    detector_loaded: bool


# ---------------------------------------------------------------------------
# WebSocket message envelopes
# (used for documentation / serialisation; ws_manager serialises dicts directly)
# ---------------------------------------------------------------------------

class DetectionUpdateMessage(BaseModel):
    """Emitted on every processed frame, even when there are no detections."""
    type:       str = "detection_update"
    camera_id:  str
    frame_id:   int
    pts_ms:     int
    objects:    list[dict]   # list of track dicts


class EventUpdateMessage(BaseModel):
    """Emitted when an event opens or closes."""
    type:       str = "event_update"
    camera_id:  str
    event:      dict


class SegmentationUpdateMessage(BaseModel):
    """Phase 2 placeholder WebSocket message."""
    type:       str = "segmentation_update"
    camera_id:  str
    frame_id:   int
    pts_ms:     int
    track_id:   int
    class_name: str
    bbox_xyxy:  list[float]
    mask_ref:   Optional[str]   = None
    mask_area:  Optional[float] = None


class AnalysisUpdateMessage(BaseModel):
    """Phase 3 placeholder WebSocket message."""
    type:       str = "analysis_update"
    camera_id:  str
    event_id:   str
    summary:    str
    risk_level: str
    actions:    list[str]


# ---------------------------------------------------------------------------
# Tracking control
# ---------------------------------------------------------------------------

class TrackingEnableRequest(BaseModel):
    """Body for POST /tracking/enable."""
    camera_id:    str
    target_class: Optional[str] = Field(
        None,
        description=(
            "Restrict tracking to this YOLO class name (e.g. 'person'). "
            "Omit or null to track any class."
        ),
    )
    # Optional live tuning overrides — if omitted, current config is kept.
    kp:                    Optional[float] = Field(None, gt=0)
    kd:                    Optional[float] = Field(None, ge=0)
    deadband_norm:         Optional[float] = Field(None, ge=0.0, le=1.0)
    min_step_interval_sec: Optional[float] = Field(None, gt=0)


class TrackingStatusResponse(BaseModel):
    """Response for GET /tracking/status."""
    enabled:               bool
    camera_id:             str
    target_class:          Optional[str]
    kp:                    float
    kd:                    float
    deadband_norm:         float
    min_step_interval_sec: float


class TrackingUpdateMessage(BaseModel):
    """WebSocket message emitted every frame when tracking is enabled."""
    type:               str = "tracking_update"
    camera_id:          str
    tracking_enabled:   bool
    selected_track_id:  int      # -1 when no target
    selected_label:     str      # "" when no target
    error_x:            float
    error_norm:         float
    pid_output:         float
    motor_direction:    str      # "left" | "right" | "none"
    tilt_direction:     str      # "up" | "down" | "none"
    target_lost:        bool
    detector_fps:       float
    tracking_fps:       float
