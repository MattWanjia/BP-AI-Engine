"""
REST API route handlers.

All handlers import singletons from app.context to avoid circular imports
between main.py and this module.  No global mutable state lives here; this
file is purely routing and HTTP serialisation logic.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from .schemas import (
    CameraCreateRequest, CameraUpdateRequest, HealthResponse,
    TrackingEnableRequest, TrackingStatusResponse,
)
from ..core.types import CameraConfig

logger = logging.getLogger(__name__)
router = APIRouter()


# ---------------------------------------------------------------------------
# Lazy imports of context singletons.
# We import inside functions to guarantee that the context module has been
# fully initialised before any handler runs (FastAPI lifespan fires first).
# ---------------------------------------------------------------------------

def _ctx():
    from ..app import context
    return context


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health() -> HealthResponse:
    """Return engine health, loaded cameras, active streams, and WS client count."""
    ctx = _ctx()
    return HealthResponse(
        status          = "ok",
        loaded_cameras  = len(ctx.stream_manager.get_cameras()),
        active_streams  = len(ctx.stream_manager.active_cameras),
        ws_clients      = ctx.ws_manager.connection_count,
        detector_loaded = ctx.detector.is_loaded,
    )


# ---------------------------------------------------------------------------
# Camera management
# ---------------------------------------------------------------------------

@router.get("/cameras", tags=["Cameras"])
async def list_cameras() -> list[dict]:
    """Return all registered cameras and their current configuration."""
    ctx = _ctx()
    return [c.model_dump() for c in ctx.stream_manager.get_cameras()]


@router.post("/cameras", status_code=201, tags=["Cameras"])
async def add_camera(req: CameraCreateRequest) -> dict:
    """
    Register a new camera and start its RTSP ingest worker.

    Example request body::

        {
          "camera_id": "cam_01",
          "rtsp_url": "rtsp://admin:pass@192.168.1.100:554/stream1",
          "enabled": true,
          "inference_fps": 5.0,
          "confidence_threshold": 0.5,
          "target_classes": ["person", "car"]
        }
    """
    ctx    = _ctx()
    config = CameraConfig(**req.model_dump())
    ctx.stream_manager.add_camera(config)
    return {"status": "created", "camera_id": req.camera_id}


@router.patch("/cameras/{camera_id}", tags=["Cameras"])
async def update_camera(camera_id: str, req: CameraUpdateRequest) -> dict:
    """
    Update a camera's configuration.  Only provided fields are changed;
    the worker is restarted with the new settings.
    """
    ctx = _ctx()
    existing = ctx.stream_manager.get_camera(camera_id)
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")

    updated = existing.model_copy(
        update={k: v for k, v in req.model_dump().items() if v is not None}
    )
    ctx.stream_manager.update_camera(updated)
    return {"status": "updated", "camera_id": camera_id}


@router.delete("/cameras/{camera_id}", status_code=204, tags=["Cameras"])
async def delete_camera(camera_id: str) -> None:
    """Stop the RTSP worker and remove the camera from the engine."""
    ctx = _ctx()
    if ctx.stream_manager.get_camera(camera_id) is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    ctx.stream_manager.remove_camera(camera_id)
    ctx.tracker_manager.remove_camera(camera_id)


# ---------------------------------------------------------------------------
# Tracks
# ---------------------------------------------------------------------------

@router.get("/tracks/{camera_id}", tags=["Tracking"])
async def get_tracks(camera_id: str) -> list[dict]:
    """Return the currently active tracks for a specific camera."""
    ctx = _ctx()
    if ctx.stream_manager.get_camera(camera_id) is None:
        raise HTTPException(status_code=404, detail=f"Camera '{camera_id}' not found")
    return [t.model_dump() for t in ctx.tracker_manager.get_tracks(camera_id)]


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

@router.get("/events", tags=["Events"])
async def list_events(
    camera_id: Optional[str] = Query(None, description="Filter by camera ID"),
    status:    Optional[str] = Query(None, description="Filter by status (open|closed)"),
) -> list[dict]:
    """Return events, optionally filtered by camera or status."""
    ctx    = _ctx()
    events = ctx.event_manager.get_all_events(camera_id=camera_id, status=status)
    return [e.model_dump() for e in events]


@router.get("/events/{event_id}", tags=["Events"])
async def get_event(event_id: str) -> dict:
    """Return full detail for a single event."""
    ctx   = _ctx()
    event = ctx.event_manager.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")
    return event.model_dump()


# ---------------------------------------------------------------------------
# Visual tracking control
# ---------------------------------------------------------------------------

@router.post("/tracking/enable", tags=["Tracking"])
async def enable_tracking(req: TrackingEnableRequest) -> dict:
    """
    Enable pan/tilt tracking on the specified camera.

    The tracking pipeline will start sending 'tracking_update' WebSocket
    messages containing motor_direction ('left'/'right'/'none') and
    tilt_direction ('up'/'down'/'none') which BPCameraApp converts into
    serial step commands to the Arduino.

    Optional tuning parameters (kp, kd, deadband_norm, min_step_interval_sec)
    override the defaults for this session.  They are not persisted.
    """
    ctx = _ctx()
    if ctx.stream_manager.get_camera(req.camera_id) is None:
        raise HTTPException(
            status_code=404,
            detail=f"Camera '{req.camera_id}' not found — register it first",
        )

    # Apply any live tuning overrides before enabling
    tc = ctx.tracking_controller
    if req.kp is not None:
        tc._pid_cfg.kp = req.kp
        tc._pid.kp     = req.kp
    if req.kd is not None:
        tc._pid_cfg.kd = req.kd
        tc._pid.kd     = req.kd
    if req.deadband_norm is not None:
        tc._tracking_cfg.target_deadband_norm = req.deadband_norm
    if req.min_step_interval_sec is not None:
        tc._motor_cfg.min_step_interval_sec = req.min_step_interval_sec

    tc.enable(camera_id=req.camera_id, target_class=req.target_class)
    logger.info(
        "Tracking enabled: camera=%s  class=%s",
        req.camera_id, req.target_class or "any",
    )
    return {"status": "tracking_enabled", "camera_id": req.camera_id}


@router.post("/tracking/disable", tags=["Tracking"])
async def disable_tracking() -> dict:
    """
    Disable pan/tilt tracking and stop motor commands.

    The 'tracking_update' WebSocket messages cease immediately.
    The motor will not receive any further step commands from the engine.
    """
    ctx = _ctx()
    ctx.tracking_controller.disable()
    logger.info("Tracking disabled")
    return {"status": "tracking_disabled"}


@router.get("/tracking/status", response_model=TrackingStatusResponse, tags=["Tracking"])
async def tracking_status() -> TrackingStatusResponse:
    """Return the current tracking pipeline configuration and enabled state."""
    ctx = _ctx()
    tc  = ctx.tracking_controller
    cfg = tc.config
    return TrackingStatusResponse(
        enabled               = tc.is_enabled,
        camera_id             = cfg.camera_id,
        target_class          = cfg.target_class,
        kp                    = tc._pid_cfg.kp,
        kd                    = tc._pid_cfg.kd,
        deadband_norm         = cfg.target_deadband_norm,
        min_step_interval_sec = tc._motor_cfg.min_step_interval_sec,
    )


# ---------------------------------------------------------------------------
# Phase 3: VLM analysis trigger (stub)
# ---------------------------------------------------------------------------

@router.post("/analysis/{event_id}/run", tags=["Analysis"])
async def trigger_analysis(event_id: str) -> dict:
    """
    [Phase 3 stub] Trigger VLM analysis for a specific event.

    In Phase 3 this will enqueue an analysis job that runs in a background
    worker and pushes an analysis_update message over WebSocket when complete.
    """
    ctx   = _ctx()
    event = ctx.event_manager.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")

    # Phase 3: enqueue to VLM worker here
    return {
        "status":   "not_implemented",
        "message":  "VLM analysis is a Phase 3 feature.  Placeholder stub.",
        "event_id": event_id,
    }
