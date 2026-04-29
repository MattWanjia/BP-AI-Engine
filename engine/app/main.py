"""
FastAPI application entry point and processing pipeline orchestration.

Engine philosophy — stateless / runtime-only:
  This engine holds no persistent state.  BPCameraApp is the system of record.
  Cameras are registered at runtime via the REST API.  Events and tracks live
  in memory only.  Snapshots are written to a temp directory for immediate
  BPCameraApp pickup, then cleaned up automatically.

Processing pipeline per frame:
  detect → track → event lifecycle → broadcast

Phase hooks (currently stubs, ready for implementation):
  _segmentation_trigger() — called on every new event OPEN
  _vlm_trigger()          — called on event escalation / manual request

Reconnect flow:
  StreamManager detects worker failure → signals async loop →
  _on_camera_reconnect() resets tracker + force-closes stale events →
  BPCameraApp notified via event_update (status=closed) messages.

WebSocket initial state:
  On every new WS connection a state_snapshot message is sent immediately
  so the client knows the current active cameras, tracks, and open events
  without waiting for the next detection frame.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .log_config import setup_logging
from .config import settings
from .context import (
    stream_manager,
    detector,
    tracker_manager,
    tracking_controller,
    event_manager,
    ws_manager,
    artifact_store,
)
from ..core.types import Event
from ..core.enums import EventStatus
from ..ingest.frame_packet import FramePacket
from ..api.routes import router

setup_logging()
logger = logging.getLogger(__name__)


# ===========================================================================
# Phase hooks — stub coroutines that are the clean extension points
# for Phase 2 (segmentation) and Phase 3 (VLM analysis).
#
# Replace the bodies below when implementing each phase.
# These are called from process_frame() — do NOT do heavy synchronous work
# inside them.  Dispatch to background workers / thread pools as needed.
# ===========================================================================

async def _segmentation_trigger(
    frame:        FramePacket,
    event:        Event,
    snapshot_ref: Optional[str],
) -> None:
    """
    Phase 2 hook — invoked once per new event OPEN.

    Implement by dispatching to a segmentation worker:
      1. Retrieve the Track for event.track_ids[0] from tracker_manager
      2. Run segmenter.segment(frame, track)  [off the hot path, in executor]
      3. Save mask via artifact_store.save_mask()
      4. Broadcast a segmentation_update WebSocket message with mask_ref
    """
    pass  # Phase 2: implement here


async def _vlm_trigger(event: Event, context: dict) -> None:
    """
    Phase 3 hook — invoked on event escalation or manual POST /analysis/{id}/run.

    Implement by dispatching to a VLM worker:
      1. Load snapshot from context["snapshot_ref"]
      2. Run vlm.analyze_event(event, context)  [in executor, may take 1-10s]
      3. Broadcast an analysis_update WebSocket message with the result
    """
    pass  # Phase 3: implement here


# ===========================================================================
# Ephemeral snapshot helper
# ===========================================================================

async def _save_event_snapshot(
    frame: FramePacket, event: Event
) -> Optional[str]:
    """
    Save a JPEG snapshot when a new event opens.

    Runs in an executor so JPEG encoding does not block the event loop.
    Returns the file path (passed to BPCameraApp via the event_update message),
    or None if saving fails or is disabled.
    """
    if not settings.snapshot_on_event_open:
        return None
    try:
        loop = asyncio.get_event_loop()
        path = await loop.run_in_executor(
            None,
            lambda: artifact_store.save_snapshot(
                frame.camera_id, event.event_id, frame.image
            ),
        )
        return path
    except Exception as exc:
        logger.warning(
            "Snapshot save failed for %s: %s", event.event_id, exc
        )
        return None


# ===========================================================================
# Core per-frame processing pipeline
# ===========================================================================

async def process_frame(frame: FramePacket) -> None:
    """
    Central hot-path callback invoked per sampled frame by StreamManager.

    Linear pipeline (each stage gated by the per-camera feature flags set
    via PATCH /cameras/{id} from BPCameraApp):

      0. Gate on camera.enabled — skip everything if the camera is paused
      1. YOLO detection
      2. target_classes filter — drop classes the app doesn't care about
      3. IOU tracker update    (gated: object_tracking_enabled)
      4. Event lifecycle update
      5. Broadcast detection_update
      6. Visual tracking / pan motor  (gated: tracking_controller.is_enabled)
      7. For new events (status=OPEN):
           a. Save ephemeral snapshot
           b. Fire _segmentation_trigger  (gated: segmentation_enabled — Phase 2 hook)
           c. Broadcast event_update with snapshot_ref
      8. For closed events: broadcast event_update (no snapshot)

    Segmentation and VLM are NOT called inline here — they are dispatched
    asynchronously via hooks so this path stays lean.
    """
    try:
        # ── 0. Gate on camera.enabled ─────────────────────────────────────
        # The app sends PATCH /cameras/{id} with enabled=false when detection
        # is switched off in Settings.  Honour it here to free GPU resources.
        camera = stream_manager.get_camera(frame.camera_id)
        if camera is None or not camera.enabled:
            return

        # ── 1. YOLO detection ─────────────────────────────────────────────
        detections = detector.detect(frame)

        # ── 2. target_classes filter ──────────────────────────────────────
        # Keep only the classes the operator has whitelisted.  Filtering here
        # means the tracker and event engine never see unwanted classes, so
        # their CPU overhead scales with the filtered set rather than all 80.
        if camera.target_classes:
            detections = [
                d for d in detections
                if d.class_name in camera.target_classes
            ]

        # ── 3. IOU tracker update ─────────────────────────────────────────
        # When object_tracking_enabled=False the tracker is bypassed entirely:
        # no track identities are maintained, events cannot open, and the
        # tracking controller receives an empty list (reports "no target").
        if camera.object_tracking_enabled:
            tracks = tracker_manager.update(frame.camera_id, detections, frame.pts_ms)
        else:
            tracks = []

        # ── 4. Event lifecycle update ─────────────────────────────────────
        changed_events = event_manager.update_tracks(frame.camera_id, tracks, frame.pts_ms)

        # ── 5. Broadcast per-frame detection state ────────────────────────
        await ws_manager.broadcast_json({
            "type":      "detection_update",
            "camera_id": frame.camera_id,
            "frame_id":  frame.frame_id,
            "pts_ms":    frame.pts_ms,
            "objects": [
                {
                    "track_id":   t.track_id,
                    "class_name": t.class_name,
                    "confidence": round(t.confidence, 4),
                    "bbox_xyxy":  [round(v, 1) for v in t.bbox_xyxy],
                }
                for t in tracks
            ],
        })

        # ── 6. Visual tracking pipeline (pan control) ─────────────────────
        # Only runs when explicitly enabled via POST /tracking/enable.
        # Produces a tracking_update WebSocket message that BPCameraApp uses
        # to issue serial step commands to the Arduino pan motor.
        if tracking_controller.is_enabled:
            telemetry = tracking_controller.update(
                camera_id    = frame.camera_id,
                tracks       = tracks,
                frame_width  = frame.width,
                frame_height = frame.height,
                now          = time.monotonic(),
            )
            await ws_manager.broadcast_json({
                "type": "tracking_update",
                **telemetry.as_dict(),
            })

        # ── 7 & 8. Handle event lifecycle changes ─────────────────────────
        for event in changed_events:
            snapshot_ref: Optional[str] = None

            if event.status == EventStatus.OPEN:
                # Save an ephemeral snapshot for BPCameraApp pickup
                snapshot_ref = await _save_event_snapshot(frame, event)
                # Phase 2 hook: dispatch segmentation (currently no-op).
                # Gated so disabling segmentation in the app skips the hook
                # even once it is implemented.
                if camera.segmentation_enabled:
                    await _segmentation_trigger(frame, event, snapshot_ref)

            msg: dict = {
                "type":      "event_update",
                "camera_id": frame.camera_id,
                "event":     event.model_dump(),
            }
            if snapshot_ref:
                msg["snapshot_ref"] = snapshot_ref

            await ws_manager.broadcast_json(msg)

    except Exception as exc:
        logger.error(
            "[%s] process_frame error: %s", frame.camera_id, exc, exc_info=True
        )


# ===========================================================================
# Reconnect handler
# ===========================================================================

async def _on_camera_reconnect(camera_id: str) -> None:
    """
    Called by StreamManager when a camera stream reconnects.

    1. Reset the tracker so stale LOST tracks are purged.
    2. Force-close all open events so BPCameraApp receives explicit close
       signals rather than detecting them through timeout.
    """
    tracker_manager.reset(camera_id)

    # Reset tracking pipeline if it was active on this camera
    if tracking_controller.is_enabled and tracking_controller.config.camera_id == camera_id:
        tracking_controller.disable()
        logger.info("[%s] Tracking disabled due to stream reconnect", camera_id)

    closed_events = event_manager.force_close_all_for_camera(camera_id)
    for event in closed_events:
        await ws_manager.broadcast_json({
            "type":      "event_update",
            "camera_id": camera_id,
            "event":     event.model_dump(),
        })

    logger.info(
        "[%s] Reconnect handled — tracker reset, %d event(s) force-closed",
        camera_id, len(closed_events),
    )


# ===========================================================================
# WebSocket state snapshot
# ===========================================================================

async def _send_state_snapshot(websocket: WebSocket) -> None:
    """
    Send the current engine state to a newly connected WebSocket client.

    Without this, a client connecting mid-stream would see no objects until
    the next detection frame and no events until the next lifecycle change.
    The snapshot lets BPCameraApp initialise its overlay immediately.
    """
    cameras = stream_manager.get_cameras()
    try:
        await websocket.send_json({
            "type": "state_snapshot",
            "cameras": [c.model_dump() for c in cameras],
            "tracks_by_camera": {
                c.camera_id: [
                    t.model_dump()
                    for t in tracker_manager.get_tracks(c.camera_id)
                ]
                for c in cameras
            },
            "open_events": [
                e.model_dump()
                for e in event_manager.get_all_events(status="open")
            ],
        })
    except Exception as exc:
        logger.debug("Failed to send state_snapshot: %s", exc)


# ===========================================================================
# Background maintenance task
# ===========================================================================

async def _artifact_cleanup_loop() -> None:
    """
    Periodically delete ephemeral artifacts older than artifact_ttl_seconds.

    Runs in an executor so directory walking does not block the event loop.
    """
    interval = settings.artifact_cleanup_interval_s
    ttl      = settings.artifact_ttl_seconds

    while True:
        await asyncio.sleep(interval)
        try:
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                None,
                lambda: artifact_store.cleanup_old_artifacts(ttl_seconds=ttl),
            )
        except Exception as exc:
            logger.warning("Artifact cleanup error: %s", exc)


# ===========================================================================
# Application lifespan
# ===========================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("─" * 60)
    logger.info("AI Vision Engine starting up (runtime-only / stateless)")
    logger.info("─" * 60)

    # Ephemeral artifact storage (temp dir)
    artifact_store.initialize()

    # Load YOLO weights
    detector.load()

    # Wire the frame processing callback
    stream_manager.set_process_callback(process_frame)

    # Wire the reconnect callback so stream failures reset tracker + events
    stream_manager.set_reconnect_callback(_on_camera_reconnect)

    # Start the ingest consumer loop
    await stream_manager.start()

    # Start the background artifact cleanup task
    cleanup_task = asyncio.create_task(
        _artifact_cleanup_loop(), name="artifact-cleanup"
    )

    logger.info("Engine ready — %s:%d", settings.host, settings.port)

    yield

    # Graceful shutdown
    logger.info("Engine shutting down …")
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass
    await stream_manager.stop()
    logger.info("Engine stopped")


# ===========================================================================
# FastAPI application
# ===========================================================================

app = FastAPI(
    title       = "AI Vision Engine",
    version     = "1.0.0",
    description = (
        "Headless, stateless inference engine for BPCameraApp.  "
        "Consumes RTSP streams, runs YOLO + tracking, and emits metadata "
        "only — no video forwarding, no persistent storage.  "
        "BPCameraApp is the system of record."
    ),
    lifespan    = lifespan,
)

app.include_router(router)


# ===========================================================================
# WebSocket: live metadata stream
# ===========================================================================

@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    """
    Live WebSocket endpoint.

    On connect: immediately sends state_snapshot with current cameras,
    active tracks, and open events so the client can initialise its
    overlay without waiting for the next frame.

    Ongoing messages:
      detection_update — every processed frame (tracks + bboxes + pts_ms)
      event_update     — on event open / close  (includes snapshot_ref on open)

    No video data is ever transmitted.
    """
    await ws_manager.connect(websocket)

    # Give the new client the current engine state immediately
    await _send_state_snapshot(websocket)

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as exc:
        logger.debug("WS connection closed: %s", exc)
        ws_manager.disconnect(websocket)


# ===========================================================================
# Direct-run entry point
# ===========================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "engine.app.main:app",
        host    = settings.host,
        port    = settings.port,
        reload  = False,
        workers = 1,
    )
