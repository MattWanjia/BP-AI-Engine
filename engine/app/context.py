"""
Global singleton instances for the engine.

All objects here are runtime-only — they hold no persistent state and carry
no responsibility for durability.  BPCameraApp is the system of record; the
engine is a stateless inference service that is configured, used, and
discarded at BPCameraApp's discretion.

Lifecycle methods (load, start, stop) are called by the FastAPI lifespan
handler in main.py, NOT here.  This module only constructs objects.
"""

from ..ingest.stream_manager import StreamManager
from ..detection.yolo_detector import YOLODetector
from ..tracking.tracker_manager import TrackerManager
from ..tracking.tracking_controller import TrackingController
from ..tracking.config import TrackingConfig, PIDConfig, MotorConfig
from ..events.event_manager import EventManager
from ..api.ws import ConnectionManager
from ..storage.artifact_store import ArtifactStore
from .config import settings

# Manages all per-camera RTSP workers
stream_manager = StreamManager()

# Single YOLO model shared across all cameras (loaded once at startup)
detector = YOLODetector(
    model_path           = settings.yolo_model_path,
    confidence_threshold = settings.confidence_threshold,
    device               = settings.device,
)

# Per-camera trackers
tracker_manager = TrackerManager(max_age_frames=settings.track_max_age_frames)

# In-memory event state (open events only; no persistence)
event_manager = EventManager(
    event_close_timeout_ms = settings.event_close_timeout_ms,
    cooldown_ms            = settings.event_cooldown_ms,
)

# WebSocket broadcast hub
ws_manager = ConnectionManager()

# Ephemeral artifact storage (temp snapshots/masks for BPCameraApp pickup)
artifact_store = ArtifactStore(base_dir=settings.artifacts_dir or None)

# Visual tracking pipeline (single-camera, single-target pan tracking).
# Disabled by default; enabled via POST /tracking/enable.
tracking_controller = TrackingController(
    tracking_cfg = TrackingConfig(),
    pid_cfg      = PIDConfig(),
    motor_cfg    = MotorConfig(),
)
