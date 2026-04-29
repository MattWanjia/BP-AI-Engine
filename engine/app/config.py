"""
Engine-wide configuration sourced from environment variables / .env file.

Design note — stateless by intent:
  The engine does NOT persist cameras, events, or inference history.
  BPCameraApp is the system of record.  The engine is a runtime-only
  inference service: configure it, stream from it, discard it.

  The only "storage" is ephemeral: JPEG snapshots saved to a temp directory
  so BPCameraApp can retrieve them immediately on event open, after which the
  engine treats them as disposable.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # --- Server -----------------------------------------------------------
    host: str  = "0.0.0.0"
    port: int  = 8000

    # --- Inference defaults (overridable per-camera via API) --------------
    inference_fps:         float = 5.0
    confidence_threshold:  float = 0.5
    yolo_model_path:       str   = "yolov8n.pt"
    device:                str   = "cpu"      # "cuda:0", "mps", "cpu"

    # --- Ingest -----------------------------------------------------------
    max_queue_size:        int   = 10         # Frames per camera before oldest dropped
    reconnect_interval_s:  float = 5.0        # Wait between RTSP reconnect attempts

    # --- Tracking ---------------------------------------------------------
    track_max_age_frames:  int   = 30

    # --- Events -----------------------------------------------------------
    event_close_timeout_ms: int  = 5000
    event_cooldown_ms:       int  = 3000

    # --- Snapshots / ephemeral artifacts ----------------------------------
    # Snapshots are saved on event-open for immediate BPCameraApp pickup.
    # They live in a temp directory and are NOT long-term storage.
    snapshot_on_event_open: bool  = True

    # Base directory for ephemeral artifacts.  Defaults to the OS temp dir.
    # Set to an absolute path if you need a stable mount (e.g. a shared volume
    # for BPCameraApp to read).
    artifacts_dir:          str   = ""        # Empty = use OS tempdir/ai-engine

    # Seconds before an artifact file is eligible for cleanup.
    artifact_ttl_seconds:   int   = 3600      # 1 hour

    # How often the cleanup task runs.
    artifact_cleanup_interval_s: int = 1800   # 30 minutes

    # --- Logging ----------------------------------------------------------
    log_level: str = "INFO"


settings = Settings()
