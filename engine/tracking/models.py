"""
Tracking-pipeline-specific data models.

These are separate from core/types.py to keep tracking concerns out of the
shared domain model.  TrackingTelemetry is broadcast over WebSocket as a
tracking_update message so BPCameraApp can:
  - Render tracking overlays (selected target, error line, cross-hair)
  - Execute motor step commands
  - Display tracking status in the UI
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class TrackingTelemetry:
    """
    Per-frame tracking pipeline output.

    Broadcast as a WebSocket 'tracking_update' message every processed frame
    while tracking is enabled.  The C++ client uses this to:
      1. Update the overlay (selected bbox, error indicator)
      2. Execute motor_direction as a serial step command
      3. Display telemetry in the UI (error_norm, pid_output, fps)

    motor_direction semantics:
      "left"  — send 'B' to Arduino (step backward / pan left)
      "right" — send 'F' to Arduino (step forward / pan right)
      "none"  — no command this tick (deadband, rate-limit, or target absent)

    tilt_direction semantics (camera-view coordinates):
      "up"    — tilt camera view up
      "down"  — tilt camera view down
      "none"  — no tilt command this tick
    """

    camera_id:          str

    # Tracking state
    tracking_enabled:   bool
    selected_track_id:  Optional[int]    # None when no target locked
    selected_label:     Optional[str]    # Class name of the tracked target

    # Control signals (useful for UI display and debugging)
    error_x:            float            # Pixel offset from frame centre
    error_norm:         float            # Normalised offset in [-1.0, +1.0]
    pid_output:         float            # PID controller output

    # Motor command for this tick
    motor_direction:    str              # "left" | "right" | "none"
    tilt_direction:     str              # "up" | "down" | "none"

    # Status flags
    target_lost:        bool             # True when target is absent / lost

    # Performance counters (informational)
    detector_fps:       float
    tracking_fps:       float

    def as_dict(self) -> dict:
        """Return a JSON-serialisable dict suitable for WebSocket broadcast."""
        d = asdict(self)
        # Ensure optional int/str fields serialize as null not 'None' string
        if d["selected_track_id"] is None:
            d["selected_track_id"] = -1     # -1 = no target (easier for C++ to check)
        if d["selected_label"] is None:
            d["selected_label"] = ""
        return d
