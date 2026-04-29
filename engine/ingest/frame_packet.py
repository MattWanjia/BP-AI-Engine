"""
FramePacket definition and FrameSampler.

FramePacket is defined here (not in core/types.py) because it carries a raw
numpy array and is consumed only within the ingest→detection pipeline.  It is
never serialised or sent over the wire.

FrameSampler gates how many frames per second actually reach the inference
pipeline.  Decoupling ingest FPS (typically 25-30) from inference FPS (5-15)
is the primary cost-control lever for the hot path.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class FramePacket:
    """
    A single decoded video frame with timing metadata.

    pts_ms is the presentation timestamp sourced from the GStreamer buffer
    when available.  When the GStreamer PTS is Gst.CLOCK_TIME_NONE (e.g.
    during live reconnects or with sources that don't set PTS), the worker
    falls back to wall-clock time so the Qt app always receives a monotonically
    increasing timestamp it can use for bbox–frame synchronisation.

    image is H×W×3 uint8 in BGR format (OpenCV / Ultralytics convention).
    """
    camera_id:  str
    frame_id:   int
    pts_ms:     int
    width:      int
    height:     int
    image:      np.ndarray   # H×W×3 uint8, BGR
    source_fps: float


class FrameSampler:
    """
    Controls the effective inference rate for a single camera stream.

    Compares successive PTS values against the configured minimum interval.
    Frames that arrive faster than target_fps are simply skipped; the newest
    frame in the queue always wins (implemented by the GstWorker's bounded
    queue strategy).

    This class is intentionally stateless beyond last_emit_ms so it can be
    reset cheaply when a stream reconnects.
    """

    def __init__(self, target_fps: float) -> None:
        if target_fps <= 0:
            raise ValueError(f"target_fps must be positive, got {target_fps}")
        self.target_fps = target_fps
        self.last_emit_ms: int = 0

    def should_emit(self, pts_ms: int) -> bool:
        """
        Return True if enough time has elapsed since the last emitted frame.

        Uses integer millisecond arithmetic to avoid floating-point drift.
        """
        min_interval = int(1000.0 / self.target_fps)
        if pts_ms - self.last_emit_ms >= min_interval:
            self.last_emit_ms = pts_ms
            return True
        return False

    def reset(self) -> None:
        """Reset sampler state on stream reconnect."""
        self.last_emit_ms = 0
