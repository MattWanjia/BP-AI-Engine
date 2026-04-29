"""
TrackerManager — maintains one tracker instance per camera.

The processing pipeline calls update(camera_id, detections, pts_ms) and
get_tracks(camera_id) without needing to know about per-camera state.
New cameras are initialised lazily on first detection.
"""

from __future__ import annotations

import logging

from .tracker_base import TrackerBase
from .iou_tracker import IOUTracker
from ..core.types import Detection, Track

logger = logging.getLogger(__name__)


class TrackerManager:
    """Multiplexes tracker instances across multiple cameras."""

    def __init__(self, max_age_frames: int = 30) -> None:
        self.max_age_frames = max_age_frames
        self._trackers: dict[str, TrackerBase] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        camera_id:  str,
        detections: list[Detection],
        pts_ms:     int,
    ) -> list[Track]:
        """
        Update the tracker for camera_id with the latest detections.

        Creates a new IOUTracker for the camera if one doesn't exist yet.
        Returns the current active track list for that camera.
        """
        tracker = self._get_or_create(camera_id)
        return tracker.update(detections, pts_ms)

    def get_tracks(self, camera_id: str) -> list[Track]:
        """Return the current active tracks for camera_id without updating."""
        tracker = self._trackers.get(camera_id)
        return tracker.active_tracks if tracker else []

    def reset(self, camera_id: str) -> None:
        """Reset tracker state for a camera (e.g. after stream reconnect)."""
        tracker = self._trackers.get(camera_id)
        if tracker:
            tracker.reset()
            logger.info("Tracker reset for camera %s", camera_id)

    def remove_camera(self, camera_id: str) -> None:
        self._trackers.pop(camera_id, None)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create(self, camera_id: str) -> TrackerBase:
        if camera_id not in self._trackers:
            self._trackers[camera_id] = IOUTracker(
                max_age_frames = self.max_age_frames,
            )
            logger.debug("Created IOUTracker for camera %s", camera_id)
        return self._trackers[camera_id]
