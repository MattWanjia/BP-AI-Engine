"""
Ephemeral artifact storage.

Philosophy:
  The engine does NOT own artifacts long-term.  Snapshots, crops, and masks
  are saved to a temp directory for immediate BPCameraApp pickup.  They are
  treated as transient: a TTL-based cleanup task prunes them periodically.

  BPCameraApp should copy any artifacts it wants to keep into its own storage.
  The engine makes no durability guarantee beyond artifact_ttl_seconds.

Directory layout:
  {base_dir}/
    snapshots/{camera_id}/{event_id}.jpg   — event-open frame snapshot
    crops/{camera_id}/{event_id}/track_{id}.jpg  — Phase 2: per-track crops
    masks/{camera_id}/{event_id}/track_{id}_mask.png  — Phase 2: seg masks

Default base_dir is {OS tempdir}/ai-engine so artifacts are automatically
cleaned by the OS on reboot in the worst case.
"""

from __future__ import annotations

import logging
import os
import tempfile
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class ArtifactStore:
    """Manages ephemeral file artifacts with automatic TTL cleanup."""

    def __init__(self, base_dir: Optional[str] = None) -> None:
        # Default to OS temp directory so artifacts don't outlive the process
        self.base_dir = base_dir or os.path.join(tempfile.gettempdir(), "ai-engine")

    def initialize(self) -> None:
        for sub in ("snapshots", "crops", "masks"):
            os.makedirs(os.path.join(self.base_dir, sub), exist_ok=True)
        logger.info(
            "ArtifactStore initialised (ephemeral): %s", self.base_dir
        )

    # ------------------------------------------------------------------
    # Path helpers (deterministic so refs can be built before file is written)
    # ------------------------------------------------------------------

    def snapshot_path(self, camera_id: str, event_id: str) -> str:
        cam_dir = os.path.join(self.base_dir, "snapshots", camera_id)
        os.makedirs(cam_dir, exist_ok=True)
        return os.path.join(cam_dir, f"{event_id}.jpg")

    def crop_path(self, camera_id: str, event_id: str, track_id: int) -> str:
        """Phase 2: per-track bounding-box crop."""
        crop_dir = os.path.join(self.base_dir, "crops", camera_id, event_id)
        os.makedirs(crop_dir, exist_ok=True)
        return os.path.join(crop_dir, f"track_{track_id}.jpg")

    def mask_path(self, camera_id: str, event_id: str, track_id: int) -> str:
        """Phase 2: segmentation mask PNG."""
        mask_dir = os.path.join(self.base_dir, "masks", camera_id, event_id)
        os.makedirs(mask_dir, exist_ok=True)
        return os.path.join(mask_dir, f"track_{track_id}_mask.png")

    # ------------------------------------------------------------------
    # Write helpers
    # ------------------------------------------------------------------

    def save_snapshot(
        self,
        camera_id: str,
        event_id:  str,
        image:     np.ndarray,
        quality:   int = 85,
    ) -> str:
        """
        Save a BGR frame as a JPEG snapshot when a new event opens.

        Returns the saved file path so it can be included in the event_update
        WebSocket message for immediate BPCameraApp pickup.
        """
        import cv2
        path = self.snapshot_path(camera_id, event_id)
        cv2.imwrite(path, image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        logger.debug("Snapshot saved: %s", path)
        return path

    def save_crop(
        self,
        camera_id:   str,
        event_id:    str,
        track_id:    int,
        image:       np.ndarray,
        bbox_xyxy:   list[float],
        quality:     int = 90,
    ) -> str:
        """Phase 2: crop the bounding box region and save as JPEG."""
        import cv2
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = image[y1:y2, x1:x2]
        path = self.crop_path(camera_id, event_id, track_id)
        cv2.imwrite(path, crop, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return path

    def save_mask(
        self,
        camera_id: str,
        event_id:  str,
        track_id:  int,
        mask:      np.ndarray,
    ) -> str:
        """Phase 2: save a binary mask PNG (H×W uint8, values 0 or 255)."""
        import cv2
        path = self.mask_path(camera_id, event_id, track_id)
        cv2.imwrite(path, mask)
        return path

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup_old_artifacts(self, ttl_seconds: int = 3600) -> int:
        """
        Delete artifact files older than ttl_seconds.

        Walks the entire base_dir tree.  Designed to be called from a
        periodic background asyncio task via run_in_executor.
        Returns the number of files deleted.
        """
        threshold = time.time() - ttl_seconds
        deleted   = 0

        for root, _dirs, files in os.walk(self.base_dir):
            for fname in files:
                path = os.path.join(root, fname)
                try:
                    if os.path.getmtime(path) < threshold:
                        os.remove(path)
                        deleted += 1
                except OSError:
                    pass

        if deleted:
            logger.info("Artifact cleanup: removed %d expired file(s)", deleted)
        return deleted
