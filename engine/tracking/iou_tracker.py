"""
Simple IOU-based multi-object tracker (Phase 1).

Algorithm:
  1. For each detection, find the existing ACTIVE/LOST track with the highest
     IOU that exceeds min_iou and shares the same class.
  2. Matched tracks are updated; unmatched detections spawn new tracks.
  3. Unmatched tracks are marked LOST and age-incremented.
  4. Tracks that exceed max_age_frames without a match are marked DEAD.
  5. Dead tracks are purged after a further grace window.

Why not ByteTrack for Phase 1:
  ByteTrack requires a Kalman filter, re-identification features, and a two-
  stage association pass.  For Phase 1 the simpler IOU approach is sufficient
  and produces a correctly typed list[Track] via the same TrackerBase interface.
  Replacing this class with a ByteTrack implementation later requires zero
  changes to the pipeline.

Thread safety:
  Not thread-safe.  In Phase 1 the async event loop calls update() serially
  for one camera at a time.  If parallel per-camera inference is added, each
  camera must get its own IOUTracker instance (TrackerManager already enforces
  this).
"""

from __future__ import annotations

import logging

from .tracker_base import TrackerBase
from .track_state import TrackRecord
from ..core.types import Detection, Track
from ..core.enums import TrackState
from ..detection.postprocess import iou

logger = logging.getLogger(__name__)


class IOUTracker(TrackerBase):
    """Greedy IOU-based tracker suitable for Phase 1 deployment."""

    def __init__(
        self,
        max_age_frames: int = 30,
        min_iou:        float = 0.3,
    ) -> None:
        self.max_age_frames = max_age_frames
        self.min_iou        = min_iou

        self._records:  dict[int, TrackRecord] = {}
        self._next_id:  int                    = 1

    # ------------------------------------------------------------------
    # TrackerBase implementation
    # ------------------------------------------------------------------

    def reset(self) -> None:
        self._records.clear()
        self._next_id = 1

    @property
    def active_tracks(self) -> list[Track]:
        return [
            r.to_track()
            for r in self._records.values()
            if r.state != TrackState.DEAD
        ]

    def update(self, detections: list[Detection], pts_ms: int) -> list[Track]:
        """
        Match detections to existing tracks and advance all track states.

        Returns the post-update list of non-DEAD tracks.
        """
        living = [r for r in self._records.values() if r.state != TrackState.DEAD]

        # --- Step 1: greedy IOU matching -----------------------------------
        matched_track_ids:  set[int] = set()
        unmatched_det_idxs: list[int] = list(range(len(detections)))

        for det_idx in list(unmatched_det_idxs):
            det      = detections[det_idx]
            best_iou = self.min_iou
            best_rec: TrackRecord | None = None

            for rec in living:
                if rec.track_id in matched_track_ids:
                    continue
                if rec.class_name != det.class_name:
                    continue
                overlap = iou(det.bbox_xyxy, rec.bbox_xyxy)
                if overlap > best_iou:
                    best_iou = overlap
                    best_rec = rec

            if best_rec is not None:
                best_rec.matched(
                    class_name = det.class_name,
                    confidence = det.confidence,
                    bbox_xyxy  = det.bbox_xyxy,
                    pts_ms     = pts_ms,
                )
                matched_track_ids.add(best_rec.track_id)
                unmatched_det_idxs.remove(det_idx)

        # --- Step 2: create tracks for unmatched detections ----------------
        for det_idx in unmatched_det_idxs:
            det = detections[det_idx]
            rec = TrackRecord(
                track_id   = self._next_id,
                camera_id  = det.camera_id,
                class_name = det.class_name,
                confidence = det.confidence,
                bbox_xyxy  = det.bbox_xyxy,
                pts_ms     = pts_ms,
            )
            self._records[self._next_id] = rec
            self._next_id += 1
            logger.debug("New track #%d (%s)", rec.track_id, rec.class_name)

        # --- Step 3: age unmatched living tracks ---------------------------
        for rec in living:
            if rec.track_id not in matched_track_ids:
                rec.mark_lost()
                if rec.lost_frames >= self.max_age_frames:
                    rec.mark_dead()
                    logger.debug("Track #%d marked DEAD", rec.track_id)

        # --- Step 4: prune dead records past their grace period ------------
        purge_ids = [
            tid
            for tid, r in self._records.items()
            if r.state == TrackState.DEAD
            and r.lost_frames > self.max_age_frames * 2
        ]
        for tid in purge_ids:
            del self._records[tid]

        return self.active_tracks
