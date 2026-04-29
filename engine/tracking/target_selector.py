"""
Target selection layer for the visual tracking pipeline.

Responsibility:
  Given a list of active tracks, choose exactly ONE to follow.
  Maintain that selection stably across frames despite noise and occlusions.

Selection policy (scoring):
  Candidates are scored on four weighted criteria:

    score = 0.30 * area_score          (prefer larger, closer objects)
          + 0.40 * centre_score        (prefer objects near the frame centre)
          + 0.15 * confidence_score    (prefer high-confidence detections)
          + 0.15 * age_score           (prefer stable, older tracks)

  All four components are normalised to [0, 1].

Hysteresis (sticky target):
  Once a target is selected, it is kept until:
    a) It disappears for max_lost_frames_before_reselect consecutive frames.
    b) A clearly better candidate emerges (score margin > target_switch_margin).

  This prevents the selector from hopping between similar objects.

Class filter:
  If TrackingConfig.target_class is set, only tracks with that class_name
  are eligible.  Useful for "track only people" mode.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..core.types import Track
from ..core.enums import TrackState
from .config import TrackingConfig

logger = logging.getLogger(__name__)


def _bbox_centre(bbox: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _bbox_area(bbox: list[float]) -> float:
    x1, y1, x2, y2 = bbox
    return max(0.0, (x2 - x1) * (y2 - y1))


class TargetSelector:
    """
    Single-target selector with hysteresis and class filtering.

    Not thread-safe; runs on the async event loop.
    """

    def __init__(self, config: TrackingConfig) -> None:
        self._cfg               = config
        self._active_id:  Optional[int] = None
        self._lost_frames: int          = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Drop any active selection.  Call on tracking enable/disable."""
        self._active_id   = None
        self._lost_frames = 0
        logger.debug("[TargetSelector] reset")

    def update(
        self,
        tracks:       list[Track],
        frame_width:  int,
        frame_height: int,
    ) -> Optional[Track]:
        """
        Return the selected target track for this frame, or None.

        Args:
            tracks:       All non-DEAD tracks from the tracker.
            frame_width:  Frame pixel width (for centre proximity scoring).
            frame_height: Frame pixel height (for area normalisation).

        Returns:
            The selected Track, or None if no suitable target exists.
        """
        frame_area = frame_width * frame_height
        frame_cx   = frame_width  / 2.0

        # -- Filter candidates ------------------------------------------------
        candidates = self._filter_candidates(tracks)

        if not candidates:
            return self._handle_no_candidates(tracks)

        self._lost_frames = 0

        # -- Retain current target if still visible ---------------------------
        if self._active_id is not None:
            current = next(
                (t for t in candidates if t.track_id == self._active_id), None
            )
            if current is not None:
                # Only switch if another candidate is significantly better
                best = self._best(candidates, frame_cx, frame_area)
                if best.track_id != self._active_id:
                    current_score = self._score(current, frame_cx, frame_area)
                    best_score    = self._score(best,    frame_cx, frame_area)
                    if best_score > current_score + self._cfg.target_switch_margin:
                        logger.info(
                            "[TargetSelector] Switch: #%d → #%d  (score %.3f → %.3f)",
                            self._active_id, best.track_id, current_score, best_score,
                        )
                        self._active_id = best.track_id
                        return best
                return current
            # Active target not in confirmed candidates → fall through to reselect

        # -- Fresh selection --------------------------------------------------
        best = self._best(candidates, frame_cx, frame_area)
        logger.info(
            "[TargetSelector] Selected track #%d (%s)  score=%.3f",
            best.track_id, best.class_name,
            self._score(best, frame_cx, frame_area),
        )
        self._active_id = best.track_id
        return best

    @property
    def active_track_id(self) -> Optional[int]:
        return self._active_id

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _filter_candidates(self, tracks: list[Track]) -> list[Track]:
        """Return tracks that are ACTIVE and pass confidence + class gates."""
        out = []
        for t in tracks:
            if t.state != TrackState.ACTIVE:
                continue
            if t.confidence < self._cfg.min_detection_confidence:
                continue
            if self._cfg.target_class and t.class_name != self._cfg.target_class:
                continue
            out.append(t)
        return out

    def _handle_no_candidates(self, tracks: list[Track]) -> Optional[Track]:
        """
        Called when no confirmed candidate exists.

        Increments the lost-frames counter.  Before reselection threshold is
        reached, also checks if the active target still appears in LOST state
        so the Kalman filter can coast on prediction.
        """
        if self._active_id is None:
            return None

        self._lost_frames += 1

        if self._lost_frames >= self._cfg.max_lost_frames_before_reselect:
            logger.info(
                "[TargetSelector] Track #%d lost for %d frames — deselecting",
                self._active_id, self._lost_frames,
            )
            self._active_id   = None
            self._lost_frames = 0
            return None

        # Return the LOST version of the active track so the controller can
        # still coast on Kalman prediction for a few frames.
        lost = next((t for t in tracks
                     if t.track_id == self._active_id
                     and t.state == TrackState.LOST), None)
        return lost

    def _score(
        self,
        track:       Track,
        frame_cx:    float,
        frame_area:  float,
    ) -> float:
        """Compute a [0, 1] desirability score for a track."""
        # Normalise area (saturates at 50% of frame to avoid huge-object bias)
        area       = _bbox_area(track.bbox_xyxy)
        area_score = min(1.0, area / max(1.0, frame_area * 0.50))

        # Centre proximity (0 = edge, 1 = dead centre)
        cx, _      = _bbox_centre(track.bbox_xyxy)
        centre_score = 1.0 - min(1.0, abs(cx - frame_cx) / max(1.0, frame_cx))

        # Confidence already in [0, 1]
        conf_score = track.confidence

        # Track age — saturates at 30 frames (≈ 4 seconds at 7 FPS)
        age_score = min(1.0, track.age_frames / 30.0)

        return (0.30 * area_score
              + 0.40 * centre_score
              + 0.15 * conf_score
              + 0.15 * age_score)

    def _best(
        self,
        candidates: list[Track],
        frame_cx:   float,
        frame_area: float,
    ) -> Track:
        return max(candidates, key=lambda t: self._score(t, frame_cx, frame_area))
