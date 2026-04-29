"""
Internal mutable track state used by the IOU tracker.

This is a plain Python object (not Pydantic) because it is mutated in place
on every frame.  It is converted to an immutable Track (Pydantic model) when
it needs to leave this layer, ensuring external consumers can never
accidentally mutate tracker state.
"""

from __future__ import annotations

from ..core.types import Track
from ..core.enums import TrackState


class TrackRecord:
    """
    Mutable per-track bookkeeping record.

    Lifetime:
      1. Created when a new detection has no matching existing track.
      2. Updated each frame a matching detection is found.
      3. Marked LOST when no match is found; lost_frames incremented.
      4. Marked DEAD when lost_frames exceeds max_age.
      5. Pruned from the tracker dictionary after a grace period.
    """

    def __init__(
        self,
        track_id:   int,
        camera_id:  str,
        class_name: str,
        confidence: float,
        bbox_xyxy:  list[float],
        pts_ms:     int,
    ) -> None:
        self.track_id          = track_id
        self.camera_id         = camera_id
        self.class_name        = class_name
        self.confidence        = confidence
        self.bbox_xyxy         = bbox_xyxy
        self.first_seen_pts_ms = pts_ms
        self.last_seen_pts_ms  = pts_ms
        self.age_frames        = 1
        self.lost_frames       = 0
        self.state             = TrackState.ACTIVE

    def matched(
        self,
        class_name: str,
        confidence: float,
        bbox_xyxy:  list[float],
        pts_ms:     int,
    ) -> None:
        """Apply a matched detection to this track."""
        self.class_name       = class_name
        self.confidence       = confidence
        self.bbox_xyxy        = bbox_xyxy
        self.last_seen_pts_ms = pts_ms
        self.age_frames      += 1
        self.lost_frames      = 0
        self.state            = TrackState.ACTIVE

    def mark_lost(self) -> None:
        """Called when no detection matched this track in the current frame."""
        self.state        = TrackState.LOST
        self.lost_frames += 1

    def mark_dead(self) -> None:
        self.state = TrackState.DEAD

    def to_track(self) -> Track:
        """Snapshot to an immutable Pydantic Track for external consumers."""
        return Track(
            camera_id         = self.camera_id,
            track_id          = self.track_id,
            class_name        = self.class_name,
            confidence        = self.confidence,
            bbox_xyxy         = list(self.bbox_xyxy),
            first_seen_pts_ms = self.first_seen_pts_ms,
            last_seen_pts_ms  = self.last_seen_pts_ms,
            age_frames        = self.age_frames,
            state             = self.state,
        )
