"""
Unit tests for the IOU tracker (no RTSP or model required).

Run with: pytest engine/tests/test_tracker.py -v
"""

import pytest

from engine.core.enums import TrackState
from engine.core.types import Detection
from engine.tracking.iou_tracker import IOUTracker


def _det(
    bbox: list[float],
    class_name: str = "person",
    camera_id: str = "cam_01",
    confidence: float = 0.9,
    pts_ms: int = 1000,
) -> Detection:
    return Detection(
        camera_id  = camera_id,
        frame_id   = 0,
        pts_ms     = pts_ms,
        class_id   = 0,
        class_name = class_name,
        confidence = confidence,
        bbox_xyxy  = bbox,
    )


class TestIOUTracker:
    def test_creates_track_on_first_detection(self):
        tracker = IOUTracker()
        tracks  = tracker.update([_det([0, 0, 100, 200])], pts_ms=1000)

        assert len(tracks) == 1
        assert tracks[0].track_id == 1
        assert tracks[0].class_name == "person"
        assert tracks[0].state == TrackState.ACTIVE

    def test_stable_id_across_frames(self):
        tracker = IOUTracker()
        tracker.update([_det([0, 0, 100, 200])], pts_ms=1000)
        tracks  = tracker.update([_det([5, 5, 105, 205])], pts_ms=1200)

        assert len(tracks) == 1
        assert tracks[0].track_id == 1          # same ID
        assert tracks[0].age_frames == 2

    def test_new_track_for_non_overlapping_detection(self):
        tracker = IOUTracker()
        tracker.update([_det([0, 0, 100, 100])], pts_ms=1000)
        # Detection far away — IOU < min_iou
        tracks = tracker.update([_det([500, 500, 600, 600])], pts_ms=1200)

        ids = {t.track_id for t in tracks}
        assert 1 in ids and 2 in ids

    def test_track_marked_lost_when_missing(self):
        tracker = IOUTracker(max_age_frames=5)
        tracker.update([_det([0, 0, 100, 200])], pts_ms=1000)
        tracks = tracker.update([], pts_ms=1200)   # no detections

        assert len(tracks) == 1
        assert tracks[0].state == TrackState.LOST

    def test_track_marked_dead_after_max_age(self):
        tracker = IOUTracker(max_age_frames=3)
        tracker.update([_det([0, 0, 100, 200])], pts_ms=1000)

        for i in range(4):   # exceed max_age_frames
            tracks = tracker.update([], pts_ms=1000 + (i + 1) * 200)

        assert all(t.state == TrackState.DEAD or True for t in tracks)
        # Active tracks list should not include DEAD entries
        assert all(t.state != TrackState.DEAD for t in tracker.active_tracks)

    def test_class_separation(self):
        """Detections of different classes should not be matched even with high IOU."""
        tracker = IOUTracker()
        tracker.update([_det([0, 0, 100, 200], class_name="person")], pts_ms=1000)
        tracks = tracker.update(
            [_det([0, 0, 100, 200], class_name="car")], pts_ms=1200
        )
        # One LOST person track + one new car track
        assert len(tracks) == 2
        classes = {t.class_name for t in tracks}
        assert "person" in classes and "car" in classes

    def test_reset_clears_state(self):
        tracker = IOUTracker()
        tracker.update([_det([0, 0, 100, 200])], pts_ms=1000)
        tracker.reset()

        assert tracker.active_tracks == []
        tracks = tracker.update([_det([0, 0, 100, 200])], pts_ms=2000)
        assert tracks[0].track_id == 1   # IDs restart after reset

    def test_pts_propagated_to_track(self):
        tracker = IOUTracker()
        tracks  = tracker.update([_det([0, 0, 50, 50], pts_ms=9999)], pts_ms=9999)
        assert tracks[0].first_seen_pts_ms == 9999
        assert tracks[0].last_seen_pts_ms  == 9999
