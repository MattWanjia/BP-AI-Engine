"""
Unit tests for EventManager (no RTSP or model required).

Run with: pytest engine/tests/test_events.py -v
"""

import pytest

from engine.core.enums import EventStatus, TrackState
from engine.core.types import Track
from engine.events.event_manager import EventManager


def _track(
    track_id:  int,
    class_name: str = "person",
    camera_id:  str = "cam_01",
    pts_ms:     int = 1000,
    state:      TrackState = TrackState.ACTIVE,
) -> Track:
    return Track(
        camera_id         = camera_id,
        track_id          = track_id,
        class_name        = class_name,
        confidence        = 0.9,
        bbox_xyxy         = [0.0, 0.0, 100.0, 200.0],
        first_seen_pts_ms = pts_ms,
        last_seen_pts_ms  = pts_ms,
        age_frames        = 1,
        state             = state,
    )


class TestEventManager:
    def test_open_event_on_new_track(self):
        em      = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        changed = em.update_tracks("cam_01", [_track(1)], pts_ms=1000)

        assert len(changed) == 1
        assert changed[0].status == EventStatus.OPEN
        assert changed[0].camera_id == "cam_01"
        assert "person" in changed[0].summary.lower()

    def test_event_type_from_class(self):
        em      = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        changed = em.update_tracks("cam_01", [_track(1, class_name="car")], pts_ms=1000)
        assert changed[0].type == "vehicle_detected"

    def test_no_duplicate_event_for_same_track(self):
        em = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        em.update_tracks("cam_01", [_track(1)], pts_ms=1000)
        changed = em.update_tracks("cam_01", [_track(1, pts_ms=1200)], pts_ms=1200)

        # Second call should not open another event
        opened = [e for e in changed if e.status == EventStatus.OPEN]
        assert len(opened) == 0

    def test_event_closed_after_timeout(self):
        em = EventManager(event_close_timeout_ms=500, cooldown_ms=0)
        em.update_tracks("cam_01", [_track(1)], pts_ms=1000)

        # Advance time past close timeout with no tracks
        changed = em.update_tracks("cam_01", [], pts_ms=2000)

        closed = [e for e in changed if e.status == EventStatus.CLOSED]
        assert len(closed) == 1

    def test_cooldown_prevents_immediate_reopen(self):
        em = EventManager(event_close_timeout_ms=100, cooldown_ms=5000)

        # Open then force-close
        em.update_tracks("cam_01", [_track(1)], pts_ms=1000)
        em.update_tracks("cam_01", [], pts_ms=1200)   # force close

        # Same track reappears during cooldown window
        changed = em.update_tracks("cam_01", [_track(1, pts_ms=1300)], pts_ms=1300)
        reopened = [e for e in changed if e.status == EventStatus.OPEN]
        assert len(reopened) == 0

    def test_two_tracks_two_events(self):
        em = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        changed = em.update_tracks(
            "cam_01",
            [_track(1), _track(2)],
            pts_ms=1000,
        )
        opened = [e for e in changed if e.status == EventStatus.OPEN]
        assert len(opened) == 2

    def test_get_all_events_returns_open_and_closed(self):
        em = EventManager(event_close_timeout_ms=100, cooldown_ms=0)
        em.update_tracks("cam_01", [_track(1)], pts_ms=1000)
        em.update_tracks("cam_01", [], pts_ms=2000)   # close

        all_events = em.get_all_events()
        assert any(e.status == EventStatus.OPEN   for e in all_events) is False
        assert any(e.status == EventStatus.CLOSED for e in all_events) is True

    def test_get_event_by_id(self):
        em      = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        changed = em.update_tracks("cam_01", [_track(1)], pts_ms=1000)
        event   = em.get_event(changed[0].event_id)
        assert event is not None
        assert event.event_id == changed[0].event_id

    def test_event_id_format(self):
        em      = EventManager(event_close_timeout_ms=5000, cooldown_ms=0)
        changed = em.update_tracks("cam_01", [_track(1)], pts_ms=1000)
        assert changed[0].event_id.startswith("evt_cam_01_")
