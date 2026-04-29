"""
EventManager — drives the event lifecycle from track updates.

Runtime-only by design:
  All state is in-memory.  There is no database write path here.
  BPCameraApp is responsible for persisting any events it cares about.
  The engine's job is to signal what is happening now, not to be an
  event history store.

Phase 1 lifecycle rules:
  OPEN   — new ACTIVE track appears (after cooldown)
  UPDATE — track seen again (timestamp updated; not re-broadcast separately)
  CLOSE  — track absent for > event_close_timeout_ms

Force-close on reconnect:
  When a camera stream reconnects, all open events for that camera are
  immediately closed via force_close_all_for_camera().  This prevents ghost
  events left open because their tracks never got a "track died" signal.
"""

from __future__ import annotations

import logging
from typing import Optional

from ..core.types import Track, Event
from ..core.enums import EventStatus, TrackState
from ..core.clock import now_ms
from .rules import event_type_for_class, severity_for_event_type
from .dedupe import EventDeduplicator

logger = logging.getLogger(__name__)

_MAX_CLOSED_EVENTS = 10_000


class EventManager:
    """In-memory event state machine driven by per-camera track updates."""

    def __init__(
        self,
        event_close_timeout_ms: int = 5000,
        cooldown_ms:            int = 3000,
    ) -> None:
        self.event_close_timeout_ms = event_close_timeout_ms

        self._track_to_event: dict[tuple[str, int], str] = {}
        self.active_events:   dict[str, Event]           = {}
        self.closed_events:   dict[str, Event]           = {}
        self._last_seen:      dict[tuple[str, int], int] = {}
        self._dedupe          = EventDeduplicator(cooldown_ms=cooldown_ms)
        self._counters:       dict[str, int]             = {}

    # ------------------------------------------------------------------
    # Core update path
    # ------------------------------------------------------------------

    def update_tracks(
        self,
        camera_id: str,
        tracks:    list[Track],
        pts_ms:    int,
    ) -> list[Event]:
        """
        Process the current frame's track list for one camera.

        Returns events whose status changed this call (opened or closed).
        The caller is responsible for broadcasting these as event_update
        WebSocket messages.
        """
        changed: list[Event] = []

        # Update last-seen and open/update events for visible tracks
        for track in tracks:
            key = (camera_id, track.track_id)
            self._last_seen[key] = pts_ms

            if key in self._track_to_event:
                event_id = self._track_to_event[key]
                event    = self.active_events.get(event_id)
                if event:
                    updated = event.model_copy(
                        update={"last_update_pts_ms": pts_ms}
                    )
                    self.active_events[event_id] = updated
                    # No changed.append — per-frame timestamp updates are
                    # covered by detection_update; event_update is lifecycle only
            else:
                if self._dedupe.in_cooldown(camera_id, track.track_id, pts_ms):
                    continue
                event = self._open_event(camera_id, track, pts_ms)
                changed.append(event)

        # Close events for tracks that have been absent too long
        for key in list(self._track_to_event):
            if key[0] != camera_id:
                continue
            last_seen = self._last_seen.get(key, 0)
            if pts_ms - last_seen > self.event_close_timeout_ms:
                event = self._close_event(key, pts_ms)
                if event:
                    changed.append(event)

        self._dedupe.evict_stale(pts_ms)
        self._trim_closed_events()
        return changed

    # ------------------------------------------------------------------
    # Reconnect support
    # ------------------------------------------------------------------

    def force_close_all_for_camera(
        self, camera_id: str, pts_ms: Optional[int] = None
    ) -> list[Event]:
        """
        Immediately close every open event for camera_id.

        Called when a camera stream reconnects so stale open events are
        not left dangling indefinitely.  The caller broadcasts the returned
        events as event_update (status=closed) WebSocket messages.
        """
        if pts_ms is None:
            pts_ms = now_ms()

        closed: list[Event] = []
        for key in list(self._track_to_event):
            if key[0] != camera_id:
                continue
            event = self._close_event(key, pts_ms)
            if event:
                closed.append(event)

        if closed:
            logger.info(
                "[%s] Force-closed %d event(s) on stream reconnect",
                camera_id, len(closed),
            )
        return closed

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_all_events(
        self,
        camera_id: Optional[str] = None,
        status:    Optional[str] = None,
    ) -> list[Event]:
        events = list(self.active_events.values()) + list(self.closed_events.values())
        if camera_id:
            events = [e for e in events if e.camera_id == camera_id]
        if status:
            events = [e for e in events if e.status == status]
        return sorted(events, key=lambda e: e.start_pts_ms, reverse=True)

    def get_event(self, event_id: str) -> Optional[Event]:
        return self.active_events.get(event_id) or self.closed_events.get(event_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _make_event_id(self, camera_id: str) -> str:
        count = self._counters.get(camera_id, 0) + 1
        self._counters[camera_id] = count
        safe = camera_id.replace("-", "_").replace(":", "_")
        return f"evt_{safe}_{count:06d}"

    def _open_event(self, camera_id: str, track: Track, pts_ms: int) -> Event:
        event_type = event_type_for_class(track.class_name)
        event = Event(
            event_id           = self._make_event_id(camera_id),
            camera_id          = camera_id,
            type               = event_type,
            severity           = severity_for_event_type(event_type),
            status             = EventStatus.OPEN,
            start_pts_ms       = pts_ms,
            last_update_pts_ms = pts_ms,
            track_ids          = [track.track_id],
            summary            = f"New {track.class_name} detected (track #{track.track_id})",
        )
        self._track_to_event[(camera_id, track.track_id)] = event.event_id
        self.active_events[event.event_id] = event
        logger.info("[%s] Event OPEN: %s (%s)", camera_id, event.event_id, event.type)
        return event

    def _close_event(
        self, key: tuple[str, int], pts_ms: int
    ) -> Optional[Event]:
        event_id = self._track_to_event.pop(key, None)
        if event_id is None:
            return None
        event = self.active_events.pop(event_id, None)
        if event is None:
            return None

        closed = event.model_copy(
            update={"status": EventStatus.CLOSED, "last_update_pts_ms": pts_ms}
        )
        self.closed_events[event_id] = closed
        self._last_seen.pop(key, None)
        self._dedupe.record_close(key[0], key[1], pts_ms)
        logger.info("[%s] Event CLOSED: %s", key[0], event_id)
        return closed

    def _trim_closed_events(self) -> None:
        if len(self.closed_events) <= _MAX_CLOSED_EVENTS:
            return
        sorted_ids = sorted(
            self.closed_events,
            key=lambda eid: self.closed_events[eid].last_update_pts_ms,
        )
        for eid in sorted_ids[: len(sorted_ids) // 4]:
            del self.closed_events[eid]
