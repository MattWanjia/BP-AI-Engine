"""
Event deduplication / cooldown tracker.

Prevents event thrashing when a track flickers (briefly disappears and
reappears due to occlusion or low confidence).  After an event is closed for a
given (camera_id, track_id) pair, a new event for the same pair cannot be
opened until cooldown_ms milliseconds have elapsed.

The closed_at dict grows monotonically; evict_stale() should be called
periodically to prevent unbounded memory use on long-running deployments.
"""

from __future__ import annotations


class EventDeduplicator:
    """Cooldown tracker keyed on (camera_id, track_id)."""

    def __init__(self, cooldown_ms: int = 3000) -> None:
        self.cooldown_ms = cooldown_ms
        self._closed_at: dict[tuple[str, int], int] = {}

    def record_close(self, camera_id: str, track_id: int, pts_ms: int) -> None:
        """Record that the event for this track was closed at pts_ms."""
        self._closed_at[(camera_id, track_id)] = pts_ms

    def in_cooldown(self, camera_id: str, track_id: int, pts_ms: int) -> bool:
        """Return True if a new event for this track should be suppressed."""
        closed_at = self._closed_at.get((camera_id, track_id), 0)
        return (pts_ms - closed_at) < self.cooldown_ms

    def evict_stale(self, current_pts_ms: int, ttl_ms: int = 60_000) -> int:
        """
        Remove entries older than ttl_ms.  Returns count of evicted entries.

        Call this from a periodic maintenance task to bound memory usage.
        """
        stale = [
            k for k, t in self._closed_at.items()
            if current_pts_ms - t > ttl_ms
        ]
        for k in stale:
            del self._closed_at[k]
        return len(stale)
