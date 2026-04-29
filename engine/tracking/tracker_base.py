"""
Abstract tracker interface.

Separating the interface from the implementation means the Phase 1 IOU tracker
can be swapped for ByteTrack, SORT, or BoT-SORT later by implementing this
abstract class without modifying the processing pipeline.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Detection, Track


class TrackerBase(ABC):
    """Abstract interface for all tracking backends."""

    @abstractmethod
    def update(self, detections: list[Detection], pts_ms: int) -> list[Track]:
        """
        Ingest a new batch of detections and return the current active tracks.

        Args:
            detections: Detections from the current frame (may be empty).
            pts_ms:     Frame presentation timestamp in milliseconds.

        Returns:
            List of Track objects whose state is ACTIVE or LOST.
            DEAD tracks are pruned internally and not returned.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Clear all track state.  Used when a stream reconnects."""
        ...

    @property
    @abstractmethod
    def active_tracks(self) -> list[Track]:
        """Return the current non-DEAD tracks without advancing state."""
        ...
