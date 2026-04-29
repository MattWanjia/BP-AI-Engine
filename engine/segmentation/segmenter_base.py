"""
Phase 2: Abstract segmentation interface.

Segmentation is intentionally NOT in the always-on hot path.  Running a
segmentation model on every inference frame would 3-5× the GPU cost without
proportional benefit for most use-cases.

Instead, segmentation is trigger-based.  Triggers defined for Phase 2:
  - New track opens (configurable: segment the first N frames)
  - Zone entry (track bbox centroid crosses a configured polygon)
  - Manual operator request via POST /analysis/{event_id}/run

The SegmenterBase defines the contract that both YOLOSegmenter and
SAM2Segmenter must satisfy so the trigger logic in EventManager / routes.py
doesn't need to know which backend is active.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..ingest.frame_packet import FramePacket
from ..core.types import Track, SegmentationResult


class SegmenterBase(ABC):
    """Abstract interface for all segmentation backends (Phase 2)."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights.  Called once during startup if segmentation is enabled."""
        ...

    @abstractmethod
    def segment(
        self,
        frame: FramePacket,
        track: Track,
    ) -> SegmentationResult | None:
        """
        Produce a segmentation mask for the tracked object in the given frame.

        Args:
            frame: The frame in which the track was detected.
            track: The Track whose bounding box is used as the prompt.

        Returns:
            SegmentationResult with mask_ref and mask_area populated,
            or None if segmentation is not available / failed.
        """
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True after a successful call to load()."""
        ...
