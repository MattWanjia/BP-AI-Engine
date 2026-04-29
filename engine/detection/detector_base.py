"""
Abstract detector interface.

Keeping this thin allows the backend to be swapped from Ultralytics to ONNX
Runtime, TensorRT, or OpenVINO without touching any code above this layer.
The only contract is: given a FramePacket, return list[Detection].
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..ingest.frame_packet import FramePacket
from ..core.types import Detection


class DetectorBase(ABC):
    """Base class for all detection backends."""

    @abstractmethod
    def load(self) -> None:
        """
        Load model weights into memory / onto device.
        Called once during application startup, not on every request.
        """
        ...

    @abstractmethod
    def detect(self, frame: FramePacket) -> list[Detection]:
        """
        Run inference on a single frame.

        Args:
            frame: Decoded frame with image (BGR, H×W×3 uint8) and metadata.

        Returns:
            List of Detection objects.  Coordinates are in pixel space (xyxy).
            Returns an empty list when nothing is detected.
        """
        ...

    @property
    @abstractmethod
    def class_names(self) -> dict[int, str]:
        """Map of class_id → human-readable class name."""
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True after a successful call to load()."""
        ...
