"""
Phase 2 placeholder: YOLOv8-seg segmentation backend.

To implement:
  1. pip install ultralytics
  2. Download a -seg model (e.g. yolov8n-seg.pt)
  3. Replace the stub bodies below with real inference code following the
     same pattern as YOLODetector.detect()
  4. Persist masks via ArtifactStore and populate mask_ref / mask_area fields
"""

from __future__ import annotations

import logging

from .segmenter_base import SegmenterBase
from ..ingest.frame_packet import FramePacket
from ..core.types import Track, SegmentationResult

logger = logging.getLogger(__name__)


class YOLOSegmenter(SegmenterBase):
    """
    YOLOv8-seg segmentation backend.

    Phase 2 placeholder — all methods are stubs that return None.
    """

    def __init__(
        self,
        model_path: str = "yolov8n-seg.pt",
        device:     str = "cpu",
    ) -> None:
        self.model_path = model_path
        self.device     = device
        self._model     = None

    # ------------------------------------------------------------------
    # SegmenterBase
    # ------------------------------------------------------------------

    def load(self) -> None:
        # Phase 2: from ultralytics import YOLO; self._model = YOLO(self.model_path)
        logger.info("[Phase 2 stub] YOLOSegmenter.load() — not yet implemented")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def segment(
        self,
        frame: FramePacket,
        track: Track,
    ) -> SegmentationResult | None:
        # Phase 2: run model(frame.image), crop to track.bbox_xyxy, save mask
        logger.debug("[Phase 2 stub] YOLOSegmenter.segment() called — returning None")
        return None
