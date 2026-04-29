"""
Ultralytics YOLO detection backend.

Uses the Ultralytics high-level Python API because it handles preprocessing,
NMS, and output parsing internally.  The clean DetectorBase interface means
this class can be replaced by an ONNX/TensorRT implementation later with zero
changes to the pipeline above it.

Design choices:
  - Model is loaded once in load() and reused across frames (thread-unsafe for
    multi-camera parallel inference; each camera shares the model but inference
    is serialised through the single async event loop in Phase 1).
  - verbose=False suppresses per-frame console output from Ultralytics.
  - target_classes filter is applied after inference rather than inside the
    model so the same model weights work for any class subset.
"""

from __future__ import annotations

import logging
from typing import Optional

from .detector_base import DetectorBase
from ..ingest.frame_packet import FramePacket
from ..core.types import Detection

logger = logging.getLogger(__name__)


class YOLODetector(DetectorBase):
    """Ultralytics YOLO detection backend (YOLOv8 / YOLOv11)."""

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        device: str = "cpu",
        target_classes: Optional[list[str]] = None,
    ) -> None:
        self.model_path           = model_path
        self.confidence_threshold = confidence_threshold
        self.device               = device
        # Convert to set for O(1) lookup; None means accept all classes
        self._target_classes: Optional[set[str]] = (
            set(target_classes) if target_classes else None
        )
        self._model      = None
        self._class_map: dict[int, str] = {}

    # ------------------------------------------------------------------
    # DetectorBase implementation
    # ------------------------------------------------------------------

    def load(self) -> None:
        """Import and initialise Ultralytics YOLO.  Raises on failure."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for YOLODetector. "
                "Install it with: pip install ultralytics"
            ) from exc

        logger.info("Loading YOLO model: %s on %s", self.model_path, self.device)
        self._model = YOLO(self.model_path)
        self._model.to(self.device)

        # Build class map from model metadata
        self._class_map = {int(k): v for k, v in self._model.names.items()}
        logger.info(
            "YOLO model loaded — %d classes, conf≥%.2f",
            len(self._class_map),
            self.confidence_threshold,
        )

    def detect(self, frame: FramePacket) -> list[Detection]:
        if self._model is None:
            raise RuntimeError("YOLODetector.load() must be called before detect()")

        results = self._model(
            frame.image,
            conf    = self.confidence_threshold,
            verbose = False,
        )

        detections: list[Detection] = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                class_id   = int(box.cls[0])
                class_name = self._class_map.get(class_id, str(class_id))

                if self._target_classes and class_name not in self._target_classes:
                    continue

                detections.append(
                    Detection(
                        camera_id  = frame.camera_id,
                        frame_id   = frame.frame_id,
                        pts_ms     = frame.pts_ms,
                        class_id   = class_id,
                        class_name = class_name,
                        confidence = float(box.conf[0]),
                        bbox_xyxy  = box.xyxy[0].tolist(),
                    )
                )

        return detections

    @property
    def class_names(self) -> dict[int, str]:
        return self._class_map

    @property
    def is_loaded(self) -> bool:
        return self._model is not None
