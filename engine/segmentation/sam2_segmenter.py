"""
Phase 2 placeholder: SAM2 (Segment Anything Model 2) backend.

SAM2 produces higher-quality masks than YOLOv8-seg, especially for partial
occlusions and irregular shapes.  It accepts a bounding box prompt which maps
directly to Track.bbox_xyxy.

To implement:
  1. pip install segment-anything-2
  2. Download a SAM2 checkpoint (sam2_hiera_tiny.pt is a good start)
  3. Build the SAM2ImagePredictor, set the image, call predict() with the
     track bbox as box prompt, save the resulting mask PNG
  4. Populate mask_ref using ArtifactStore.mask_path()

SAM2 inference is significantly slower than YOLO-seg.  Keep it off the hot
path; run it in a separate thread pool via asyncio.run_in_executor() in Phase 2.
"""

from __future__ import annotations

import logging

from .segmenter_base import SegmenterBase
from ..ingest.frame_packet import FramePacket
from ..core.types import Track, SegmentationResult

logger = logging.getLogger(__name__)


class SAM2Segmenter(SegmenterBase):
    """
    SAM2 segmentation backend.

    Phase 2 placeholder — all methods are stubs that return None.
    """

    def __init__(
        self,
        checkpoint_path: str = "sam2_hiera_tiny.pt",
        config_path:     str = "sam2_hiera_t.yaml",
        device:          str = "cpu",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.config_path     = config_path
        self.device          = device
        self._predictor      = None

    # ------------------------------------------------------------------
    # SegmenterBase
    # ------------------------------------------------------------------

    def load(self) -> None:
        # Phase 2:
        #   from sam2.build_sam import build_sam2
        #   from sam2.sam2_image_predictor import SAM2ImagePredictor
        #   sam2 = build_sam2(self.config_path, self.checkpoint_path, device=self.device)
        #   self._predictor = SAM2ImagePredictor(sam2)
        logger.info("[Phase 2 stub] SAM2Segmenter.load() — not yet implemented")

    @property
    def is_loaded(self) -> bool:
        return self._predictor is not None

    def segment(
        self,
        frame: FramePacket,
        track: Track,
    ) -> SegmentationResult | None:
        # Phase 2:
        #   self._predictor.set_image(frame.image)
        #   masks, scores, _ = self._predictor.predict(
        #       box=np.array(track.bbox_xyxy), multimask_output=False
        #   )
        #   mask = masks[0]; area = float(mask.sum())
        #   mask_ref = artifact_store.mask_path(track.camera_id, event_id, track.track_id)
        #   cv2.imwrite(mask_ref, (mask * 255).astype(np.uint8))
        #   return SegmentationResult(...)
        logger.debug("[Phase 2 stub] SAM2Segmenter.segment() called — returning None")
        return None
