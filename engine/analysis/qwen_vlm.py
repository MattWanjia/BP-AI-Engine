"""
Phase 3 placeholder: Qwen-VL analysis backend.

Qwen-VL is a good choice for on-premise deployments (no data leaving the
network) and is available through both Hugging Face Transformers and Ollama.

To implement:
  Option A — Hugging Face:
    pip install transformers accelerate
    Use AutoModelForCausalLM with the "Qwen/Qwen-VL-Chat" checkpoint.

  Option B — Ollama (simpler, no GPU memory management):
    Install Ollama, pull qwen-vl, POST to http://localhost:11434/api/generate
    with the base64-encoded frame as the image field.

  In either case, build the prompt with prompts.build_event_prompt(), call the
  model, and parse the response with parser.parse_vlm_response().
"""

from __future__ import annotations

import logging

from .vlm_base import VLMBase
from ..core.types import Event, AnalysisResult

logger = logging.getLogger(__name__)


class QwenVLM(VLMBase):
    """
    Qwen-VL analysis backend.

    Phase 3 placeholder — analyze_event returns a stub AnalysisResult.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen-VL-Chat",
        device:     str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device     = device
        self._model     = None
        self._tokenizer = None

    # ------------------------------------------------------------------
    # VLMBase
    # ------------------------------------------------------------------

    async def load(self) -> None:
        # Phase 3 — Hugging Face path:
        #   from transformers import AutoModelForCausalLM, AutoTokenizer
        #   self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        #   self._model = AutoModelForCausalLM.from_pretrained(
        #       self.model_name, device_map=self.device, trust_remote_code=True
        #   ).eval()
        logger.info("[Phase 3 stub] QwenVLM.load() — not yet implemented")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def analyze_event(
        self,
        event:   Event,
        context: dict,
    ) -> AnalysisResult:
        # Phase 3:
        #   prompt = build_event_prompt(event.type, event.camera_id, ...)
        #   response = self._model.chat(tokenizer, query=prompt, history=None)
        #   return parse_vlm_response(event.event_id, event.camera_id, response)
        logger.debug("[Phase 3 stub] QwenVLM.analyze_event() called — returning stub")
        return AnalysisResult(
            event_id            = event.event_id,
            camera_id           = event.camera_id,
            summary             = "[Phase 3 stub] VLM analysis not yet implemented.",
            risk_level          = "unknown",
            recommended_actions = [],
            confidence_note     = "Stub response — Phase 3 not active",
        )
