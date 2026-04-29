"""
Phase 3: VLM response parser.

Extracts a structured AnalysisResult from raw VLM text output.
Attempts JSON extraction first; returns None on unrecoverable parse failure
so the caller can decide whether to retry or log the raw text.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from ..core.types import AnalysisResult

logger = logging.getLogger(__name__)


def parse_vlm_response(
    event_id:  str,
    camera_id: str,
    raw_text:  str,
) -> Optional[AnalysisResult]:
    """
    Parse a VLM response string into an AnalysisResult.

    Strategy:
      1. Find the outermost JSON object in raw_text (handles models that
         add preamble or trailing text despite the system prompt).
      2. Extract known fields; use safe defaults for missing ones.
      3. Return None if no JSON is found.

    Args:
        event_id:  The event this analysis belongs to.
        camera_id: Camera ID for the result.
        raw_text:  Raw string output from the VLM.

    Returns:
        Populated AnalysisResult, or None if parsing fails.
    """
    start = raw_text.find("{")
    end   = raw_text.rfind("}") + 1

    if start == -1 or end <= start:
        logger.warning(
            "VLM response for %s contains no JSON object: %.120s",
            event_id, raw_text,
        )
        return None

    try:
        data = json.loads(raw_text[start:end])
    except json.JSONDecodeError as exc:
        logger.warning("VLM JSON decode failed for %s: %s", event_id, exc)
        return None

    try:
        return AnalysisResult(
            event_id            = event_id,
            camera_id           = camera_id,
            summary             = str(data.get("summary", "")),
            risk_level          = str(data.get("risk_level", "unknown")),
            recommended_actions = list(data.get("recommended_actions", [])),
            confidence_note     = data.get("confidence_note"),
        )
    except Exception as exc:
        logger.warning("AnalysisResult construction failed for %s: %s", event_id, exc)
        return None
