"""
Phase 3: Abstract VLM (Vision-Language Model) analysis interface.

VLM analysis is event-driven, NOT frame-driven.  Running a multi-billion
parameter model on every detection frame would be prohibitively expensive.
Instead, analysis is triggered by event lifecycle transitions:

  Trigger points (Phase 3):
    - Event OPEN with high-severity class (e.g. person after hours)
    - Event escalation (track loiters beyond time threshold)
    - Manual operator request: POST /analysis/{event_id}/run

The VLMBase contract ensures the EventManager / route handlers don't need
to know whether the backend is a local Qwen-VL model, an Ollama endpoint,
or an OpenAI-compatible API.

Note: analyze_event is async because VLM inference can be slow (1-10 s) and
must not block the event loop.  Run it in a background task or thread pool.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..core.types import Event, AnalysisResult


class VLMBase(ABC):
    """Abstract interface for VLM analysis backends (Phase 3)."""

    @abstractmethod
    async def load(self) -> None:
        """Load / initialise the model or API client.  Called once at startup."""
        ...

    @abstractmethod
    async def analyze_event(
        self,
        event:   Event,
        context: dict,
    ) -> AnalysisResult:
        """
        Analyse a security event using a vision-language model.

        Args:
            event:   The Event to analyse.
            context: Additional context dict.  Expected keys (Phase 3):
                       "frame_bytes"  — JPEG-encoded snapshot of the key frame
                       "track_history" — list of Track dicts for temporal context
                       "camera_label"  — human-readable camera location string

        Returns:
            AnalysisResult with summary, risk_level, and recommended_actions.
        """
        ...

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """True after a successful call to load()."""
        ...
