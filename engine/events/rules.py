"""
Event rule configuration.

Rules define how object classes map to event types and severity levels.
Keeping these as plain dicts/functions makes them easy to override via config
files or a future rule DSL without touching EventManager logic.

Phase 2 / 3 extensions:
  - Zone-based rules (e.g. "person in restricted zone → CRITICAL")
  - Time-window rules (e.g. "vehicle after hours → WARNING")
  - VLM-escalation triggers
"""

from ..core.enums import EventSeverity


# ---------------------------------------------------------------------------
# Class → event type
# ---------------------------------------------------------------------------

CLASS_EVENT_MAP: dict[str, str] = {
    "person":       "person_detected",
    "car":          "vehicle_detected",
    "truck":        "vehicle_detected",
    "bus":          "vehicle_detected",
    "motorcycle":   "vehicle_detected",
    "bicycle":      "vehicle_detected",
    "dog":          "animal_detected",
    "cat":          "animal_detected",
}

DEFAULT_EVENT_TYPE = "object_detected"


def event_type_for_class(class_name: str) -> str:
    """Return the canonical event type string for a detected object class."""
    return CLASS_EVENT_MAP.get(class_name.lower(), DEFAULT_EVENT_TYPE)


# ---------------------------------------------------------------------------
# Event type → severity
# ---------------------------------------------------------------------------

SEVERITY_MAP: dict[str, EventSeverity] = {
    "person_detected":   EventSeverity.WARNING,
    "vehicle_detected":  EventSeverity.INFO,
    "animal_detected":   EventSeverity.INFO,
    "object_detected":   EventSeverity.INFO,
}


def severity_for_event_type(event_type: str) -> EventSeverity:
    """Return the default severity for a given event type."""
    return SEVERITY_MAP.get(event_type, EventSeverity.INFO)
