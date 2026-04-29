"""
Shared enumerations used across all engine layers.

Using str-based enums so they serialize cleanly through Pydantic and JSON
without needing a custom encoder.
"""

from enum import Enum


class TrackState(str, Enum):
    ACTIVE = "active"   # Detection matched this frame
    LOST   = "lost"     # No match this frame, still within max_age window
    DEAD   = "dead"     # Exceeded max_age; removed from active set


class EventStatus(str, Enum):
    OPEN   = "open"
    CLOSED = "closed"


class EventSeverity(str, Enum):
    INFO     = "info"
    WARNING  = "warning"
    CRITICAL = "critical"


class EventType(str, Enum):
    PERSON_DETECTED  = "person_detected"
    VEHICLE_DETECTED = "vehicle_detected"
    OBJECT_DETECTED  = "object_detected"
