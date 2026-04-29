"""
Clock utilities.

Centralising time access here makes it easy to swap in a monotonic clock,
a test-injected clock, or a PTP-synchronised clock later without touching
call sites.
"""

import time


def now_ms() -> int:
    """Return the current wall-clock time in milliseconds."""
    return int(time.time() * 1000)
