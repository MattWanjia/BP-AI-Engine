"""
Discrete PID controller for pan tracking.

Input:  normalised horizontal error in [-1.0, +1.0]
         0.0 = target centred, positive = target right of centre

Output: pan demand in [output_min, output_max]
         positive = pan right, negative = pan left

Anti-windup:
  The integral term is clamped independently by integral_limits before
  summing into the output.  This prevents the integral from accumulating
  to large values during sustained error (e.g. the motor is blocked).

dt handling:
  Tiny dt values (< 1 µs) return 0 and skip the derivative to avoid
  division-by-zero.  Very large dt values (> 0.5 s) skip the derivative
  to avoid a large spike on the first frame after a pause.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_MIN_DT     = 1e-6   # seconds — below this, skip derivative
_MAX_DT_D   = 0.5    # seconds — above this, skip derivative (stale frame)


class PIDController:
    """
    Discrete proportional-integral-derivative controller.

    Thread safety: not thread-safe; call only from the async event loop.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        output_limits:   tuple[float, float] = (-1.0, 1.0),
        integral_limits: tuple[float, float] = (-0.5, 0.5),
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self._out_min, self._out_max         = output_limits
        self._int_min, self._int_max         = integral_limits

        self._integral:     float = 0.0
        self._prev_error:   float = 0.0
        self._initialised:  bool  = False

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Clear accumulated state.  Call on target loss or enable/disable."""
        self._integral    = 0.0
        self._prev_error  = 0.0
        self._initialised = False
        logger.debug("[PID] reset")

    def update(self, error: float, dt: float) -> float:
        """
        Compute controller output for the given error and time delta.

        Args:
            error: Normalised horizontal error (positive = target right).
            dt:    Elapsed time since last call, in seconds.

        Returns:
            Clamped pan demand (positive = move right, negative = move left).
        """
        if dt < _MIN_DT:
            logger.debug("[PID] dt=%.6f too small — returning 0", dt)
            return 0.0

        # Proportional
        p = self.kp * error

        # Integral with anti-windup clamp
        self._integral += error * dt
        self._integral = max(self._int_min, min(self._int_max, self._integral))
        i = self.ki * self._integral

        # Derivative (skip on first call or stale dt to avoid spikes)
        d = 0.0
        if self._initialised and dt < _MAX_DT_D:
            d = self.kd * (error - self._prev_error) / dt

        self._prev_error  = error
        self._initialised = True

        output = p + i + d
        output = max(self._out_min, min(self._out_max, output))

        logger.debug(
            "[PID] error=%.4f  P=%.4f I=%.4f D=%.4f  out=%.4f",
            error, p, i, d, output,
        )
        return output

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def integral(self) -> float:
        return self._integral
