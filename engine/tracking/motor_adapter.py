"""
Motor command adapter — converts PID output to timed step commands.

Architecture principle:
  The PID controller produces a continuous demand signal in [-1, +1].
  The Arduino stepper accepts only discrete single-step commands ('F'/'B').
  This layer bridges them: it schedules step commands at a rate proportional
  to the PID demand magnitude, subject to rate limits.

Step rate mapping:
  |pid_output|  →  step_interval (seconds between commands)
  min threshold   →  no command (motor idle)
  min threshold   →  max_step_interval_sec  (slowest stepping)
  1.0 (maximum)  →  min_step_interval_sec  (fastest stepping)

  The step interval decreases linearly with |pid_output|:
    interval = max_interval - (max_interval - min_interval) * |pid_output|

  This gives proportional-speed pan that slows near the target and
  speeds up when far off centre.

Motor command direction:
  pid_output > 0  →  "right"  (target is right of centre)
  pid_output < 0  →  "left"   (target is left of centre)

Separation of concerns:
  This class decides WHEN to command a step and in which direction.
  It does NOT perform the serial write — it returns a direction string
  ("left", "right", "none").  The TrackingController embeds this in the
  TrackingTelemetry broadcast.  The C++ app receives it and calls
  SerialPanController::stepForward() / stepBackward() directly.

  This keeps the Python engine free of any serial dependency.
"""

from __future__ import annotations

import logging

from .config import MotorConfig

logger = logging.getLogger(__name__)


class MotorScheduler:
    """
    Rate-limited step scheduler for the pan motor.

    Thread safety: not thread-safe; single-threaded async loop only.
    """

    def __init__(self, config: MotorConfig) -> None:
        self._cfg           = config
        self._last_step_t:  float = 0.0

    def reset(self) -> None:
        self._last_step_t = 0.0
        logger.debug("[MotorScheduler] reset")

    def apply(self, pid_output: float, now: float) -> str:
        """
        Decide whether to command a motor step this tick.

        Args:
            pid_output: PID controller output in [-1.0, +1.0].
            now:        Current monotonic time in seconds.

        Returns:
            "left"  — command one backward step
            "right" — command one forward step
            "none"  — no command this tick
        """
        magnitude = abs(pid_output)

        # Below threshold — motor stays still
        if magnitude < self._cfg.min_command_threshold:
            return "none"

        # Compute inter-step interval: shorter = faster = stronger correction
        # Normalise magnitude to [0, 1] range relative to threshold
        normalised = min(1.0, (magnitude - self._cfg.min_command_threshold)
                               / (1.0 - self._cfg.min_command_threshold))

        interval = (self._cfg.max_step_interval_sec
                    - (self._cfg.max_step_interval_sec - self._cfg.min_step_interval_sec)
                    * normalised)

        # Rate limiter: only step if enough time has elapsed
        if now - self._last_step_t < interval:
            return "none"

        self._last_step_t = now

        direction = "right" if pid_output > 0 else "left"
        logger.debug(
            "[MotorScheduler] step=%s  pid=%.3f  interval=%.3fs",
            direction, pid_output, interval,
        )
        return direction

    def idle(self) -> str:
        """Explicitly idle the motor (deadband, lost target, disabled)."""
        return "none"
