"""
Configuration dataclasses for the visual tracking pipeline.

All values are conservative safe defaults — designed to avoid motor chatter,
oscillation, and runaway behaviour on first run.  Tune via the REST API or
environment after observing the system in the field.

Tuning guide (quick reference):
  target_deadband_norm    Increase if motor twitches around center. Start 0.05.
  kp                      Increase for faster response. Decrease if oscillating.
  kd                      Increase to dampen overshoot. Too high = jitter.
  min_step_interval_sec   Lower = faster max speed. 0.03 ≈ 33 steps/sec.
  max_step_interval_sec   Upper bound on slowest step rate. Controls minimum speed.
  min_command_threshold   Minimum PID output to command a step. Increase to
                          suppress weak/noisy corrections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrackingConfig:
    """High-level tracking behaviour."""

    # Enable/disable tracking (overridden at runtime via REST API).
    enabled: bool = False

    # Which camera stream to track on (e.g. "cam_day").
    camera_id: str = ""

    # Detection frame rate consumed by the tracking loop.
    # Matches the camera's inference_fps — no independent timer needed.
    detector_fps: float = 7.0

    # Discard detections below this confidence from target selection.
    min_detection_confidence: float = 0.50

    # Normalised horizontal deadband: no motor command when |error_norm| < this.
    # 0.05 = target must be >5% of half-frame-width off-centre to trigger motion.
    target_deadband_norm: float = 0.05

    # If the selected target is absent for this many seconds, reselect.
    target_lost_timeout_sec: float = 0.75

    # How many consecutive frames without a match before declaring target lost.
    max_lost_frames_before_reselect: int = 8

    # Optional class constraint.  None = accept any class.
    # Example: "person" to track only people.
    target_class: Optional[str] = None

    # Minimum score margin by which a new candidate must exceed the current
    # target before the selector switches.  Prevents target hopping.
    target_switch_margin: float = 0.20


@dataclass
class PIDConfig:
    """PID controller gains and output limits."""

    # Proportional gain.  Primary tuning knob.
    kp: float = 0.80

    # Integral gain.  Keep near 0 to avoid windup on a slow motor.
    ki: float = 0.00

    # Derivative gain.  Adds damping; increase if overshoot is persistent.
    kd: float = 0.15

    # Output clamp — maps directly to motor demand intensity.
    output_min: float = -1.0
    output_max: float =  1.0

    # Integral anti-windup clamp.
    integral_min: float = -0.5
    integral_max: float =  0.5


@dataclass
class MotorConfig:
    """Motor command rate and threshold settings."""

    # Fastest rate at which steps are commanded (seconds between steps).
    # 0.03 s ≈ 33 steps/sec at maximum PID demand.
    min_step_interval_sec: float = 0.03

    # Slowest rate (used at minimum PID demand above threshold).
    # 0.20 s = 5 steps/sec for weak corrections.
    max_step_interval_sec: float = 0.20

    # Minimum PID output magnitude to send any motor command at all.
    # Values below this produce no motion (extends the effective deadband
    # for weak corrections that aren't worth stepping for).
    min_command_threshold: float = 0.08
