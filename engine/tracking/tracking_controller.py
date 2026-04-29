"""
TrackingController — main orchestrator for the visual tracking pipeline.

Data flow per frame:
  tracks (from IOUTracker)
      ↓
  TargetSelector.update()        — pick one target to follow
      ↓
  TargetKalmanFilter.predict()   — advance state estimate by dt
  TargetKalmanFilter.update()    — correct with fresh measurement
      ↓
  Error calculation              — filtered_x/y - frame centre, normalised
      ↓
  Deadband gate                  — skip if |error_norm| < deadband
      ↓
  PIDController.update()         — compute pan/tilt demand
      ↓
  MotorScheduler.apply()         — rate-limited step decision
      ↓
  TrackingTelemetry              — broadcast to BPCameraApp via WebSocket

Integration point:
  process_frame() in main.py calls tracking_controller.update() after
  the tracker update.  The returned TrackingTelemetry dict is broadcast
  as a "tracking_update" WebSocket message.

  The C++ BPCameraApp receives "tracking_update" and executes
  motor_direction + tilt_direction via SerialPanController wrappers.

Enable / disable:
  Tracking is disabled by default.  Enable via POST /tracking/enable.
  The controller resets all internal state on enable and on camera switch.

Lost target behaviour:
  1. TargetSelector returns None immediately when lost_frames exceeds threshold.
  2. If the track is still in LOST state (tracker still tracking), the selector
     returns it briefly so the Kalman filter can coast via prediction.
  3. After target_lost_timeout_sec the controller stops sending motor commands
     and resets PID to prevent integral windup.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from ..core.types import Track
from .config import TrackingConfig, PIDConfig, MotorConfig
from .kalman import TargetKalmanFilter
from .pid import PIDController
from .target_selector import TargetSelector
from .motor_adapter import MotorScheduler
from .models import TrackingTelemetry

logger = logging.getLogger(__name__)

# FPS estimator window (frames)
_FPS_WINDOW = 20


class _FpsEstimator:
    """Lightweight rolling-average FPS estimator."""

    def __init__(self, window: int = _FPS_WINDOW) -> None:
        self._times: list[float] = []
        self._window = window

    def tick(self, now: float) -> float:
        self._times.append(now)
        if len(self._times) > self._window:
            self._times.pop(0)
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    def reset(self) -> None:
        self._times.clear()


class TrackingController:
    """
    Orchestrates the full pan/tilt tracking pipeline.

    One instance shared across all cameras; only the configured camera_id
    is tracked at any time (single-camera tracking).

    Thread safety: not thread-safe; async event loop only.
    """

    def __init__(
        self,
        tracking_cfg: TrackingConfig,
        pid_cfg:      PIDConfig,
        motor_cfg:    MotorConfig,
    ) -> None:
        self._tracking_cfg = tracking_cfg
        self._pid_cfg      = pid_cfg
        self._motor_cfg    = motor_cfg

        self._selector  = TargetSelector(tracking_cfg)
        self._kalman    = TargetKalmanFilter()
        self._pid       = PIDController(
            kp              = pid_cfg.kp,
            ki              = pid_cfg.ki,
            kd              = pid_cfg.kd,
            output_limits   = (pid_cfg.output_min, pid_cfg.output_max),
            integral_limits = (pid_cfg.integral_min, pid_cfg.integral_max),
        )
        self._pid_y     = PIDController(
            kp              = pid_cfg.kp,
            ki              = pid_cfg.ki,
            kd              = pid_cfg.kd,
            output_limits   = (pid_cfg.output_min, pid_cfg.output_max),
            integral_limits = (pid_cfg.integral_min, pid_cfg.integral_max),
        )
        self._scheduler = MotorScheduler(motor_cfg)
        self._scheduler_y = MotorScheduler(motor_cfg)

        self._enabled:          bool  = tracking_cfg.enabled
        self._camera_id:        str   = tracking_cfg.camera_id
        self._last_time:        float = 0.0
        self._target_lost_t:    float = 0.0   # wall time when target was lost
        self._fps_estimator     = _FpsEstimator()

        # Telemetry for observability / debugging
        self._last_error_norm:  float = 0.0
        self._last_pid:         float = 0.0
        self._last_direction:   str   = "none"

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def enable(self, camera_id: str, target_class: Optional[str] = None) -> None:
        """
        Enable tracking on the specified camera.

        Resets all internal state.  Safe to call if already enabled
        (acts as a reconfigure).
        """
        self._tracking_cfg.camera_id   = camera_id
        self._tracking_cfg.enabled     = True
        if target_class is not None:
            self._tracking_cfg.target_class = target_class

        self._camera_id = camera_id
        self._enabled   = True
        self._reset_state()
        logger.info(
            "[TrackingController] Enabled on camera=%s  class=%s",
            camera_id, target_class or "any",
        )

    def disable(self) -> None:
        """Disable tracking and idle the motor."""
        self._enabled = False
        self._reset_state()
        logger.info("[TrackingController] Disabled")

    @property
    def is_enabled(self) -> bool:
        return self._enabled

    @property
    def config(self) -> TrackingConfig:
        return self._tracking_cfg

    # ------------------------------------------------------------------
    # Per-frame update (called from process_frame in main.py)
    # ------------------------------------------------------------------

    def update(
        self,
        camera_id:    str,
        tracks:       list[Track],
        frame_width:  int,
        frame_height: int,
        now:          float,
    ) -> TrackingTelemetry:
        """
        Run one tracking cycle and return telemetry for WebSocket broadcast.

        Args:
            camera_id:    Camera that produced this frame.
            tracks:       All non-DEAD tracks from the tracker.
            frame_width:  Frame pixel width.
            frame_height: Frame pixel height.
            now:          Current monotonic timestamp (time.monotonic()).

        Returns:
            TrackingTelemetry to be broadcast as "tracking_update".
        """
        # Update FPS estimate regardless of tracking state
        tracking_fps = self._fps_estimator.tick(now)

        # --- Not enabled or wrong camera ---
        if not self._enabled or camera_id != self._camera_id:
            return self._make_telemetry(
                camera_id=camera_id,
                track=None,
                error_x=0.0, error_norm=0.0, pid_output=0.0,
                direction="none", tilt_direction="none", target_lost=True,
                tracking_fps=tracking_fps,
            )

        # --- dt calculation -------------------------------------------------
        dt = now - self._last_time if self._last_time > 0 else (1.0 / 30.0)
        dt = min(max(dt, 1e-4), 0.5)   # clamp to [0.1 ms, 500 ms]
        self._last_time = now

        frame_cx = frame_width / 2.0
        frame_cy = frame_height / 2.0

        # --- Target selection -----------------------------------------------
        target = self._selector.update(tracks, frame_width, frame_height)

        if target is None:
            # Track the lost duration to reset after timeout
            if self._target_lost_t == 0.0:
                self._target_lost_t = now

            lost_duration = now - self._target_lost_t
            if lost_duration > self._tracking_cfg.target_lost_timeout_sec:
                # Target has been gone long enough — reset PID and motor
                self._pid.reset()
                self._pid_y.reset()
                self._scheduler.reset()
                self._scheduler_y.reset()
                self._target_lost_t = 0.0
                logger.debug("[TrackingController] Target lost timeout — PID reset")

            return self._make_telemetry(
                camera_id=camera_id,
                track=None,
                error_x=0.0, error_norm=0.0, pid_output=0.0,
                direction="none", tilt_direction="none", target_lost=True,
                tracking_fps=tracking_fps,
            )

        # Target is present — clear lost timer
        self._target_lost_t = 0.0

        # --- Kalman predict + update ----------------------------------------
        x1, y1, x2, y2 = target.bbox_xyxy
        raw_cx = (x1 + x2) / 2.0
        raw_cy = (y1 + y2) / 2.0

        self._kalman.predict(dt)
        self._kalman.update((raw_cx, raw_cy))
        filtered_x, filtered_y = self._kalman.position

        # --- Error calculation ----------------------------------------------
        error_x    = filtered_x - frame_cx
        error_norm = error_x / max(1.0, frame_width / 2.0)
        error_norm = max(-1.0, min(1.0, error_norm))
        error_y       = filtered_y - frame_cy
        error_norm_y  = error_y / max(1.0, frame_height / 2.0)
        error_norm_y  = max(-1.0, min(1.0, error_norm_y))

        # --- Deadband gate --------------------------------------------------
        in_x_deadband = abs(error_norm) < self._tracking_cfg.target_deadband_norm
        in_y_deadband = abs(error_norm_y) < self._tracking_cfg.target_deadband_norm
        if in_x_deadband and in_y_deadband:
            self._scheduler.idle()
            self._scheduler_y.idle()
            return self._make_telemetry(
                camera_id=camera_id,
                track=target,
                error_x=error_x, error_norm=error_norm, pid_output=0.0,
                direction="none", tilt_direction="none", target_lost=False,
                tracking_fps=tracking_fps,
            )

        # --- PID controller -------------------------------------------------
        pid_output = 0.0 if in_x_deadband else self._pid.update(error_norm, dt)
        pid_output_y = 0.0 if in_y_deadband else self._pid_y.update(error_norm_y, dt)

        # --- Motor step scheduling ------------------------------------------
        direction = self._scheduler.apply(pid_output, now)
        tilt_raw_direction = self._scheduler_y.apply(pid_output_y, now)
        if tilt_raw_direction == "right":
            tilt_direction = "down"
        elif tilt_raw_direction == "left":
            tilt_direction = "up"
        else:
            tilt_direction = "none"

        self._last_error_norm = error_norm
        self._last_pid        = pid_output
        self._last_direction  = direction

        return self._make_telemetry(
            camera_id=camera_id,
            track=target,
            error_x=error_x, error_norm=error_norm, pid_output=pid_output,
            direction=direction, tilt_direction=tilt_direction, target_lost=False,
            tracking_fps=tracking_fps,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _reset_state(self) -> None:
        self._selector.reset()
        self._kalman.reset()
        self._pid.reset()
        self._pid_y.reset()
        self._scheduler.reset()
        self._scheduler_y.reset()
        self._fps_estimator.reset()
        self._last_time      = 0.0
        self._target_lost_t  = 0.0

    def _make_telemetry(
        self,
        camera_id:    str,
        track:        Optional[Track],
        error_x:      float,
        error_norm:   float,
        pid_output:   float,
        direction:    str,
        tilt_direction: str,
        target_lost:  bool,
        tracking_fps: float,
    ) -> TrackingTelemetry:
        return TrackingTelemetry(
            camera_id         = camera_id,
            tracking_enabled  = self._enabled,
            selected_track_id = track.track_id if track else None,
            selected_label    = track.class_name if track else None,
            error_x           = round(error_x,    2),
            error_norm        = round(error_norm,  4),
            pid_output        = round(pid_output,  4),
            motor_direction   = direction,
            tilt_direction    = tilt_direction,
            target_lost       = target_lost,
            detector_fps      = round(self._tracking_cfg.detector_fps, 1),
            tracking_fps      = round(tracking_fps, 1),
        )
