"""
Kalman filter for target position smoothing and prediction.

State model: constant-velocity 2D
  x  = [cx, cy, vx, vy]^T
  cx, cy — target centre in image coordinates (pixels)
  vx, vy — target centre velocity (pixels / second)

Why a Kalman filter here rather than inside ByteTrack:
  The IOU tracker maintains track identity but does not predict position.
  This filter sits one level higher — it smooths the SELECTED target's
  centre to prevent jittery PID input caused by:
    - Detector frame-to-frame bbox wobble
    - Occasional missed detection frames
    - Bbox size fluctuations changing the perceived centre

  It is applied only to the single selected target, not every track.

Prediction during target loss:
  When no measurement is available (target momentarily missing), predict()
  is called without update().  The filter covariance grows, softening the
  smoothed position estimate.  After target_lost_timeout the tracking
  controller stops and resets.
"""

from __future__ import annotations

import numpy as np
import logging

logger = logging.getLogger(__name__)

# Process noise — how much we trust the constant-velocity model.
# Higher Q → filter adapts faster but is noisier.
_Q_SCALE = 50.0     # pixels²/s² — tunable

# Measurement noise — how much we trust the detector bbox centre.
# Higher R → smoother but more lag.
_R_SCALE = 20.0     # pixels²  — tunable

# Initial velocity estimate uncertainty (pixels/s)
_INIT_VEL_STD = 100.0


class TargetKalmanFilter:
    """
    Constant-velocity Kalman filter for a 2D target centre.

    Usage pattern per frame:
        filter.predict(dt)           # advance state by dt seconds
        filter.update((cx, cy))      # if a measurement is available
        x, y = filter.position       # read filtered position
    """

    def __init__(self) -> None:
        self._initialised = False
        self._x  = np.zeros((4, 1), dtype=np.float64)   # state [cx,cy,vx,vy]
        self._P  = np.eye(4, dtype=np.float64)           # covariance

        # Measurement matrix: extract [cx, cy] from state
        self._H  = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0]], dtype=np.float64)

        # Measurement noise covariance
        self._R  = np.eye(2, dtype=np.float64) * _R_SCALE

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Fully reset the filter (call on target loss / new target selection)."""
        self._initialised = False
        self._x.fill(0.0)
        self._P = np.eye(4, dtype=np.float64)

    def predict(self, dt: float) -> None:
        """
        Advance the state estimate by dt seconds.

        Safe to call when the filter is uninitialised (no-op).
        dt is clamped to [1e-4, 1.0] to avoid numerical issues.
        """
        if not self._initialised:
            return

        dt = float(np.clip(dt, 1e-4, 1.0))

        # State transition matrix: x' = F x
        F = np.array([[1, 0, dt, 0],
                      [0, 1, 0, dt],
                      [0, 0, 1,  0],
                      [0, 0, 0,  1]], dtype=np.float64)

        # Process noise covariance
        # Discrete white-noise acceleration model (simplified)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        Q = np.array([
            [dt4 / 4, 0,       dt3 / 2, 0      ],
            [0,       dt4 / 4, 0,       dt3 / 2],
            [dt3 / 2, 0,       dt2,     0      ],
            [0,       dt3 / 2, 0,       dt2    ],
        ], dtype=np.float64) * _Q_SCALE

        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q

    def update(self, measurement: tuple[float, float]) -> None:
        """
        Correct the state with a new position measurement.

        If the filter is uninitialised this call seeds the state directly
        from the measurement (velocity starts at zero).
        """
        z = np.array([[measurement[0]], [measurement[1]]], dtype=np.float64)

        if not self._initialised:
            # Initialise state from first measurement
            self._x = np.array([
                [measurement[0]],
                [measurement[1]],
                [0.0],
                [0.0],
            ], dtype=np.float64)
            # Wide covariance on velocity since we don't know it yet
            self._P = np.diag([
                _R_SCALE, _R_SCALE,
                _INIT_VEL_STD ** 2, _INIT_VEL_STD ** 2,
            ]).astype(np.float64)
            self._initialised = True
            return

        # Innovation
        y = z - self._H @ self._x

        # Innovation covariance
        S = self._H @ self._P @ self._H.T + self._R

        # Kalman gain
        K = self._P @ self._H.T @ np.linalg.inv(S)

        # State update
        self._x = self._x + K @ y

        # Covariance update (Joseph form for numerical stability)
        I_KH = np.eye(4, dtype=np.float64) - K @ self._H
        self._P = I_KH @ self._P @ I_KH.T + K @ self._R @ K.T

    # ------------------------------------------------------------------
    # Read-only properties
    # ------------------------------------------------------------------

    @property
    def position(self) -> tuple[float, float]:
        """Filtered centre (cx, cy) in pixels."""
        return float(self._x[0, 0]), float(self._x[1, 0])

    @property
    def velocity(self) -> tuple[float, float]:
        """Estimated velocity (vx, vy) in pixels/second."""
        return float(self._x[2, 0]), float(self._x[3, 0])

    @property
    def is_initialised(self) -> bool:
        return self._initialised
