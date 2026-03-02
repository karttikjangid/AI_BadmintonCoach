"""
KinematicsModule — Phase 3: Joint Angles + Angular Velocities

Computes 2D joint angles from smoothed keypoint coordinates using atan2.
Computes angular velocities as ω = Δθ / Δt.

Angles computed:
  - Shoulder elevation: upper arm angle relative to downward vertical
  - Elbow flexion: interior angle at elbow joint
  - Wrist proxy: forearm angle relative to horizontal

Input: smoothed pose dict from MotionAnalyzerProcessor._apply_smoothing().
Output: dict with angles (degrees) + velocities (degrees/second) + timestamp.

No classification. No FSM. No smoothing. Pure geometry + calculus.
"""

import logging
import math

logger = logging.getLogger(__name__)


class KinematicsModule:
    """
    Computes joint angles and angular velocities from 2D keypoints.

    Requires all 3 right-arm keypoints (shoulder, elbow, wrist)
    to produce output. Returns None if any are missing.
    """

    _REQUIRED_KEYPOINTS = ("right_shoulder", "right_elbow", "right_wrist")

    def __init__(self) -> None:
        # Previous frame state for velocity computation
        self._prev_angles: dict[str, float] | None = None
        self._prev_timestamp: float | None = None

    def compute(self, smoothed_pose: dict, timestamp: float) -> dict | None:
        """
        Compute angles and angular velocities from smoothed keypoints.

        Args:
            smoothed_pose: Dict with right_shoulder, right_elbow, right_wrist,
                each containing 'x' and 'y' float keys.
            timestamp: Per-frame timestamp (seconds, from time.perf_counter()).

        Returns:
            Dict with angles + velocities + timestamp, or None if
            insufficient keypoints.
        """
        if not all(name in smoothed_pose for name in self._REQUIRED_KEYPOINTS):
            return None

        shoulder = smoothed_pose["right_shoulder"]
        elbow = smoothed_pose["right_elbow"]
        wrist = smoothed_pose["right_wrist"]

        # --- Angles ---
        shoulder_angle = self._shoulder_elevation(shoulder, elbow)
        elbow_angle = self._elbow_flexion(shoulder, elbow, wrist)
        wrist_angle = self._wrist_proxy(elbow, wrist)

        angles = {
            "shoulder_angle": round(shoulder_angle, 1),
            "elbow_angle": round(elbow_angle, 1),
            "wrist_angle": round(wrist_angle, 1),
        }

        # --- Angular velocities ---
        velocities = self._compute_velocities(angles, timestamp)

        return {
            **angles,
            **velocities,
            "timestamp": timestamp,
        }

    # ------------------------------------------------------------------
    # Angle computations
    # ------------------------------------------------------------------

    @staticmethod
    def _shoulder_elevation(shoulder: dict, elbow: dict) -> float:
        """
        Angle of upper arm relative to downward vertical.

        0°   = arm hanging straight down
        90°  = arm horizontal
        180° = arm straight up

        In image coordinates Y increases downward, so the downward
        vertical is (0, +1). We measure the unsigned angle of the
        upper-arm vector (shoulder→elbow) from that reference.
        """
        dx = elbow["x"] - shoulder["x"]
        dy = elbow["y"] - shoulder["y"]
        # atan2(dx, dy) gives signed angle from the +Y (downward) axis
        return abs(math.degrees(math.atan2(dx, dy)))

    @staticmethod
    def _elbow_flexion(shoulder: dict, elbow: dict, wrist: dict) -> float:
        """
        Interior angle at the elbow joint.

        180° = fully extended arm
        90°  = right angle at elbow
        <90° = highly flexed

        Uses dot-product of (elbow→shoulder) and (elbow→wrist) vectors.
        """
        ux = shoulder["x"] - elbow["x"]
        uy = shoulder["y"] - elbow["y"]
        vx = wrist["x"] - elbow["x"]
        vy = wrist["y"] - elbow["y"]

        dot = ux * vx + uy * vy
        mag_u = math.sqrt(ux * ux + uy * uy)
        mag_v = math.sqrt(vx * vx + vy * vy)

        if mag_u < 1e-6 or mag_v < 1e-6:
            return 180.0  # Degenerate: points coincide

        cos_angle = max(-1.0, min(1.0, dot / (mag_u * mag_v)))
        return math.degrees(math.acos(cos_angle))

    @staticmethod
    def _wrist_proxy(elbow: dict, wrist: dict) -> float:
        """
        Angle of forearm (elbow→wrist) relative to the positive-X axis.

        0°    = forearm pointing right
        90°   = forearm pointing down (image Y-down)
        -90°  = forearm pointing up
        ±180° = forearm pointing left

        Range: (-180, 180].
        """
        dx = wrist["x"] - elbow["x"]
        dy = wrist["y"] - elbow["y"]
        return math.degrees(math.atan2(dy, dx))

    # ------------------------------------------------------------------
    # Angular velocity
    # ------------------------------------------------------------------

    @staticmethod
    def _angle_diff(a: float, b: float) -> float:
        """
        Shortest angular difference (a − b), handling ±180° wrapping.

        Result in range [-180, 180].  Used for wrist proxy which spans
        the full (-180, 180] range and can wrap.
        """
        d = a - b
        return (d + 180.0) % 360.0 - 180.0

    def _compute_velocities(
        self, angles: dict, timestamp: float
    ) -> dict[str, float]:
        """
        ω = Δθ / Δt for each angle.

        Returns dict with shoulder_velocity, elbow_velocity,
        wrist_velocity in degrees/second.
        """
        zero = {
            "shoulder_velocity": 0.0,
            "elbow_velocity": 0.0,
            "wrist_velocity": 0.0,
        }

        if self._prev_angles is None or self._prev_timestamp is None:
            # First frame — no velocity possible
            self._prev_angles = angles.copy()
            self._prev_timestamp = timestamp
            return zero

        dt = timestamp - self._prev_timestamp
        logger.debug("[DT] dt=%.4fs", dt)
        if dt <= 0.0:
            return zero

        # Shoulder [0, 180] and elbow [0, 180] don't wrap — simple diff
        # Wrist proxy (-180, 180] wraps — use angle_diff
        velocities = {
            "shoulder_velocity": round(
                (angles["shoulder_angle"] - self._prev_angles["shoulder_angle"])
                / dt,
                1,
            ),
            "elbow_velocity": round(
                (angles["elbow_angle"] - self._prev_angles["elbow_angle"]) / dt,
                1,
            ),
            "wrist_velocity": round(
                self._angle_diff(
                    angles["wrist_angle"], self._prev_angles["wrist_angle"]
                )
                / dt,
                1,
            ),
        }

        # Update state
        self._prev_angles = angles.copy()
        self._prev_timestamp = timestamp

        return velocities

    def reset(self) -> None:
        """Clear velocity state. Call when tracking is lost."""
        self._prev_angles = None
        self._prev_timestamp = None
