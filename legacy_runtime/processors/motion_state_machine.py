"""MotionStateMachine — Phase 4: Stroke Phase Detection

Deterministic FSM that tracks the progression of an overhead badminton stroke.
All decisions are O(1) threshold comparisons. No ML, no async, no I/O.

States (in stroke order):
    IDLE          → No arm activity above preparation threshold.
    PREPARATION   → Shoulder elevated; arm being raised.
    BACKSWING     → Elbow loading (negative elbow velocity = flexing).
    STRIKE        → Wrist snap detected; peak metrics accumulation window.
    FOLLOW_THROUGH → Post-peak deceleration; stroke completion captured.

The FSM feeds exactly one completed stroke's peak_metrics to the
RuleEngine per stroke cycle. Double-triggering is prevented by an
explicit `_strike_fired` guard that only clears on re-entry to IDLE.

Units: ALL angles in degrees, ALL velocities in degrees/second.
This must match the output of KinematicsModule exactly.
"""

from __future__ import annotations

import logging
from enum import Enum, auto

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Thresholds — tune here, never inside logic methods
# ---------------------------------------------------------------------------

# IDLE → PREPARATION: shoulder elevation must exceed this (deg).
# Live test shows resting arm ≈ 30–50°; raising arm to badminton prep ≈ 70°+.
SHOULDER_PREP_THRESHOLD_DEG: float = 70.0

# PREPARATION → BACKSWING: elbow must be flexing (loading) at this rate (deg/s).
# Negative because KinematicsModule elbow flexion decreases as elbow bends inward.
ELBOW_LOADING_VELOCITY_DEG_S: float = -30.0

# BACKSWING → STRIKE: abs(wrist angular velocity) must exceed this (deg/s).
# Live idle = ±60 deg/s; smash wrist snap ≈ 300–800 deg/s.
# 250 deg/s sits above noise (100 deg/s) but below smash threshold (400 deg/s),
# giving a reliable trigger window without false positives on controlled shots.
WRIST_STRIKE_VELOCITY_DEG_S: float = 80.0  # TEMP calibration for low-FPS Stream mode (~14 FPS)

# STRIKE → FOLLOW_THROUGH: wrist velocity drops below this after peak (deg/s).
# Prevents premature exit if velocity oscillates briefly around peak.
WRIST_DECELERATION_THRESHOLD_DEG_S: float = 80.0

# FOLLOW_THROUGH → IDLE: shoulder drops below this angle (deg).
# Player relaxes arm after stroke; shoulder falls back toward resting position.
FOLLOW_THROUGH_EXIT_SHOULDER_DEG: float = 45.0

# Universal timeout: if any non-IDLE state is held > this many seconds
# without completing its expected transition, force reset to IDLE.
FSM_STATE_TIMEOUT_S: float = 2.0


# ---------------------------------------------------------------------------
# State enumeration
# ---------------------------------------------------------------------------

class StrokePhase(Enum):
    IDLE = auto()
    PREPARATION = auto()
    BACKSWING = auto()
    STRIKE = auto()
    FOLLOW_THROUGH = auto()


# ---------------------------------------------------------------------------
# FSM
# ---------------------------------------------------------------------------

class MotionStateMachine:
    """
    Lightweight deterministic stroke-phase FSM.

    Call `update(kinematics, timestamp)` once per frame.
    Returned dict always has keys: state, strike_completed, peak_metrics.
    peak_metrics is only non-None in the single frame where strike_completed=True.

    Thread-safety: single-threaded frame loop only (matches existing architecture).
    """

    def __init__(self) -> None:
        self._phase: StrokePhase = StrokePhase.IDLE
        self._state_entry_time: float = 0.0
        self._strike_fired: bool = False         # double-trigger guard

        # Peak accumulators (live during STRIKE window)
        self._peak_wrist_velocity: float = 0.0

        # Maximum elbow joint ANGLE seen across the full STRIKE window (deg).
        # Used by RuleEngine to check near-full extension (>160°).
        self._peak_elbow_extension: float = 0.0

        # Elbow joint ANGLE at the exact moment STRIKE is entered (snapshot, deg).
        # Distinct from peak_elbow_extension — this captures the instantaneous
        # elbow geometry when the wrist snap is first detected.
        self._elbow_angle_at_strike: float = 0.0

        # Shoulder angle recorded when STRIKE begins — used to compute
        # follow-through displacement (shoulder delta from STRIKE → FOLLOW_THROUGH)
        self._shoulder_angle_at_strike: float = 0.0
        self._shoulder_angle_at_follow: float = 0.0

        # Per-stroke velocity hierarchy accumulators (max abs seen during STRIKE)
        self._peak_elbow_velocity: float = 0.0
        self._peak_shoulder_velocity: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def current_phase(self) -> StrokePhase:
        return self._phase

    def update(self, kinematics: dict, timestamp: float) -> dict:
        """
        Advance the FSM by one frame.

        Args:
            kinematics: Dict produced by KinematicsModule.compute() — must have
                        the 7 standard keys (angles + velocities + timestamp).
            timestamp:  Current frame timestamp (seconds, time.perf_counter()).

        Returns:
            {
                "state": str,               # Name of current StrokePhase
                "strike_completed": bool,   # True exactly once per stroke
                "peak_metrics": dict | None # Only when strike_completed is True
            }
        """
        shoulder_angle = kinematics["shoulder_angle"]
        elbow_angle    = kinematics["elbow_angle"]
        wrist_vel      = kinematics["wrist_velocity"]
        elbow_vel      = kinematics["elbow_velocity"]
        shoulder_vel   = kinematics["shoulder_velocity"]

        self._max_observed_wrist_velocity = max(
            getattr(self, "_max_observed_wrist_velocity", 0.0), abs(wrist_vel)
        )
        logger.debug(
            "[CALIBRATION] Wrist vel=%.1f deg/s | Max seen=%.1f",
            wrist_vel,
            self._max_observed_wrist_velocity,
        )

        strike_completed = False
        peak_metrics: dict | None = None

        # ------------------------------------------------------------------
        # IDLE
        # ------------------------------------------------------------------
        if self._phase is StrokePhase.IDLE:
            if shoulder_angle > SHOULDER_PREP_THRESHOLD_DEG:
                self._transition(StrokePhase.PREPARATION, timestamp)

        # ------------------------------------------------------------------
        # PREPARATION
        # ------------------------------------------------------------------
        elif self._phase is StrokePhase.PREPARATION:
            if self._check_timeout(timestamp):
                self._hard_reset(timestamp)
            elif elbow_vel < ELBOW_LOADING_VELOCITY_DEG_S:
                self._transition(StrokePhase.BACKSWING, timestamp)
            elif shoulder_angle <= FOLLOW_THROUGH_EXIT_SHOULDER_DEG:
                # Arm dropped before loading — abort
                self._hard_reset(timestamp)

        # ------------------------------------------------------------------
        # BACKSWING
        # ------------------------------------------------------------------
        elif self._phase is StrokePhase.BACKSWING:
            if self._check_timeout(timestamp):
                self._hard_reset(timestamp)
            elif abs(wrist_vel) > WRIST_STRIKE_VELOCITY_DEG_S and not self._strike_fired:
                # Snapshot: captured once at the exact frame of wrist-snap detection.
                # abs() ensures trigger fires regardless of wrist-rotation direction.
                self._shoulder_angle_at_strike = shoulder_angle
                self._elbow_angle_at_strike    = elbow_angle   # snapshot — does NOT change
                self._peak_wrist_velocity      = abs(wrist_vel)
                self._peak_elbow_extension     = elbow_angle   # running max, starts here
                self._peak_elbow_velocity      = abs(elbow_vel)
                self._peak_shoulder_velocity   = abs(shoulder_vel)
                logger.info(
                    "[STRIKE FIRED] wrist_vel=%.1f threshold=%.1f",
                    wrist_vel,
                    WRIST_STRIKE_VELOCITY_DEG_S,
                )
                self._transition(StrokePhase.STRIKE, timestamp)

        # ------------------------------------------------------------------
        # STRIKE — accumulate peak metrics every frame
        # ------------------------------------------------------------------
        elif self._phase is StrokePhase.STRIKE:
            if self._check_timeout(timestamp):
                # Timed out without deceleration — still report what we have
                strike_completed, peak_metrics = self._finalize_strike(shoulder_angle, timestamp)
            else:
                # Update peaks
                if abs(wrist_vel) > self._peak_wrist_velocity:
                    self._peak_wrist_velocity = abs(wrist_vel)
                if elbow_angle > self._peak_elbow_extension:
                    self._peak_elbow_extension = elbow_angle
                if abs(elbow_vel) > self._peak_elbow_velocity:
                    self._peak_elbow_velocity = abs(elbow_vel)
                if abs(shoulder_vel) > self._peak_shoulder_velocity:
                    self._peak_shoulder_velocity = abs(shoulder_vel)

                # Wrist has decelerated past threshold → stroke apex passed
                if abs(wrist_vel) < WRIST_DECELERATION_THRESHOLD_DEG_S:
                    strike_completed, peak_metrics = self._finalize_strike(shoulder_angle, timestamp)

        # ------------------------------------------------------------------
        # FOLLOW_THROUGH
        # ------------------------------------------------------------------
        elif self._phase is StrokePhase.FOLLOW_THROUGH:
            if self._check_timeout(timestamp):
                self._hard_reset(timestamp)
            elif shoulder_angle < FOLLOW_THROUGH_EXIT_SHOULDER_DEG:
                # Stroke fully complete — back to IDLE, clear strike guard
                self._strike_fired = False
                self._transition(StrokePhase.IDLE, timestamp)

        return {
            "state": self._phase.name,
            "strike_completed": strike_completed,
            "peak_metrics": peak_metrics,
        }

    def reset(self) -> None:
        """
        Full external reset — called by MotionAnalyzerProcessor._reset_temporal_state()
        when tracking is lost or camera restarts.
        """
        self._hard_reset(0.0)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _transition(self, new_phase: StrokePhase, timestamp: float) -> None:
        self._phase = new_phase
        self._state_entry_time = timestamp

    def _check_timeout(self, timestamp: float) -> bool:
        return (timestamp - self._state_entry_time) > FSM_STATE_TIMEOUT_S

    def _finalize_strike(
        self, current_shoulder_angle: float, timestamp: float
    ) -> tuple[bool, dict]:
        """
        Package peak metrics, transition to FOLLOW_THROUGH, arm the guard.
        Returns (True, peak_metrics_dict).
        """
        follow_through_displacement = abs(
            current_shoulder_angle - self._shoulder_angle_at_strike
        )
        peak_metrics = {
            # Velocity peaks (abs deg/s) — all are max seen across STRIKE window
            "peak_wrist_velocity":        round(self._peak_wrist_velocity, 1),
            "peak_elbow_velocity":        round(self._peak_elbow_velocity, 1),
            "peak_shoulder_velocity":     round(self._peak_shoulder_velocity, 1),
            # Elbow angle: max seen across STRIKE window (for extension check)
            "peak_elbow_extension":       round(self._peak_elbow_extension, 1),
            # Elbow angle: snapshot at the exact frame wrist snap was detected
            "elbow_angle_at_strike":      round(self._elbow_angle_at_strike, 1),
            # Shoulder geometry
            "shoulder_angle_at_strike":   round(self._shoulder_angle_at_strike, 1),
            "follow_through_displacement": round(follow_through_displacement, 1),
        }
        self._strike_fired = True
        self._shoulder_angle_at_follow = current_shoulder_angle
        self._transition(StrokePhase.FOLLOW_THROUGH, timestamp)
        logger.info(
            "[STROKE COMPLETE] peak_wrist=%.1f, peak_elbow_ext=%.1f, follow_through=%.1f",
            self._peak_wrist_velocity,
            self._peak_elbow_extension,
            follow_through_displacement,
        )
        return True, peak_metrics

    def _hard_reset(self, timestamp: float) -> None:
        """Unconditional IDLE reset, clearing all accumulators."""
        self._phase = StrokePhase.IDLE
        self._state_entry_time = timestamp
        self._strike_fired = False
        self._peak_wrist_velocity = 0.0
        self._peak_elbow_extension = 0.0
        self._elbow_angle_at_strike = 0.0
        self._peak_elbow_velocity = 0.0
        self._peak_shoulder_velocity = 0.0
        self._shoulder_angle_at_strike = 0.0
        self._shoulder_angle_at_follow = 0.0
