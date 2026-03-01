"""test_fsm.py — Unit tests for MotionStateMachine (Phase 4)

All kinematic sequences are synthetic — no YOLO, no camera, no SDK.
Timestamps are injected manually (monotonic floats in seconds).

Covers:
    - Full stroke sequence triggers STRIKE exactly once
    - Double-trigger prevention
    - Timeout reset from PREPARATION, BACKSWING, STRIKE, FOLLOW_THROUGH
    - No motion stays IDLE
    - Noisy wrist below threshold never enters STRIKE
    - Partial stroke timeout from BACKSWING
    - Peak metrics populated correctly
    - FSM reset() clears all accumulators
    - PREPARATION aborts if arm drops before loading
"""

import unittest
import sys
import os

# Allow import from backend/processors directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from processors.motion_state_machine import (
    MotionStateMachine,
    StrokePhase,
    SHOULDER_PREP_THRESHOLD_DEG,
    ELBOW_LOADING_VELOCITY_DEG_S,
    WRIST_STRIKE_VELOCITY_DEG_S,
    WRIST_DECELERATION_THRESHOLD_DEG_S,
    FOLLOW_THROUGH_EXIT_SHOULDER_DEG,
    FSM_STATE_TIMEOUT_S,
)


# ---------------------------------------------------------------------------
# Helper: build a kinematic dict matching KinematicsModule.compute() output
# ---------------------------------------------------------------------------

def _kin(
    shoulder: float = 50.0,
    elbow: float = 120.0,
    wrist: float = 0.0,
    s_vel: float = 0.0,
    e_vel: float = 0.0,
    w_vel: float = 0.0,
    ts: float = 0.0,
) -> dict:
    """Build a minimal kinematics dict for FSM input."""
    return {
        "shoulder_angle":    shoulder,
        "elbow_angle":       elbow,
        "wrist_angle":       wrist,
        "shoulder_velocity": s_vel,
        "elbow_velocity":    e_vel,
        "wrist_velocity":    w_vel,
        "timestamp":         ts,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestFSMFullStroke(unittest.TestCase):
    """A textbook overhead smash sequence from IDLE to FOLLOW_THROUGH."""

    def setUp(self) -> None:
        self.fsm = MotionStateMachine()

    def _drive_full_stroke(self):
        """
        Push the FSM through a complete overhead stroke sequence.

        Returns a list of all result dicts produced, in order.
        """
        frames = []
        t = 0.0

        # --- IDLE frames (shoulder low) ---
        for _ in range(3):
            frames.append(self.fsm.update(_kin(shoulder=40.0, ts=t), t)); t += 0.033

        # --- PREPARATION entry: raise shoulder above threshold ---
        frames.append(self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t)); t += 0.033

        # --- BACKSWING entry: elbow flexing (loading) ---
        frames.append(self.fsm.update(_kin(
            shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5,
            e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10,  # more negative than threshold
            ts=t,
        ), t)); t += 0.033

        # --- STRIKE entry: wrist snap ---
        frames.append(self.fsm.update(_kin(
            shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5,
            elbow=165.0,
            w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 100,
            e_vel=80.0,
            s_vel=50.0,
            ts=t,
        ), t)); t += 0.033

        # --- More STRIKE frames (wrist still high) ---
        for _ in range(2):
            frames.append(self.fsm.update(_kin(
                shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5,
                elbow=168.0,
                w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 150,
                e_vel=90.0,
                s_vel=55.0,
                ts=t,
            ), t)); t += 0.033

        # --- FOLLOW_THROUGH entry: wrist decelerates ---
        frames.append(self.fsm.update(_kin(
            shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5,
            w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 10,
            ts=t,
        ), t)); t += 0.033

        # --- IDLE exit: shoulder drops ---
        frames.append(self.fsm.update(_kin(
            shoulder=FOLLOW_THROUGH_EXIT_SHOULDER_DEG - 5,
            ts=t,
        ), t)); t += 0.033

        return frames

    def test_strike_completed_fires_exactly_once(self):
        frames = self._drive_full_stroke()
        completed_count = sum(1 for f in frames if f["strike_completed"])
        self.assertEqual(completed_count, 1, f"Expected 1 strike_completed, got {completed_count}")

    def test_strike_completed_frame_has_peak_metrics(self):
        frames = self._drive_full_stroke()
        completed_frames = [f for f in frames if f["strike_completed"]]
        self.assertEqual(len(completed_frames), 1)
        metrics = completed_frames[0]["peak_metrics"]
        self.assertIsNotNone(metrics)
        for key in ("peak_wrist_velocity", "peak_elbow_extension",
                    "peak_elbow_velocity", "peak_shoulder_velocity",
                    "elbow_angle_at_strike",
                    "follow_through_displacement", "shoulder_angle_at_strike"):
            self.assertIn(key, metrics, f"Missing key: {key}")

    def test_final_state_is_idle(self):
        self._drive_full_stroke()
        self.assertEqual(self.fsm.current_phase, StrokePhase.IDLE)

    def test_peak_wrist_velocity_is_max_seen(self):
        """Peak wrist vel should be the maximum across all STRIKE-window frames."""
        frames = self._drive_full_stroke()
        completed_frames = [f for f in frames if f["strike_completed"]]
        self.assertEqual(len(completed_frames), 1)
        # We injected 250 then 300 then 300 (WRIST_STRIKE_VELOCITY + 100 / +150)
        peak = completed_frames[0]["peak_metrics"]["peak_wrist_velocity"]
        self.assertGreaterEqual(peak, WRIST_STRIKE_VELOCITY_DEG_S + 100)


class TestFSMDoubleStrikePrevention(unittest.TestCase):
    def setUp(self) -> None:
        self.fsm = MotionStateMachine()

    def test_second_wrist_spike_during_follow_through_is_ignored(self):
        t = 0.0

        # Drive to FOLLOW_THROUGH
        self.fsm.update(_kin(shoulder=40.0, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 100, e_vel=80, s_vel=50, ts=t), t); t += 0.033
        r = self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 5, ts=t), t); t += 0.033
        # Should now be in FOLLOW_THROUGH with strike_completed=True
        self.assertTrue(r["strike_completed"])
        self.assertEqual(self.fsm.current_phase, StrokePhase.FOLLOW_THROUGH)

        # Second wrist spike while still in FOLLOW_THROUGH
        r2 = self.fsm.update(_kin(
            shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5,
            w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 200,
            ts=t,
        ), t)
        self.assertFalse(r2["strike_completed"])


class TestFSMTimeouts(unittest.TestCase):
    def setUp(self) -> None:
        self.fsm = MotionStateMachine()

    def test_timeout_from_preparation_resets_to_idle(self):
        t = 0.0
        # Enter PREPARATION
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        self.assertEqual(self.fsm.current_phase, StrokePhase.PREPARATION)
        # Jump time past timeout
        t += FSM_STATE_TIMEOUT_S + 0.1
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t)
        self.assertEqual(self.fsm.current_phase, StrokePhase.IDLE)

    def test_timeout_from_backswing_resets_to_idle(self):
        t = 0.0
        # IDLE → PREPARATION → BACKSWING
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t)
        self.assertEqual(self.fsm.current_phase, StrokePhase.BACKSWING)
        t += FSM_STATE_TIMEOUT_S + 0.1
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t)
        self.assertEqual(self.fsm.current_phase, StrokePhase.IDLE)

    def test_timeout_from_follow_through_resets_to_idle(self):
        t = 0.0
        # Drive to FOLLOW_THROUGH
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 100, e_vel=80, s_vel=50, ts=t), t); t += 0.033
        r = self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 5, ts=t), t)
        self.assertTrue(r["strike_completed"])
        self.assertEqual(self.fsm.current_phase, StrokePhase.FOLLOW_THROUGH)
        t += FSM_STATE_TIMEOUT_S + 0.1
        self.fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t)
        self.assertEqual(self.fsm.current_phase, StrokePhase.IDLE)


class TestFSMNoMotion(unittest.TestCase):
    def test_no_motion_stays_idle(self):
        fsm = MotionStateMachine()
        t = 0.0
        for _ in range(30):
            result = fsm.update(_kin(shoulder=30.0, ts=t), t)
            self.assertEqual(result["state"], "IDLE")
            self.assertFalse(result["strike_completed"])
            t += 0.033


class TestFSMNoisyWrist(unittest.TestCase):
    def test_noisy_wrist_below_threshold_never_strikes(self):
        """Wrist fluctuating below threshold doesn't trigger STRIKE."""
        fsm = MotionStateMachine()
        t = 0.0

        # PREPARATION
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        # BACKSWING
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033

        # Noisy wrist (well below threshold)
        noisy_vels = [60.0, -40.0, 80.0, 50.0, -30.0, 100.0, 30.0]
        for wv in noisy_vels:
            r = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=wv, ts=t), t)
            self.assertNotEqual(r["state"], "STRIKE", f"Unexpected STRIKE at wrist_vel={wv}")
            t += 0.033


class TestFSMPartialStroke(unittest.TestCase):
    def test_partial_stroke_backswing_timeout_resets(self):
        fsm = MotionStateMachine()
        t = 0.0

        # IDLE → PREPARATION → BACKSWING
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t)
        self.assertEqual(fsm.current_phase, StrokePhase.BACKSWING)

        # No wrist snap ever — let timeout expire
        t += FSM_STATE_TIMEOUT_S + 0.1
        r = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t)

        self.assertEqual(r["state"], "IDLE")
        self.assertFalse(r["strike_completed"])


class TestFSMPeakMetrics(unittest.TestCase):
    def test_peak_elbow_extension_is_max_seen_during_strike(self):
        """
        peak_elbow_extension = max elbow ANGLE across STRIKE window.
        elbow_angle_at_strike = snapshot of elbow ANGLE at wrist-snap entry.
        They must be distinct values.
        """
        fsm = MotionStateMachine()
        t = 0.0

        # Advance to BACKSWING
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033

        # STRIKE entry: elbow=155 — this is the snapshot (elbow_angle_at_strike)
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=155.0, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 50, e_vel=60, s_vel=40, ts=t), t); t += 0.033
        # STRIKE frame: elbow=168 — running max updates (peak_elbow_extension)
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=168.0, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 100, e_vel=70, s_vel=45, ts=t), t); t += 0.033
        # STRIKE frame: elbow=162 — lower, deceleration triggers finalize
        r = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=162.0, w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 5, ts=t), t)

        self.assertTrue(r["strike_completed"])
        # Max angle across window = 168
        self.assertAlmostEqual(r["peak_metrics"]["peak_elbow_extension"], 168.0, places=0)
        # Snapshot at wrist-snap entry = 155 (does NOT change during accumulation)
        self.assertAlmostEqual(r["peak_metrics"]["elbow_angle_at_strike"], 155.0, places=0)
        # They must be different values
        self.assertNotEqual(
            r["peak_metrics"]["peak_elbow_extension"],
            r["peak_metrics"]["elbow_angle_at_strike"],
        )

    def test_follow_through_displacement_is_positive(self):
        """Follow-through displacement should be non-negative."""
        fsm = MotionStateMachine()
        t = 0.0

        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=165.0, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 50, e_vel=60, s_vel=40, ts=t), t); t += 0.033
        r = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 5, ts=t), t)

        self.assertTrue(r["strike_completed"])
        self.assertGreaterEqual(r["peak_metrics"]["follow_through_displacement"], 0.0)


class TestFSMReset(unittest.TestCase):
    def test_reset_while_in_strike_returns_to_idle(self):
        fsm = MotionStateMachine()
        t = 0.0

        # Drive into BACKSWING
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033
        # Enter STRIKE
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=165.0, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 50, e_vel=60, s_vel=40, ts=t), t)
        self.assertEqual(fsm.current_phase, StrokePhase.STRIKE)

        fsm.reset()
        self.assertEqual(fsm.current_phase, StrokePhase.IDLE)
        self.assertFalse(fsm._strike_fired)
        self.assertEqual(fsm._peak_wrist_velocity, 0.0)
        self.assertEqual(fsm._peak_elbow_extension, 0.0)

    def test_after_reset_new_stroke_fires_correctly(self):
        """After reset, FSM should be fully functional for next stroke."""
        fsm = MotionStateMachine()
        t = 0.0

        # Incomplete stroke → reset
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.reset()

        # New complete stroke
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, e_vel=ELBOW_LOADING_VELOCITY_DEG_S - 10, ts=t), t); t += 0.033
        r = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, elbow=165.0, w_vel=WRIST_STRIKE_VELOCITY_DEG_S + 50, e_vel=60, s_vel=40, ts=t), t); t += 0.033
        r2 = fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, w_vel=WRIST_DECELERATION_THRESHOLD_DEG_S - 5, ts=t), t)

        self.assertTrue(r2["strike_completed"])


class TestFSMPreparationAbort(unittest.TestCase):
    def test_arm_drops_in_preparation_aborts_to_idle(self):
        """If shoulder drops below FOLLOW_THROUGH_EXIT threshold during PREPARATION, reset."""
        fsm = MotionStateMachine()
        t = 0.0

        # Enter PREPARATION
        fsm.update(_kin(shoulder=SHOULDER_PREP_THRESHOLD_DEG + 5, ts=t), t); t += 0.033
        self.assertEqual(fsm.current_phase, StrokePhase.PREPARATION)

        # Arm drops suddenly
        fsm.update(_kin(shoulder=FOLLOW_THROUGH_EXIT_SHOULDER_DEG - 10, ts=t), t)
        self.assertEqual(fsm.current_phase, StrokePhase.IDLE)


class TestFSMResultSchema(unittest.TestCase):
    def test_update_always_returns_required_keys(self):
        """update() result must always contain state, strike_completed, peak_metrics."""
        fsm = MotionStateMachine()
        t = 0.0
        for shoulder in [30.0, 80.0, 30.0]:
            r = fsm.update(_kin(shoulder=shoulder, ts=t), t)
            self.assertIn("state", r)
            self.assertIn("strike_completed", r)
            self.assertIn("peak_metrics", r)
            t += 0.1


if __name__ == "__main__":
    unittest.main()
