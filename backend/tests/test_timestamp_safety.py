import math
import unittest

from processors.kinematics import KinematicsModule


class TestTimestampSafety(unittest.TestCase):
    def setUp(self):
        self.module = KinematicsModule()

    @staticmethod
    def _pose_a():
        return {
            "right_shoulder": {"x": 100.0, "y": 100.0},
            "right_elbow": {"x": 100.0, "y": 200.0},
            "right_wrist": {"x": 200.0, "y": 200.0},
        }

    @staticmethod
    def _pose_b_small_delta():
        return {
            "right_shoulder": {"x": 100.0, "y": 100.0},
            "right_elbow": {"x": 100.1, "y": 199.9},
            "right_wrist": {"x": 200.1, "y": 200.0},
        }

    @staticmethod
    def _pose_c_larger_delta():
        return {
            "right_shoulder": {"x": 100.0, "y": 100.0},
            "right_elbow": {"x": 120.0, "y": 180.0},
            "right_wrist": {"x": 220.0, "y": 180.0},
        }

    def test_dt_zero_no_division_error(self):
        self.module.compute(self._pose_a(), 1.0)
        out = self.module.compute(self._pose_b_small_delta(), 1.0)

        self.assertEqual(out["shoulder_velocity"], 0.0)
        self.assertEqual(out["elbow_velocity"], 0.0)
        self.assertEqual(out["wrist_velocity"], 0.0)

    def test_dt_extremely_small_velocity_bounded(self):
        self.module.compute(self._pose_a(), 1.0)
        out = self.module.compute(self._pose_b_small_delta(), 1.000001)

        for key in ("shoulder_velocity", "elbow_velocity", "wrist_velocity"):
            self.assertTrue(math.isfinite(out[key]))
            self.assertLess(abs(out[key]), 1_000_000.0)

    def test_dt_negative_handled_safely(self):
        self.module.compute(self._pose_a(), 2.0)
        out = self.module.compute(self._pose_b_small_delta(), 1.5)

        self.assertEqual(out["shoulder_velocity"], 0.0)
        self.assertEqual(out["elbow_velocity"], 0.0)
        self.assertEqual(out["wrist_velocity"], 0.0)

    def test_non_monotonic_timestamps_do_not_corrupt_state(self):
        self.module.compute(self._pose_a(), 1.0)
        out_good = self.module.compute(self._pose_c_larger_delta(), 2.0)
        self.assertNotEqual(out_good["shoulder_velocity"], 0.0)

        # Backward timestamp: should be safely ignored (zero velocity, no state update)
        out_bad = self.module.compute(self._pose_b_small_delta(), 1.5)
        self.assertEqual(out_bad["shoulder_velocity"], 0.0)

        # Next forward timestamp should still compute from the last valid state
        out_recovered = self.module.compute(self._pose_a(), 3.0)
        self.assertNotEqual(out_recovered["shoulder_velocity"], 0.0)

    def test_irregular_dt_sequence_sdk_callback_jitter(self):
        timestamps = [0.0, 0.1, 0.15, 0.15001, 0.3]
        poses = [
            self._pose_a(),
            self._pose_c_larger_delta(),
            self._pose_b_small_delta(),
            self._pose_c_larger_delta(),
            self._pose_a(),
        ]

        outputs = []
        for ts, pose in zip(timestamps, poses):
            outputs.append(self.module.compute(pose, ts))

        # No NaN/Inf despite jittery dt (including near-zero dt).
        for out in outputs:
            for key in ("shoulder_velocity", "elbow_velocity", "wrist_velocity"):
                self.assertTrue(math.isfinite(out[key]))

        # Recovery check: after dt returns to normal, values should be bounded again.
        recovered = outputs[-1]
        self.assertLess(abs(recovered["shoulder_velocity"]), 100_000.0)
        self.assertLess(abs(recovered["elbow_velocity"]), 100_000.0)
        self.assertLess(abs(recovered["wrist_velocity"]), 100_000.0)


if __name__ == "__main__":
    unittest.main()
