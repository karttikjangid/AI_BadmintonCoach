import unittest

from processors.kinematics import KinematicsModule
from processors.motion_analyzer import MotionAnalyzerProcessor
from processors.one_euro_filter import OneEuroFilter


class TestOneEuroFilterMath(unittest.TestCase):
    def test_smoothing_factor_between_zero_and_one(self):
        alpha = OneEuroFilter._smoothing_factor(0.033, 1.0)
        self.assertGreater(alpha, 0.0)
        self.assertLess(alpha, 1.0)

    def test_smoothing_factor_increases_with_cutoff(self):
        low = OneEuroFilter._smoothing_factor(0.033, 0.5)
        high = OneEuroFilter._smoothing_factor(0.033, 3.0)
        self.assertGreater(high, low)

    def test_first_sample_passthrough(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        self.assertEqual(f(100.0, 0.0), 100.0)

    def test_jump_is_damped(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        f(100.0, 0.0)
        out = f(130.0, 0.033)
        self.assertGreater(out, 100.0)
        self.assertLess(out, 130.0)

    def test_constant_series_converges(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        t = 0.0
        out = 0.0
        for _ in range(20):
            out = f(42.0, t)
            t += 0.033
        self.assertAlmostEqual(out, 42.0, places=1)

    def test_non_increasing_timestamp_returns_previous(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        first = f(10.0, 1.0)
        same_t = f(99.0, 1.0)
        self.assertEqual(first, same_t)

    def test_reset_restores_initial_behavior(self):
        f = OneEuroFilter(min_cutoff=1.0, beta=0.007)
        f(10.0, 0.0)
        f(20.0, 0.033)
        f.reset()
        self.assertEqual(f(77.0, 2.0), 77.0)


class TestKinematicsMath(unittest.TestCase):
    def setUp(self):
        self.module = KinematicsModule()

    def test_shoulder_elevation_down_is_zero(self):
        shoulder = {"x": 100.0, "y": 100.0}
        elbow = {"x": 100.0, "y": 200.0}
        angle = self.module._shoulder_elevation(shoulder, elbow)
        self.assertAlmostEqual(angle, 0.0, places=1)

    def test_shoulder_elevation_up_is_180(self):
        shoulder = {"x": 100.0, "y": 200.0}
        elbow = {"x": 100.0, "y": 100.0}
        angle = self.module._shoulder_elevation(shoulder, elbow)
        self.assertAlmostEqual(angle, 180.0, places=1)

    def test_elbow_flexion_straight_is_180(self):
        shoulder = {"x": 100.0, "y": 100.0}
        elbow = {"x": 150.0, "y": 100.0}
        wrist = {"x": 200.0, "y": 100.0}
        angle = self.module._elbow_flexion(shoulder, elbow, wrist)
        self.assertAlmostEqual(angle, 180.0, places=1)

    def test_elbow_flexion_right_angle_is_90(self):
        shoulder = {"x": 100.0, "y": 100.0}
        elbow = {"x": 100.0, "y": 150.0}
        wrist = {"x": 150.0, "y": 150.0}
        angle = self.module._elbow_flexion(shoulder, elbow, wrist)
        self.assertAlmostEqual(angle, 90.0, places=1)

    def test_elbow_degenerate_returns_180(self):
        p = {"x": 100.0, "y": 100.0}
        angle = self.module._elbow_flexion(p, p, p)
        self.assertAlmostEqual(angle, 180.0, places=1)

    def test_wrist_proxy_right_is_zero(self):
        elbow = {"x": 100.0, "y": 100.0}
        wrist = {"x": 200.0, "y": 100.0}
        angle = self.module._wrist_proxy(elbow, wrist)
        self.assertAlmostEqual(angle, 0.0, places=1)

    def test_wrist_proxy_up_is_minus_90(self):
        elbow = {"x": 100.0, "y": 100.0}
        wrist = {"x": 100.0, "y": 0.0}
        angle = self.module._wrist_proxy(elbow, wrist)
        self.assertAlmostEqual(angle, -90.0, places=1)

    def test_angle_diff_wraps_correctly(self):
        d = self.module._angle_diff(-179.0, 179.0)
        self.assertAlmostEqual(d, 2.0, places=1)

    def test_compute_returns_none_when_missing_keypoints(self):
        pose = {
            "right_shoulder": {"x": 100.0, "y": 100.0},
            "right_wrist": {"x": 120.0, "y": 80.0},
        }
        self.assertIsNone(self.module.compute(pose, 0.0))

    def test_compute_first_frame_velocities_zero(self):
        pose = {
            "right_shoulder": {"x": 100.0, "y": 50.0},
            "right_elbow": {"x": 100.0, "y": 100.0},
            "right_wrist": {"x": 150.0, "y": 100.0},
        }
        out = self.module.compute(pose, 0.0)
        self.assertEqual(out["shoulder_velocity"], 0.0)
        self.assertEqual(out["elbow_velocity"], 0.0)
        self.assertEqual(out["wrist_velocity"], 0.0)

    def test_compute_second_frame_velocity_nonzero(self):
        pose1 = {
            "right_shoulder": {"x": 200.0, "y": 200.0},
            "right_elbow": {"x": 200.0, "y": 300.0},
            "right_wrist": {"x": 250.0, "y": 300.0},
        }
        pose2 = {
            "right_shoulder": {"x": 200.0, "y": 200.0},
            "right_elbow": {"x": 200.0, "y": 100.0},
            "right_wrist": {"x": 250.0, "y": 100.0},
        }
        self.module.compute(pose1, 0.0)
        out = self.module.compute(pose2, 0.033)
        self.assertNotEqual(out["shoulder_velocity"], 0.0)

    def test_reset_clears_velocity_state(self):
        pose = {
            "right_shoulder": {"x": 100.0, "y": 50.0},
            "right_elbow": {"x": 100.0, "y": 100.0},
            "right_wrist": {"x": 150.0, "y": 100.0},
        }
        self.module.compute(pose, 0.0)
        self.module.compute(pose, 0.033)
        self.module.reset()
        out = self.module.compute(pose, 1.0)
        self.assertEqual(out["shoulder_velocity"], 0.0)


class FakeTensor:
    def __init__(self, array):
        self._array = array

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class FakeKeypoints:
    def __init__(self, person_arrays):
        self.data = [FakeTensor(arr) for arr in person_arrays]


class FakeResult:
    def __init__(self, person_arrays):
        self.keypoints = FakeKeypoints(person_arrays)


class TestMotionAnalyzerStability(unittest.TestCase):
    def _build_processor_without_yolo(self):
        p = MotionAnalyzerProcessor.__new__(MotionAnalyzerProcessor)
        p.debug = False
        p._prev_pose = {}
        p._prev_shoulder_xy = None
        p._filters = {
            "right_shoulder": {
                "x": OneEuroFilter(min_cutoff=1.0, beta=0.007),
                "y": OneEuroFilter(min_cutoff=1.0, beta=0.007),
            },
            "right_elbow": {
                "x": OneEuroFilter(min_cutoff=1.0, beta=0.007),
                "y": OneEuroFilter(min_cutoff=1.0, beta=0.007),
            },
            "right_wrist": {
                "x": OneEuroFilter(min_cutoff=1.0, beta=0.007),
                "y": OneEuroFilter(min_cutoff=1.0, beta=0.007),
            },
        }
        p._kinematics = KinematicsModule()
        return p

    def test_reject_outlier_jump(self):
        p = self._build_processor_without_yolo()

        first = {
            "right_shoulder": {"x": 100.0, "y": 100.0, "conf": 0.9},
        }
        second = {
            "right_shoulder": {"x": 500.0, "y": 500.0, "conf": 0.9},
        }

        accepted_first = p._reject_outlier_jumps(first)
        accepted_second = p._reject_outlier_jumps(second)

        self.assertIn("right_shoulder", accepted_first)
        self.assertEqual(accepted_second, {})

    def test_extract_prefers_candidate_near_previous_shoulder(self):
        p = self._build_processor_without_yolo()
        p._prev_shoulder_xy = (100.0, 100.0)

        person_far = [[0.0, 0.0, 0.0] for _ in range(17)]
        person_near = [[0.0, 0.0, 0.0] for _ in range(17)]

        # far candidate with higher confidence
        person_far[5] = [500.0, 500.0, 0.99]
        person_far[7] = [520.0, 500.0, 0.99]
        person_far[9] = [540.0, 500.0, 0.99]

        # near candidate with slightly lower confidence
        person_near[5] = [105.0, 102.0, 0.8]
        person_near[7] = [120.0, 110.0, 0.8]
        person_near[9] = [140.0, 120.0, 0.8]

        result = FakeResult([person_far, person_near])
        out = p._extract_right_arm(result)

        self.assertIn("right_shoulder", out)
        self.assertAlmostEqual(out["right_shoulder"]["x"], 105.0, places=1)


if __name__ == "__main__":
    unittest.main()
