import math
import unittest
import copy

from processors.kinematics import KinematicsModule
from processors.motion_analyzer import MotionAnalyzerProcessor
from processors.one_euro_filter import OneEuroFilter


class TestPipelineFlowDeterministic(unittest.TestCase):
    def _build_processor_without_sdk(self):
        processor = MotionAnalyzerProcessor.__new__(MotionAnalyzerProcessor)
        processor.debug = False
        processor._prev_pose = {}
        processor._prev_shoulder_xy = None
        processor._kinematics = KinematicsModule()
        processor._filters = {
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
        return processor

    @staticmethod
    def _payload_frame_1():
        k = [[0.0, 0.0, 0.0] for _ in range(17)]
        k[5] = [300.0, 300.0, 0.95]
        k[7] = [340.0, 260.0, 0.90]
        k[9] = [380.0, 220.0, 0.92]
        return {"persons": [{"person_id": 0, "keypoints": k, "confidence": 0.92}]}

    @staticmethod
    def _payload_frame_2():
        k = [[0.0, 0.0, 0.0] for _ in range(17)]
        k[5] = [302.0, 301.0, 0.95]
        k[7] = [345.0, 255.0, 0.90]
        k[9] = [392.0, 208.0, 0.92]
        return {"persons": [{"person_id": 0, "keypoints": k, "confidence": 0.92}]}

    @staticmethod
    def _payload_from_wrist_angle_deg(angle_deg: float):
        # Build a synthetic person where elbow is origin and wrist is on a circle.
        # This gives direct control over wrist proxy angle in kinematics.
        radius = 100.0
        theta = math.radians(angle_deg)
        wx = radius * math.cos(theta)
        wy = radius * math.sin(theta)

        k = [[0.0, 0.0, 0.0] for _ in range(17)]
        # shoulder, elbow, wrist indices 5,7,9
        k[5] = [-100.0, 0.0, 0.95]
        k[7] = [0.0, 0.0, 0.95]
        k[9] = [wx, wy, 0.95]
        return {"persons": [{"person_id": 0, "keypoints": k, "confidence": 0.95}]}

    def test_pipeline_schema_nan_and_velocity_bounds(self):
        p = self._build_processor_without_sdk()

        raw1 = p._extract_right_arm(self._payload_frame_1())
        smooth1 = p._apply_smoothing(raw1, 1.000)
        kin1 = p._kinematics.compute(smooth1, 1.000)

        raw2 = p._extract_right_arm(self._payload_frame_2())
        smooth2 = p._apply_smoothing(raw2, 1.033)
        kin2 = p._kinematics.compute(smooth2, 1.033)

        self.assertIsNotNone(kin1)
        self.assertIsNotNone(kin2)

        required_keys = {
            "shoulder_angle",
            "elbow_angle",
            "wrist_angle",
            "shoulder_velocity",
            "elbow_velocity",
            "wrist_velocity",
            "timestamp",
        }
        self.assertTrue(required_keys.issubset(set(kin2.keys())))

        for value in kin2.values():
            if isinstance(value, (int, float)):
                self.assertFalse(math.isnan(value))
                self.assertTrue(math.isfinite(value))

        # Deterministic, bounded safety check (non-physical spikes should not appear here)
        self.assertLess(abs(kin2["shoulder_velocity"]), 10_000.0)
        self.assertLess(abs(kin2["elbow_velocity"]), 10_000.0)
        self.assertLess(abs(kin2["wrist_velocity"]), 10_000.0)

    def test_no_state_leak_across_processor_instances(self):
        p1 = self._build_processor_without_sdk()
        p2 = self._build_processor_without_sdk()

        raw = p1._extract_right_arm(self._payload_frame_1())
        smooth1 = p1._apply_smoothing(raw, 2.000)
        smooth2 = p2._apply_smoothing(raw, 2.000)

        # First frame in fresh processors should match exactly
        self.assertEqual(smooth1, smooth2)

    def test_multi_frame_identity_isolation_across_instances(self):
        p1 = self._build_processor_without_sdk()
        p2 = self._build_processor_without_sdk()

        payloads = [
            self._payload_frame_1(),
            self._payload_frame_2(),
            self._payload_frame_1(),
            self._payload_frame_2(),
        ]
        timestamps = [1.0, 1.033, 1.066, 1.099]

        outputs_1 = []
        outputs_2 = []

        for ts, payload in zip(timestamps, payloads):
            raw1 = p1._extract_right_arm(copy.deepcopy(payload))
            smooth1 = p1._apply_smoothing(raw1, ts)
            kin1 = p1._kinematics.compute(smooth1, ts)
            outputs_1.append({"raw": raw1, "smooth": smooth1, "kin": kin1})

            raw2 = p2._extract_right_arm(copy.deepcopy(payload))
            smooth2 = p2._apply_smoothing(raw2, ts)
            kin2 = p2._kinematics.compute(smooth2, ts)
            outputs_2.append({"raw": raw2, "smooth": smooth2, "kin": kin2})

        self.assertEqual(outputs_1, outputs_2)

    def test_wrist_wrap_under_smoothing_velocity_stays_small(self):
        p = self._build_processor_without_sdk()

        # Wrist proxy angle crosses +179 -> -179 with dt=0.1
        payload_1 = self._payload_from_wrist_angle_deg(179.0)
        payload_2 = self._payload_from_wrist_angle_deg(-179.0)

        raw1 = p._extract_right_arm(payload_1)
        smooth1 = p._apply_smoothing(raw1, 0.0)
        kin1 = p._kinematics.compute(smooth1, 0.0)
        self.assertEqual(kin1["wrist_velocity"], 0.0)

        raw2 = p._extract_right_arm(payload_2)
        smooth2 = p._apply_smoothing(raw2, 0.1)
        kin2 = p._kinematics.compute(smooth2, 0.1)

        self.assertTrue(math.isfinite(kin2["wrist_velocity"]))
        self.assertLess(abs(kin2["wrist_velocity"]), 200.0)


if __name__ == "__main__":
    unittest.main()
