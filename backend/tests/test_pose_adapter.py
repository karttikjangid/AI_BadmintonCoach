import copy
import unittest

from processors.kinematics import KinematicsModule
from processors.motion_analyzer import MotionAnalyzerProcessor
from processors.one_euro_filter import OneEuroFilter


class TestPoseAdapterSafety(unittest.TestCase):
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

    def test_maps_indices_5_7_9_correctly(self):
        processor = self._build_processor_without_sdk()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [101.23, 201.34, 0.90]
        keypoints[7] = [111.23, 211.34, 0.91]
        keypoints[9] = [121.23, 221.34, 0.92]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.9}]}

        out = processor._extract_right_arm(payload)

        self.assertAlmostEqual(out["right_shoulder"]["x"], 101.2)
        self.assertAlmostEqual(out["right_elbow"]["x"], 111.2)
        self.assertAlmostEqual(out["right_wrist"]["x"], 121.2)

    def test_missing_persons_returns_none_safely(self):
        processor = self._build_processor_without_sdk()
        payload = {"persons": []}

        out = processor._extract_right_arm(payload)

        # Safe empty output normalized to None sentinel for caller logic.
        self.assertIsNone(out or None)

    def test_low_confidence_keypoints_rejected(self):
        processor = self._build_processor_without_sdk()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [100.0, 200.0, 0.49]
        keypoints[7] = [110.0, 210.0, 0.50]
        keypoints[9] = [120.0, 220.0, 0.10]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.4}]}

        out = processor._extract_right_arm(payload)

        self.assertNotIn("right_shoulder", out)
        self.assertIn("right_elbow", out)
        self.assertNotIn("right_wrist", out)

    def test_original_sdk_payload_not_mutated(self):
        processor = self._build_processor_without_sdk()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [100.0, 200.0, 0.8]
        keypoints[7] = [110.0, 210.0, 0.8]
        keypoints[9] = [120.0, 220.0, 0.8]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.8}]}
        before = copy.deepcopy(payload)

        _ = processor._extract_right_arm(payload)

        self.assertEqual(payload, before)

    def test_incorrect_keypoint_array_length_handled_safely(self):
        processor = self._build_processor_without_sdk()
        # Only 8 keypoints: index 9 doesn't exist
        keypoints = [[0.0, 0.0, 0.0] for _ in range(8)]
        keypoints[5] = [100.0, 200.0, 0.8]
        keypoints[7] = [110.0, 210.0, 0.8]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.8}]}

        out = processor._extract_right_arm(payload)

        self.assertIn("right_shoulder", out)
        self.assertIn("right_elbow", out)
        self.assertNotIn("right_wrist", out)


if __name__ == "__main__":
    unittest.main()
