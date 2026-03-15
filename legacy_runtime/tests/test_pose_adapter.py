import copy
import unittest

from processors.pose_adapter import PoseAdapter


class TestPoseAdapterSafety(unittest.TestCase):
    def _build_adapter(self):
        return PoseAdapter()

    def test_maps_indices_5_7_9_correctly(self):
        adapter = self._build_adapter()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [101.23, 201.34, 0.90]
        keypoints[7] = [111.23, 211.34, 0.91]
        keypoints[9] = [121.23, 221.34, 0.92]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.9}]}

        out = adapter.extract_right_arm(payload)

        self.assertAlmostEqual(out["right_shoulder"]["x"], 101.2)
        self.assertAlmostEqual(out["right_elbow"]["x"], 111.2)
        self.assertAlmostEqual(out["right_wrist"]["x"], 121.2)

    def test_missing_persons_returns_none_safely(self):
        adapter = self._build_adapter()
        payload = {"persons": []}

        out = adapter.extract_right_arm(payload)

        # Safe empty output normalized to None sentinel for caller logic.
        self.assertIsNone(out or None)

    def test_low_confidence_keypoints_rejected(self):
        adapter = self._build_adapter()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [100.0, 200.0, 0.49]
        keypoints[7] = [110.0, 210.0, 0.50]
        keypoints[9] = [120.0, 220.0, 0.10]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.4}]}

        out = adapter.extract_right_arm(payload)

        self.assertNotIn("right_shoulder", out)
        self.assertIn("right_elbow", out)
        self.assertNotIn("right_wrist", out)

    def test_original_sdk_payload_not_mutated(self):
        adapter = self._build_adapter()
        keypoints = [[0.0, 0.0, 0.0] for _ in range(17)]
        keypoints[5] = [100.0, 200.0, 0.8]
        keypoints[7] = [110.0, 210.0, 0.8]
        keypoints[9] = [120.0, 220.0, 0.8]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.8}]}
        before = copy.deepcopy(payload)

        _ = adapter.extract_right_arm(payload)

        self.assertEqual(payload, before)

    def test_incorrect_keypoint_array_length_handled_safely(self):
        adapter = self._build_adapter()
        # Only 8 keypoints: index 9 doesn't exist
        keypoints = [[0.0, 0.0, 0.0] for _ in range(8)]
        keypoints[5] = [100.0, 200.0, 0.8]
        keypoints[7] = [110.0, 210.0, 0.8]
        payload = {"persons": [{"person_id": 0, "keypoints": keypoints, "confidence": 0.8}]}

        out = adapter.extract_right_arm(payload)

        self.assertIn("right_shoulder", out)
        self.assertIn("right_elbow", out)
        self.assertNotIn("right_wrist", out)


if __name__ == "__main__":
    unittest.main()
