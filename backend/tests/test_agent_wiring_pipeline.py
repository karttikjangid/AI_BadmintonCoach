"""Tests for llm/agent_wiring.py — verifies coaching pipeline wiring and callbacks."""

import unittest


class _MockLLM:
    """LLM stub without function_registry — simulates LocalNoopLLM."""

    async def simple_response(self, text, processors=None, participant=None):
        resp = type("Resp", (), {"text": ""})()
        return resp


class _MockAgent:
    """Minimal agent stub with a spy on send_custom_event."""

    def __init__(self):
        self.llm = _MockLLM()
        self.sent_events: list = []

    async def send_custom_event(self, data: dict):
        self.sent_events.append(data)

    async def simple_response(self, prompt):
        return type("Resp", (), {"text": ""})()


class _MockProcessor:
    """Minimal processor stub — accepts arbitrary attribute assignment."""
    pass


# ---------------------------------------------------------------------------
# Wire-up correctness
# ---------------------------------------------------------------------------

class TestWirePipelineSetup(unittest.TestCase):

    def setUp(self):
        from llm.agent_wiring import wire_coaching_pipeline
        self.agent = _MockAgent()
        self.processor = _MockProcessor()
        wire_coaching_pipeline(self.agent, self.processor)

    def test_on_strike_completed_callback_is_set(self):
        cb = getattr(self.processor, "on_strike_completed_callback", None)
        self.assertIsNotNone(cb, "on_strike_completed_callback must be set")
        self.assertTrue(callable(cb))

    def test_on_pose_update_callback_is_set(self):
        cb = getattr(self.processor, "on_pose_update", None)
        self.assertIsNotNone(cb, "on_pose_update must be set")
        self.assertTrue(callable(cb))

    def test_wire_is_idempotent(self):
        """Calling wire_coaching_pipeline twice should not raise errors."""
        from llm.agent_wiring import wire_coaching_pipeline
        wire_coaching_pipeline(self.agent, self.processor)
        # Still callable after second call
        self.assertTrue(callable(self.processor.on_strike_completed_callback))


# ---------------------------------------------------------------------------
# Strike callback behaviour
# ---------------------------------------------------------------------------

class TestStrikeCallback(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        from llm.agent_wiring import wire_coaching_pipeline
        self.agent = _MockAgent()
        self.processor = _MockProcessor()
        wire_coaching_pipeline(self.agent, self.processor)

    async def test_sends_badminton_coaching_event(self):
        peak_metrics = {
            "peak_wrist_velocity": 450.0,
            "peak_elbow_extension": 160.0,
            "elbow_angle_at_strike": 120.0,
        }
        classification = {
            "classified_shot_type": "SMASH",
            "confidence_score": 0.88,
            "biomechanical_flags": ["weak_wrist_snap"],
        }
        await self.processor.on_strike_completed_callback(peak_metrics, classification)

        self.assertEqual(len(self.agent.sent_events), 1)
        evt = self.agent.sent_events[0]
        self.assertEqual(evt["type"], "badminton_coaching")

    def test_coaching_event_has_required_fields(self):
        import asyncio
        peak_metrics = {
            "peak_wrist_velocity": 400.0,
            "peak_elbow_extension": 155.0,
            "elbow_angle_at_strike": 110.0,
        }
        classification = {
            "classified_shot_type": "CONTROLLED",
            "confidence_score": 0.72,
            "biomechanical_flags": [],
        }
        asyncio.run(
            self.processor.on_strike_completed_callback(peak_metrics, classification)
        )
        evt = self.agent.sent_events[0]
        for field in ("type", "shot_type", "confidence", "flags", "follow_through_ok"):
            self.assertIn(field, evt, f"Missing field: {field}")

    async def test_follow_through_ok_when_no_short_flag(self):
        peak_metrics = {
            "peak_wrist_velocity": 500.0,
            "peak_elbow_extension": 170.0,
            "elbow_angle_at_strike": 130.0,
        }
        classification = {
            "classified_shot_type": "SMASH",
            "confidence_score": 0.95,
            "biomechanical_flags": [],  # no short_follow_through flag
        }
        await self.processor.on_strike_completed_callback(peak_metrics, classification)
        evt = self.agent.sent_events[0]
        self.assertTrue(evt["follow_through_ok"])

    async def test_follow_through_false_when_short_flag_present(self):
        peak_metrics = {
            "peak_wrist_velocity": 300.0,
            "peak_elbow_extension": 140.0,
            "elbow_angle_at_strike": 100.0,
        }
        classification = {
            "classified_shot_type": "CONTROLLED",
            "confidence_score": 0.65,
            "biomechanical_flags": ["short_follow_through"],
        }
        await self.processor.on_strike_completed_callback(peak_metrics, classification)
        evt = self.agent.sent_events[0]
        self.assertFalse(evt["follow_through_ok"])


# ---------------------------------------------------------------------------
# Pose update callback behaviour
# ---------------------------------------------------------------------------

class TestPoseUpdateCallback(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        from llm.agent_wiring import wire_coaching_pipeline
        self.agent = _MockAgent()
        self.processor = _MockProcessor()
        wire_coaching_pipeline(self.agent, self.processor)

    async def test_sends_pose_update_event(self):
        smoothed_pose = {
            "right_shoulder": {"x": 0.5, "y": 0.3, "conf": 0.9},
            "right_elbow": {"x": 0.55, "y": 0.45, "conf": 0.85},
            "right_wrist": {"x": 0.6, "y": 0.6, "conf": 0.88},
        }
        await self.processor.on_pose_update(smoothed_pose)

        self.assertEqual(len(self.agent.sent_events), 1)
        evt = self.agent.sent_events[0]
        self.assertEqual(evt["type"], "pose_update")
        self.assertIn("keypoints", evt)

    async def test_keypoints_are_normalized_pairs(self):
        smoothed_pose = {
            "right_shoulder": {"x": 0.45, "y": 0.30, "conf": 0.92},
            "right_elbow": {"x": 0.50, "y": 0.42, "conf": 0.88},
            "right_wrist": {"x": 0.55, "y": 0.55, "conf": 0.85},
        }
        await self.processor.on_pose_update(smoothed_pose)
        kps = self.agent.sent_events[0]["keypoints"]

        for name, coords in kps.items():
            self.assertIsInstance(coords, list, f"{name} should be [x, y] list")
            self.assertEqual(len(coords), 2, f"{name} list should have 2 elements")
            self.assertGreaterEqual(coords[0], 0.0)
            self.assertGreaterEqual(coords[1], 0.0)

    async def test_low_confidence_keypoints_are_excluded(self):
        smoothed_pose = {
            "right_shoulder": {"x": 0.5, "y": 0.3, "conf": 0.05},  # below 0.2 threshold
            "right_elbow": {"x": 0.55, "y": 0.45, "conf": 0.9},
        }
        await self.processor.on_pose_update(smoothed_pose)

        if self.agent.sent_events:
            kps = self.agent.sent_events[0].get("keypoints", {})
            self.assertNotIn("right_shoulder", kps)

    async def test_empty_pose_sends_no_event(self):
        """If no keypoints pass the confidence threshold, no event is sent."""
        smoothed_pose = {
            "right_shoulder": {"x": 0.5, "y": 0.3, "conf": 0.01},
            "right_elbow": {"x": 0.55, "y": 0.45, "conf": 0.02},
        }
        await self.processor.on_pose_update(smoothed_pose)
        self.assertEqual(len(self.agent.sent_events), 0)


# ---------------------------------------------------------------------------
# _extract_skeleton_keypoints pure function
# ---------------------------------------------------------------------------

class TestExtractSkeletonKeypoints(unittest.TestCase):

    def _fn(self, pose):
        from llm.agent_wiring import _extract_skeleton_keypoints
        return _extract_skeleton_keypoints(pose)

    def test_extracts_high_confidence_keypoints(self):
        pose = {
            "right_shoulder": {"x": 0.4, "y": 0.3, "conf": 0.9},
            "right_elbow": {"x": 0.5, "y": 0.4, "conf": 0.8},
            "right_wrist": {"x": 0.6, "y": 0.5, "conf": 0.88},
        }
        result = self._fn(pose)
        self.assertIn("right_shoulder", result)
        self.assertIn("right_elbow", result)
        self.assertIn("right_wrist", result)

    def test_filters_below_threshold(self):
        pose = {
            "right_shoulder": {"x": 0.4, "y": 0.3, "conf": 0.9},
            "right_elbow": {"x": 0.5, "y": 0.4, "conf": 0.1},  # < 0.2
        }
        result = self._fn(pose)
        self.assertIn("right_shoulder", result)
        self.assertNotIn("right_elbow", result)

    def test_coordinates_preserved(self):
        pose = {"right_shoulder": {"x": 0.4, "y": 0.25, "conf": 0.95}}
        result = self._fn(pose)
        x, y = result["right_shoulder"]
        self.assertAlmostEqual(x, 0.4, places=3)
        self.assertAlmostEqual(y, 0.25, places=3)

    def test_returns_empty_for_empty_pose(self):
        self.assertEqual(self._fn({}), {})

    def test_optional_keypoints_included_when_present(self):
        pose = {
            "nose": {"x": 0.5, "y": 0.1, "conf": 0.95},
            "right_hip": {"x": 0.45, "y": 0.6, "conf": 0.85},
        }
        result = self._fn(pose)
        self.assertIn("nose", result)
        self.assertIn("right_hip", result)


if __name__ == "__main__":
    unittest.main()
