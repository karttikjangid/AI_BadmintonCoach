"""End-to-end smoke tests for the coaching pipeline.

These tests verify the full chain from wire_coaching_pipeline through
coaching payload building to the final send_custom_event call — all
without requiring real Stream credentials or YOLO models.
"""

import unittest
from unittest.mock import MagicMock, patch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _DummyLLM:
    async def simple_response(self, prompt, processors=None, participant=None):
        return type("R", (), {"text": ""})()


class _DummyAgent:
    def __init__(self):
        self.llm = _DummyLLM()
        self.sent_events: list = []

    async def send_custom_event(self, data: dict):
        self.sent_events.append(data)

    async def simple_response(self, prompt):
        return type("R", (), {"text": ""})()


class _DummyProcessor:
    pass


# ---------------------------------------------------------------------------
# Smoke: coaching payload chain
# ---------------------------------------------------------------------------

class TestCoachingPayloadChain(unittest.IsolatedAsyncioTestCase):

    async def test_smash_event_structure(self):
        """SMASH classification produces the correct badminton_coaching event."""
        from llm.agent_wiring import wire_coaching_pipeline

        agent = _DummyAgent()
        proc = _DummyProcessor()
        wire_coaching_pipeline(agent, proc)

        peak_metrics = {
            "peak_wrist_velocity": 520.0,
            "peak_elbow_extension": 170.0,
            "elbow_angle_at_strike": 135.0,
        }
        classification = {
            "classified_shot_type": "SMASH",
            "confidence_score": 0.91,
            "biomechanical_flags": [],
        }

        await proc.on_strike_completed_callback(peak_metrics, classification)

        self.assertEqual(len(agent.sent_events), 1)
        evt = agent.sent_events[0]
        self.assertEqual(evt["type"], "badminton_coaching")
        self.assertEqual(evt["shot_type"], "SMASH")
        self.assertAlmostEqual(evt["confidence"], 0.91)
        self.assertEqual(evt["flags"], [])
        self.assertTrue(evt["follow_through_ok"])

    async def test_controlled_shot_with_flags(self):
        """CONTROLLED shot with flags propagates correctly to event."""
        from llm.agent_wiring import wire_coaching_pipeline

        agent = _DummyAgent()
        proc = _DummyProcessor()
        wire_coaching_pipeline(agent, proc)

        peak_metrics = {
            "peak_wrist_velocity": 280.0,
            "peak_elbow_extension": 140.0,
            "elbow_angle_at_strike": 100.0,
        }
        classification = {
            "classified_shot_type": "CONTROLLED",
            "confidence_score": 0.65,
            "biomechanical_flags": ["short_follow_through", "weak_wrist_snap"],
        }

        await proc.on_strike_completed_callback(peak_metrics, classification)

        evt = agent.sent_events[0]
        self.assertEqual(evt["shot_type"], "CONTROLLED")
        self.assertFalse(evt["follow_through_ok"])
        self.assertIn("short_follow_through", evt["flags"])
        self.assertIn("weak_wrist_snap", evt["flags"])

    async def test_two_consecutive_strikes(self):
        """Two consecutive callbacks each send one event."""
        from llm.agent_wiring import wire_coaching_pipeline

        agent = _DummyAgent()
        proc = _DummyProcessor()
        wire_coaching_pipeline(agent, proc)

        base_metrics = {
            "peak_wrist_velocity": 400.0,
            "peak_elbow_extension": 160.0,
            "elbow_angle_at_strike": 120.0,
        }
        base_cls = {
            "classified_shot_type": "SMASH",
            "confidence_score": 0.80,
            "biomechanical_flags": [],
        }

        await proc.on_strike_completed_callback(base_metrics, base_cls)
        await proc.on_strike_completed_callback(base_metrics, base_cls)

        self.assertEqual(len(agent.sent_events), 2)
        for evt in agent.sent_events:
            self.assertEqual(evt["type"], "badminton_coaching")


# ---------------------------------------------------------------------------
# Smoke: pose update chain
# ---------------------------------------------------------------------------

class TestPoseUpdateChain(unittest.IsolatedAsyncioTestCase):

    async def test_full_arm_pose_event(self):
        """Full right-arm pose produces a well-formed pose_update event."""
        from llm.agent_wiring import wire_coaching_pipeline

        agent = _DummyAgent()
        proc = _DummyProcessor()
        wire_coaching_pipeline(agent, proc)

        pose = {
            "right_shoulder": {"x": 0.45, "y": 0.30, "conf": 0.92},
            "right_elbow": {"x": 0.50, "y": 0.42, "conf": 0.88},
            "right_wrist": {"x": 0.55, "y": 0.55, "conf": 0.85},
            "nose": {"x": 0.48, "y": 0.15, "conf": 0.95},
        }
        await proc.on_pose_update(pose)

        self.assertEqual(len(agent.sent_events), 1)
        evt = agent.sent_events[0]
        self.assertEqual(evt["type"], "pose_update")
        kps = evt["keypoints"]
        self.assertIsInstance(kps, dict)
        for name, coords in kps.items():
            self.assertIsInstance(coords, list)
            self.assertEqual(len(coords), 2)
            self.assertGreaterEqual(coords[0], 0.0)
            self.assertLessEqual(coords[0], 1.0)
            self.assertGreaterEqual(coords[1], 0.0)
            self.assertLessEqual(coords[1], 1.0)


# ---------------------------------------------------------------------------
# Smoke: token server
# ---------------------------------------------------------------------------

class TestTokenServerSmoke(unittest.IsolatedAsyncioTestCase):

    async def test_token_endpoint_returns_200(self):
        """Token server can be spun up in-process and returns a valid response."""
        mock_stream = MagicMock()
        mock_stream.create_token.return_value = "smoke.token.abc"

        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        with patch.multiple(
            "token_server",
            STREAM_API_KEY="smoke_key",
            STREAM_API_SECRET="smoke_secret",
            STREAM_CALL_ID="smoke-call",
            STREAM_CALL_TYPE="default",
            Stream=MagicMock(return_value=mock_stream),
        ):
            from token_server import handle_token, handle_options
            app = web.Application()
            app.router.add_get("/token", handle_token)
            app.router.add_route("OPTIONS", "/token", handle_options)

            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/token?user_id=smoke-player")
                self.assertEqual(resp.status, 200)
                data = await resp.json()

        self.assertEqual(data["token"], "smoke.token.abc")
        self.assertEqual(data["user_id"], "smoke-player")
        self.assertEqual(data["api_key"], "smoke_key")
        self.assertEqual(data["call_id"], "smoke-call")

    async def test_cors_headers_present(self):
        """All responses include CORS headers."""
        mock_stream = MagicMock()
        mock_stream.create_token.return_value = "tok"

        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer

        with patch.multiple(
            "token_server",
            STREAM_API_KEY="k",
            STREAM_API_SECRET="s",
            STREAM_CALL_ID="c",
            STREAM_CALL_TYPE="default",
            Stream=MagicMock(return_value=mock_stream),
        ):
            from token_server import handle_token, handle_options
            app = web.Application()
            app.router.add_get("/token", handle_token)
            app.router.add_route("OPTIONS", "/token", handle_options)

            async with TestClient(TestServer(app)) as client:
                get_resp = await client.get("/token?user_id=x")
                options_resp = await client.options("/token")

        self.assertIn("Access-Control-Allow-Origin", get_resp.headers)
        self.assertIn("Access-Control-Allow-Origin", options_resp.headers)


if __name__ == "__main__":
    unittest.main()
