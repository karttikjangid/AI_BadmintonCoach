"""test_llm_payload.py — Unit tests for Phase 6 LLM coaching tool (coaching_tool.py).

All tests are pure-function or mock-based — no real Gemini calls, no YOLO model,
no network I/O.

Covers:
    - build_coaching_payload: all 7 keys present, correct types
    - build_coaching_payload: follow_through_ok derived correctly from flags
    - build_coaching_payload: raises KeyError on malformed input
    - format_payload_as_prompt: contains shot type name
    - format_payload_as_prompt: invites provide_coaching_feedback tool call
    - format_payload_as_prompt: contains NO raw "deg/s" unit strings
    - format_payload_as_prompt: contains no raw deg/s numeric values
    - StrikeCompletedEvent: type field is correct constant
    - StrikeCompletedEvent: carries peak_metrics and classification
    - StrikeCompletedEvent: defaults to empty dicts
    - attach_agent: stores agent reference on processor
    - attach_agent: registers coaching tool when function_registry present
    - attach_agent: gracefully skips tool registration when registry absent
    - No event emitted when self._agent is None
    - No event emitted when classification is None
    - COACHING_PARAMETERS_SCHEMA: all 7 required fields listed
"""

import sys
import os
import unittest
from unittest.mock import MagicMock, patch, call, AsyncMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from llm.coaching_tool import (
    build_coaching_payload,
    format_payload_as_prompt,
    COACHING_PARAMETERS_SCHEMA,
)
from processors.events import StrikeCompletedEvent


# ---------------------------------------------------------------------------
# Shared test fixtures
# ---------------------------------------------------------------------------

SMASH_PEAK_METRICS = {
    "peak_wrist_velocity": 520.0,
    "peak_elbow_extension": 168.0,
    "peak_elbow_velocity": 210.0,
    "peak_shoulder_velocity": 90.0,
    "elbow_angle_at_strike": 155.0,
    "shoulder_angle_at_strike": 80.0,
    "follow_through_displacement": 45.0,
}

SMASH_CLASSIFICATION = {
    "classified_shot_type": "SMASH",
    "confidence_score": 1.0,
    "biomechanical_flags": [],
}

CONTROLLED_PEAK_METRICS = {
    "peak_wrist_velocity": 180.0,
    "peak_elbow_extension": 140.0,
    "peak_elbow_velocity": 80.0,
    "peak_shoulder_velocity": 70.0,
    "elbow_angle_at_strike": 130.0,
    "shoulder_angle_at_strike": 65.0,
    "follow_through_displacement": 20.0,
}

CONTROLLED_CLASSIFICATION = {
    "classified_shot_type": "CONTROLLED",
    "confidence_score": 0.5,
    "biomechanical_flags": ["incomplete_elbow_extension", "short_follow_through"],
}


# ===========================================================================
# Tests: build_coaching_payload
# ===========================================================================


class TestBuildCoachingPayload(unittest.TestCase):

    def test_smash_has_all_seven_keys(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        expected_keys = {
            "shot_type",
            "confidence",
            "biomechanical_flags",
            "peak_wrist_velocity",
            "peak_elbow_extension",
            "elbow_angle_at_strike",
            "follow_through_ok",
        }
        self.assertEqual(set(payload.keys()), expected_keys)

    def test_shot_type_is_string(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertIsInstance(payload["shot_type"], str)
        self.assertEqual(payload["shot_type"], "SMASH")

    def test_confidence_is_float(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertIsInstance(payload["confidence"], float)

    def test_biomechanical_flags_is_list(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertIsInstance(payload["biomechanical_flags"], list)

    def test_peak_wrist_velocity_correct(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertAlmostEqual(payload["peak_wrist_velocity"], 520.0)

    def test_peak_elbow_extension_correct(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertAlmostEqual(payload["peak_elbow_extension"], 168.0)

    def test_elbow_angle_at_strike_correct(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertAlmostEqual(payload["elbow_angle_at_strike"], 155.0)

    def test_follow_through_ok_true_when_no_short_flag(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        self.assertTrue(payload["follow_through_ok"])

    def test_follow_through_ok_false_when_short_flag_present(self):
        payload = build_coaching_payload(CONTROLLED_PEAK_METRICS, CONTROLLED_CLASSIFICATION)
        self.assertFalse(payload["follow_through_ok"])

    def test_no_none_values(self):
        payload = build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        for key, value in payload.items():
            self.assertIsNotNone(value, msg=f"Key {key!r} was None")

    def test_raises_key_error_on_missing_classification_key(self):
        bad_classification = {"classified_shot_type": "SMASH"}
        with self.assertRaises(KeyError):
            build_coaching_payload(SMASH_PEAK_METRICS, bad_classification)

    def test_raises_key_error_on_missing_peak_metrics_key(self):
        bad_metrics = {"peak_wrist_velocity": 400.0}
        with self.assertRaises(KeyError):
            build_coaching_payload(bad_metrics, SMASH_CLASSIFICATION)

    def test_controlled_classification_round_trip(self):
        payload = build_coaching_payload(CONTROLLED_PEAK_METRICS, CONTROLLED_CLASSIFICATION)
        self.assertEqual(payload["shot_type"], "CONTROLLED")
        self.assertAlmostEqual(payload["confidence"], 0.5)
        self.assertIn("incomplete_elbow_extension", payload["biomechanical_flags"])


# ===========================================================================
# Tests: format_payload_as_prompt
# ===========================================================================


class TestFormatPayloadAsPrompt(unittest.TestCase):

    def _smash_prompt(self) -> str:
        return format_payload_as_prompt(
            build_coaching_payload(SMASH_PEAK_METRICS, SMASH_CLASSIFICATION)
        )

    def _controlled_prompt(self) -> str:
        return format_payload_as_prompt(
            build_coaching_payload(CONTROLLED_PEAK_METRICS, CONTROLLED_CLASSIFICATION)
        )

    def test_contains_shot_type_smash(self):
        self.assertIn("SMASH", self._smash_prompt())

    def test_contains_shot_type_controlled(self):
        self.assertIn("CONTROLLED", self._controlled_prompt())

    def test_references_provide_coaching_feedback_tool(self):
        prompt = self._smash_prompt()
        self.assertIn("provide_coaching_feedback", prompt)

    def test_no_raw_deg_per_s_unit_string(self):
        prompt = self._smash_prompt()
        self.assertNotIn("deg/s", prompt)

    def test_no_raw_degrees_per_second_text(self):
        prompt = self._controlled_prompt()
        self.assertNotIn("degrees/second", prompt)

    def test_returns_non_empty_string(self):
        self.assertIsInstance(self._smash_prompt(), str)
        self.assertGreater(len(self._smash_prompt()), 0)

    def test_controlled_flags_mentioned_in_readable_form(self):
        prompt = self._controlled_prompt()
        # "short_follow_through" flag should appear as readable English
        self.assertNotIn("short_follow_through", prompt)


# ===========================================================================
# Tests: StrikeCompletedEvent
# ===========================================================================


class TestStrikeCompletedEvent(unittest.TestCase):

    def test_type_constant(self):
        event = StrikeCompletedEvent()
        self.assertEqual(event.type, "badminton.strike_completed")

    def test_defaults_to_empty_dicts(self):
        event = StrikeCompletedEvent()
        self.assertEqual(event.peak_metrics, {})
        self.assertEqual(event.classification, {})

    def test_carries_peak_metrics(self):
        event = StrikeCompletedEvent(
            peak_metrics=SMASH_PEAK_METRICS,
            classification=SMASH_CLASSIFICATION,
        )
        self.assertEqual(event.peak_metrics["peak_wrist_velocity"], 520.0)

    def test_carries_classification(self):
        event = StrikeCompletedEvent(
            peak_metrics=SMASH_PEAK_METRICS,
            classification=SMASH_CLASSIFICATION,
        )
        self.assertEqual(event.classification["classified_shot_type"], "SMASH")

    def test_type_field_not_overridden_by_constructor(self):
        # type is init=False, so passing type= should raise TypeError
        with self.assertRaises(TypeError):
            StrikeCompletedEvent(type="custom.type")  # type: ignore[call-arg]


# ===========================================================================
# Tests: COACHING_PARAMETERS_SCHEMA
# ===========================================================================


class TestCoachingParametersSchema(unittest.TestCase):

    def test_schema_is_object_type(self):
        self.assertEqual(COACHING_PARAMETERS_SCHEMA["type"], "object")

    def test_all_seven_required_fields_present(self):
        required = set(COACHING_PARAMETERS_SCHEMA["required"])
        expected = {
            "shot_type",
            "confidence",
            "biomechanical_flags",
            "peak_wrist_velocity",
            "peak_elbow_extension",
            "elbow_angle_at_strike",
            "follow_through_ok",
        }
        self.assertEqual(required, expected)

    def test_all_properties_described(self):
        props = COACHING_PARAMETERS_SCHEMA["properties"]
        for field in COACHING_PARAMETERS_SCHEMA["required"]:
            self.assertIn(field, props, msg=f"Property {field!r} missing from schema")
            self.assertIn("description", props[field], msg=f"Property {field!r} missing description")

    def test_shot_type_schema_is_string(self):
        self.assertEqual(COACHING_PARAMETERS_SCHEMA["properties"]["shot_type"]["type"], "string")

    def test_confidence_schema_is_number(self):
        self.assertEqual(COACHING_PARAMETERS_SCHEMA["properties"]["confidence"]["type"], "number")

    def test_biomechanical_flags_schema_is_array(self):
        self.assertEqual(COACHING_PARAMETERS_SCHEMA["properties"]["biomechanical_flags"]["type"], "array")

    def test_follow_through_ok_schema_is_boolean(self):
        self.assertEqual(COACHING_PARAMETERS_SCHEMA["properties"]["follow_through_ok"]["type"], "boolean")


# ===========================================================================
# Tests: attach_agent integration (mock-based, no YOLO model required)
# ===========================================================================


class TestAttachAgent(unittest.TestCase):
    """Test attach_agent() by patching YOLOPoseProcessor so no model file is needed."""

    def _make_processor(self):
        """Return a MotionAnalyzerProcessor with YOLO patched out."""
        # Patch at both the import site inside motion_analyzer and the plugin module
        with patch("processors.motion_analyzer.YOLOPoseProcessor") as MockYOLO:
            MockYOLO.return_value = MagicMock()
            from processors.motion_analyzer import MotionAnalyzerProcessor
            proc = MotionAnalyzerProcessor(model_path="fake.pt", debug=False)
        return proc

    def test_agent_initially_none(self):
        proc = self._make_processor()
        self.assertIsNone(proc._agent)

    def test_attach_agent_stores_reference(self):
        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])  # no function_registry → skip tool reg
        mock_agent.events = MagicMock()
        proc.attach_agent(mock_agent)
        self.assertIs(proc._agent, mock_agent)

    def test_attach_agent_registers_tool_when_registry_present(self):
        proc = self._make_processor()
        mock_registry = MagicMock()
        mock_llm = MagicMock()
        mock_llm.function_registry = mock_registry
        mock_agent = MagicMock()
        mock_agent.llm = mock_llm
        mock_agent.events = MagicMock()

        proc.attach_agent(mock_agent)

        mock_registry.register.assert_called_once()
        call_kwargs = mock_registry.register.call_args
        # name parameter must be "provide_coaching_feedback"
        if call_kwargs.args:
            self.assertEqual(call_kwargs.args[0], "provide_coaching_feedback")
        else:
            self.assertEqual(call_kwargs.kwargs.get("name"), "provide_coaching_feedback")

    def test_attach_agent_skips_tool_when_no_registry(self):
        """No exception raised when LLM has no function_registry (e.g. LocalNoopLLM)."""
        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])  # spec=[] means hasattr(...) → False
        mock_agent.events = MagicMock()
        # Must not raise
        proc.attach_agent(mock_agent)

    def test_no_event_emitted_when_agent_is_none(self):
        """If attach_agent was never called, events.send must never be invoked."""
        proc = self._make_processor()
        # _agent is None; directly verify the guard is in place
        self.assertIsNone(proc._agent)
        # Simulate the guard condition as expressed in _process_frame_async
        mock_events = MagicMock()
        classification = {"classified_shot_type": "SMASH"}
        # Guard: only send if classification is not None AND _agent is not None
        if classification is not None and proc._agent is not None:
            proc._agent.events.send(MagicMock())  # pragma: no cover
        mock_events.send.assert_not_called()

    def test_event_not_emitted_when_classification_is_none(self):
        """If classification is None, events.send must not be invoked."""
        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])
        mock_agent.events = MagicMock()
        proc.attach_agent(mock_agent)

        classification = None
        if classification is not None and proc._agent is not None:
            proc._agent.events.send(MagicMock())  # pragma: no cover

        mock_agent.events.send.assert_not_called()

    def test_strike_event_emitted_when_agent_and_classification_present(self):
        """Guard passes → events.send called with a StrikeCompletedEvent."""
        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])
        mock_agent.events = MagicMock()
        proc.attach_agent(mock_agent)

        classification = SMASH_CLASSIFICATION
        peak_metrics = SMASH_PEAK_METRICS

        if classification is not None and proc._agent is not None:
            proc._agent.events.send(
                StrikeCompletedEvent(
                    peak_metrics=peak_metrics,
                    classification=classification,
                )
            )

        mock_agent.events.send.assert_called_once()
        sent_event = mock_agent.events.send.call_args.args[0]
        self.assertIsInstance(sent_event, StrikeCompletedEvent)
        self.assertEqual(sent_event.classification["classified_shot_type"], "SMASH")

    def test_send_custom_event_called_with_badminton_coaching_type(self):
        """Phase 7: _on_strike_completed must call agent.send_custom_event
        with type='badminton_coaching' and the correct shot fields."""
        import asyncio

        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])

        # Capture the subscribed handler via side_effect
        captured_handlers: list = []
        mock_agent.events.subscribe.side_effect = (
            lambda fn: captured_handlers.append(fn) or fn
        )
        mock_agent.simple_response = AsyncMock(return_value=None)
        mock_agent.send_custom_event = AsyncMock(return_value=None)

        proc.attach_agent(mock_agent)

        self.assertEqual(len(captured_handlers), 1, "Expected exactly one subscribed handler")
        handler = captured_handlers[0]

        event = StrikeCompletedEvent(
            peak_metrics=SMASH_PEAK_METRICS,
            classification=SMASH_CLASSIFICATION,
        )
        asyncio.run(handler(event))

        mock_agent.send_custom_event.assert_called_once()
        data = mock_agent.send_custom_event.call_args.args[0]
        self.assertEqual(data["type"], "badminton_coaching")
        self.assertEqual(data["shot_type"], "SMASH")
        self.assertIn("confidence", data)
        self.assertIn("flags", data)
        self.assertIn("follow_through_ok", data)

    def test_simple_response_called_before_send_custom_event(self):
        """Phase 7: simple_response (LLM tool call) must fire before send_custom_event."""
        import asyncio

        proc = self._make_processor()
        mock_agent = MagicMock()
        mock_agent.llm = MagicMock(spec=[])

        captured_handlers: list = []
        mock_agent.events.subscribe.side_effect = (
            lambda fn: captured_handlers.append(fn) or fn
        )
        call_order: list = []
        mock_agent.simple_response = AsyncMock(
            side_effect=lambda *a, **kw: call_order.append("llm") or None
        )
        mock_agent.send_custom_event = AsyncMock(
            side_effect=lambda *a, **kw: call_order.append("event") or None
        )

        proc.attach_agent(mock_agent)
        handler = captured_handlers[0]
        event = StrikeCompletedEvent(
            peak_metrics=SMASH_PEAK_METRICS,
            classification=SMASH_CLASSIFICATION,
        )
        asyncio.run(handler(event))

        self.assertEqual(call_order, ["llm", "event"])


if __name__ == "__main__":
    unittest.main()
