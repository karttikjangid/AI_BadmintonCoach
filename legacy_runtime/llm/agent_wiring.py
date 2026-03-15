"""Agent wiring — bridges Perception and LLM layers.

Registers the coaching tool on the agent's function_registry and wires the
StrikeCompletedEvent handler via a direct processor callback (primary path)
plus the SDK event bus subscription (secondary path, when available).

Per RULES.md §14 this file lives at the boundary between layers.
"""

from __future__ import annotations

import logging

from processors.events import StrikeCompletedEvent
from llm.coaching_tool import (
    COACHING_PARAMETERS_SCHEMA,
    build_coaching_payload,
    format_payload_as_prompt,
)

logger = logging.getLogger(__name__)


def wire_coaching_pipeline(agent, processor) -> None:  # noqa: ANN001
    """Register coaching tool and wire StrikeCompletedEvent handler on the agent.

    Uses two complementary mechanisms so that the pipeline works regardless of
    whether the SDK event bus supports custom subscriptions:

    1. Direct callback on the processor (always works — set unconditionally).
    2. SDK event bus subscription (attempted; logged on failure instead of silenced).
    """

    # ------------------------------------------------------------------
    # 1. Register SDK-native coaching tool if the LLM supports function_registry.
    # ------------------------------------------------------------------
    if hasattr(agent.llm, "function_registry"):
        registry = agent.llm.function_registry
        from llm.coaching_tool import provide_coaching_feedback

        try:
            registry.register(
                name="provide_coaching_feedback",
                description=(
                    "Deliver structured biomechanical coaching feedback for a "
                    "completed badminton stroke. Call this once per stroke analysis."
                ),
                parameters_schema=COACHING_PARAMETERS_SCHEMA,
            )(provide_coaching_feedback)
        except Exception as exc:
            logger.debug("Tool registration skipped (LLM may not support it): %s", exc)

    # ------------------------------------------------------------------
    # 2. Build the coaching handler (shared by both wiring paths below).
    # ------------------------------------------------------------------
    async def _handle_strike(peak_metrics: dict, classification: dict) -> None:
        payload = build_coaching_payload(peak_metrics, classification)
        prompt = format_payload_as_prompt(payload)

        try:
            response = await agent.simple_response(prompt)
            response_text = (getattr(response, "text", "") or "").strip()
            if response_text:
                logger.info("Gemini coaching response: %s", response_text)
            else:
                logger.info("Gemini responded without text; sending raw metrics event.")
        except Exception as exc:
            logger.warning("LLM coaching call failed (%s); sending raw metrics.", exc)

        await agent.send_custom_event({
            "type": "badminton_coaching",
            "shot_type": payload["shot_type"],
            "confidence": payload["confidence"],
            "flags": payload["biomechanical_flags"],
            "follow_through_ok": payload["follow_through_ok"],
        })

    # ------------------------------------------------------------------
    # 3a. Primary path: direct callback on the processor.
    #     Called unconditionally — no event bus required.
    # ------------------------------------------------------------------
    async def _on_strike_callback(peak_metrics: dict, classification: dict) -> None:
        try:
            await _handle_strike(peak_metrics, classification)
        except Exception as exc:
            logger.error("Coaching pipeline error: %s", exc)

    processor.on_strike_completed_callback = _on_strike_callback
    logger.debug("Coaching callback registered directly on processor.")

    # ------------------------------------------------------------------
    # 3b. Secondary path: SDK event bus subscription (best-effort).
    # ------------------------------------------------------------------
    if hasattr(agent, "events") and hasattr(agent.events, "register"):
        try:
            agent.events.register(StrikeCompletedEvent)
        except Exception as exc:
            logger.debug("Event bus register skipped: %s", exc)

    if hasattr(agent, "events") and hasattr(agent.events, "subscribe"):
        try:
            @agent.events.subscribe
            async def _on_strike_event(event: StrikeCompletedEvent) -> None:  # noqa: WPS430
                # Secondary path: fires if the SDK event bus routes this event here.
                # In production, motion_analyzer.py uses on_strike_completed_callback
                # (primary path) and no longer calls events.send(), so this handler
                # is never duplicated. Kept functional for backward compatibility.
                try:
                    await _handle_strike(event.peak_metrics, event.classification)
                except Exception as exc:
                    logger.error("Event bus coaching handler error: %s", exc)
        except Exception as exc:
            logger.debug("Event bus subscription skipped: %s", exc)

    # ------------------------------------------------------------------
    # 4. Pose-update callback: sends throttled keypoint events to frontend.
    # ------------------------------------------------------------------
    async def _on_pose_update(smoothed_pose: dict) -> None:
        try:
            keypoints = _extract_skeleton_keypoints(smoothed_pose)
            if keypoints:
                await agent.send_custom_event({"type": "pose_update", "keypoints": keypoints})
        except Exception as exc:
            logger.debug("Pose update send failed: %s", exc)

    processor.on_pose_update = _on_pose_update
    logger.debug("Pose update callback registered on processor.")


def _extract_skeleton_keypoints(smoothed_pose: dict) -> dict:
    """Extract right-arm keypoints (+ nose/hip for body reference) from smoothed_pose.

    Returns a dict of {joint_name: [x, y]} with values already normalized 0-1
    (the pose adapter stores coordinates as {'x': float, 'y': float, 'conf': float}).
    Returns {} if required keypoints are missing.
    """
    wanted = ("right_shoulder", "right_elbow", "right_wrist", "nose", "right_hip")
    out: dict = {}
    for key in wanted:
        kp = smoothed_pose.get(key)
        if kp and kp.get("conf", 0) > 0.2:
            out[key] = [round(kp["x"], 4), round(kp["y"], 4)]
    return out
