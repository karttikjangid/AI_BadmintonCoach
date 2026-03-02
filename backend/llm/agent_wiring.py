"""Agent wiring — bridges Perception and LLM layers.

Registers the coaching tool on the agent's function_registry and subscribes
the StrikeCompletedEvent handler that drives the coaching pipeline.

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
    """Register coaching tool and subscribe StrikeCompletedEvent handler on the agent."""

    # Register the custom event type on the bus (no-op if not supported)
    if hasattr(agent, "events") and hasattr(agent.events, "register"):
        try:
            agent.events.register(StrikeCompletedEvent)
        except Exception:
            pass  # bus may auto-register on first send

    # Register SDK-native coaching tool if the LLM supports function_registry.
    # provide_coaching_feedback lives in llm/coaching_tool.py (LLM layer) per RULES.md §14.
    if hasattr(agent.llm, "function_registry"):
        registry = agent.llm.function_registry
        from llm.coaching_tool import provide_coaching_feedback

        try:
            # register() is a decorator factory: register(...)(fn) → fn
            registry.register(
                name="provide_coaching_feedback",
                description=(
                    "Deliver structured biomechanical coaching feedback for a "
                    "completed badminton stroke. Call this once per stroke analysis."
                ),
                parameters_schema=COACHING_PARAMETERS_SCHEMA,
            )(provide_coaching_feedback)
        except Exception:
            pass  # LLM doesn't support tool registration (e.g. LocalNoopLLM)

    # Subscribe the coaching handler on the event bus
    if hasattr(agent, "events") and hasattr(agent.events, "subscribe"):
        try:
            @agent.events.subscribe
            async def _on_strike_completed(event: StrikeCompletedEvent) -> None:  # noqa: WPS430
                payload = build_coaching_payload(event.peak_metrics, event.classification)
                prompt = format_payload_as_prompt(payload)

                # Call Gemini for natural-language coaching, but don't let a
                # failure prevent the structured event from reaching the frontend.
                try:
                    await agent.simple_response(prompt)
                except Exception as exc:
                    logger.warning("LLM coaching call failed (%s); sending raw metrics.", exc)

                # Phase 7: push structured coaching JSON to Stream call participants.
                # LocalNoopEdge.send_custom_event() is already a no-op — no guard needed.
                await agent.send_custom_event({
                    "type": "badminton_coaching",
                    "shot_type": payload["shot_type"],
                    "confidence": payload["confidence"],
                    "flags": payload["biomechanical_flags"],
                    "follow_through_ok": payload["follow_through_ok"],
                })
        except Exception:
            pass  # bus subscription not available
