"""Phase 6: Coaching tool helpers – pure functions, no SDK imports.

Three exports used by motion_analyzer.attach_agent() and main.py:

    COACHING_PARAMETERS_SCHEMA  – explicit JSON schema registered with Gemini's
                                   function_declarations; bypasses introspection.

    build_coaching_payload()    – pure transform: FSM peak_metrics + classification
                                   → 7-key payload dict ready for tool registration.

    format_payload_as_prompt()  – human-readable prompt that seeds simple_response();
                                   intentionally contains NO raw deg/s numbers so the
                                   coach persona speaks in plain language.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON schema registered with Gemini via function_registry
# ---------------------------------------------------------------------------

COACHING_PARAMETERS_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "shot_type": {
            "type": "string",
            "description": (
                "Stroke classification: 'SMASH' (high velocity, full extension) "
                "or 'CONTROLLED' (placement / defensive shot)."
            ),
        },
        "confidence": {
            "type": "number",
            "description": (
                "Classifier confidence in [0.0, 1.0]. "
                "Values ≥ 0.75 indicate high biomechanical quality."
            ),
        },
        "biomechanical_flags": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "List of detected technique issues: "
                "'weak_wrist_snap', 'incomplete_elbow_extension', "
                "'velocity_chain_broken', 'short_follow_through'. "
                "Empty list means clean execution."
            ),
        },
        "peak_wrist_velocity": {
            "type": "number",
            "description": "Peak angular velocity of the wrist joint (degrees/second).",
        },
        "peak_elbow_extension": {
            "type": "number",
            "description": "Maximum elbow angle measured during the strike window (degrees). 180° = fully straight.",
        },
        "elbow_angle_at_strike": {
            "type": "number",
            "description": "Elbow angle snapshot captured at the instant the strike phase began (degrees).",
        },
        "follow_through_ok": {
            "type": "boolean",
            "description": (
                "True if the post-strike follow-through displacement exceeded the "
                "minimum biomechanical threshold (30°). False indicates a cut-short swing."
            ),
        },
    },
    "required": [
        "shot_type",
        "confidence",
        "biomechanical_flags",
        "peak_wrist_velocity",
        "peak_elbow_extension",
        "elbow_angle_at_strike",
        "follow_through_ok",
    ],
}


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------


def build_coaching_payload(peak_metrics: dict, classification: dict) -> dict:
    """Extract the 7 coaching fields from FSM + RuleEngine outputs.

    Raises ``KeyError`` on malformed inputs so callers fail fast rather than
    silently delivering incomplete feedback.

    Args:
        peak_metrics:   Dict returned by ``MotionStateMachine.update()["peak_metrics"]``.
        classification: Dict returned by ``RuleEngine.classify()``.

    Returns:
        Dict matching ``COACHING_PARAMETERS_SCHEMA``.
    """
    flags: list[str] = classification["biomechanical_flags"]
    return {
        "shot_type": classification["classified_shot_type"],
        "confidence": classification["confidence_score"],
        "biomechanical_flags": flags,
        "peak_wrist_velocity": peak_metrics["peak_wrist_velocity"],
        "peak_elbow_extension": peak_metrics["peak_elbow_extension"],
        "elbow_angle_at_strike": peak_metrics["elbow_angle_at_strike"],
        "follow_through_ok": "short_follow_through" not in flags,
    }


# ---------------------------------------------------------------------------
# Prompt formatter
# ---------------------------------------------------------------------------

_FLAG_LABELS: dict[str, str] = {
    "weak_wrist_snap": "weak wrist snap",
    "incomplete_elbow_extension": "incomplete elbow extension",
    "velocity_chain_broken": "broken velocity chain",
    "short_follow_through": "short follow-through",
}


def format_payload_as_prompt(payload: dict) -> str:
    """Return a human-readable seed prompt for ``agent.simple_response()``.

    Deliberately omits raw deg/s numbers — the coach persona operates in plain language.
    The prompt instructs Gemini to respond exclusively via ``provide_coaching_feedback``.

    Args:
        payload: Dict produced by ``build_coaching_payload()``.

    Returns:
        Single-paragraph string suitable for ``await agent.simple_response(prompt)``.
    """
    shot_type: str = payload["shot_type"]
    confidence: float = payload["confidence"]
    flags: list[str] = payload["biomechanical_flags"]
    elbow_ok: bool = payload["peak_elbow_extension"] >= 160.0
    follow_ok: bool = payload["follow_through_ok"]

    pct = int(round(confidence * 100))

    flag_text = ""
    if flags:
        readable = [_FLAG_LABELS.get(f, f.replace("_", " ")) for f in flags]
        flag_text = f" Issues detected: {', '.join(readable)}."

    elbow_desc = "full" if elbow_ok else "incomplete"
    follow_desc = "complete" if follow_ok else "short"

    return (
        f"Stroke analysis complete: {shot_type} shot, {pct}% classifier confidence."
        f"{flag_text}"
        f" Elbow extension was {elbow_desc} and follow-through was {follow_desc}."
        f" Please call provide_coaching_feedback with your structured coaching feedback"
        f" for this stroke."
    )


# ---------------------------------------------------------------------------
# LLM tool handler  (RULES.md §14 — LLM Layer, not Perception Layer)
# ---------------------------------------------------------------------------


def provide_coaching_feedback(**kwargs) -> str:
    """SDK tool callback invoked by Gemini when it calls provide_coaching_feedback.

    Lives here (llm/) to enforce RULES.md §14 layer separation:
        Perception layer  → motion_analyzer.py  (numeric / deterministic)
        LLM layer         → llm/coaching_tool.py (interpretive / display)

    Called by the function_registry machinery; never called directly by the processor.
    """
    shot = kwargs.get("shot_type", "UNKNOWN")
    conf = int(round(kwargs.get("confidence", 0.0) * 100))
    flags = kwargs.get("biomechanical_flags", [])
    follow_ok = kwargs.get("follow_through_ok", True)
    elbow = kwargs.get("peak_elbow_extension", 0.0)

    follow_str = "\u2713" if follow_ok else "\u2717"
    flags_str = flags if flags else "none \u2014 clean execution"

    logger.info(
        "\n%s\n  COACHING FEEDBACK\n  Shot: %s  (%d%% confidence)\n"
        "  Elbow extension: %.1f\u00b0  |  Follow-through: %s\n"
        "  Flags: %s\n%s",
        "=" * 60, shot, conf, elbow, follow_str, flags_str, "=" * 60,
    )
    return "Coaching feedback delivered."
