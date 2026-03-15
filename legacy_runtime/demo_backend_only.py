"""Quick backend-only terminal demo for badminton coaching pipeline.

Usage:
  cd backend
  uv run python demo_backend_only.py
"""

from __future__ import annotations

import json

from llm.coaching_tool import (
    build_coaching_payload,
    format_payload_as_prompt,
    provide_coaching_feedback,
)
from processors.rule_engine import RuleEngine


def _sample_smash_metrics() -> dict:
    return {
        "peak_wrist_velocity": 520.0,
        "peak_elbow_extension": 168.0,
        "peak_elbow_velocity": 210.0,
        "peak_shoulder_velocity": 90.0,
        "elbow_angle_at_strike": 155.0,
        "shoulder_angle_at_strike": 80.0,
        "follow_through_displacement": 45.0,
    }


def _sample_controlled_metrics() -> dict:
    return {
        "peak_wrist_velocity": 180.0,
        "peak_elbow_extension": 140.0,
        "peak_elbow_velocity": 80.0,
        "peak_shoulder_velocity": 70.0,
        "elbow_angle_at_strike": 130.0,
        "shoulder_angle_at_strike": 65.0,
        "follow_through_displacement": 20.0,
    }


def _run_case(rule_engine: RuleEngine, case_name: str, peak_metrics: dict) -> None:
    classification = rule_engine.classify(peak_metrics)
    payload = build_coaching_payload(peak_metrics, classification)
    prompt = format_payload_as_prompt(payload)

    print(f"\n=== {case_name} ===")
    print("classification:")
    print(json.dumps(classification, indent=2))
    print("coaching_payload:")
    print(json.dumps(payload, indent=2))
    print("prompt_for_llm:")
    print(prompt)

    provide_coaching_feedback(**payload)


def main() -> None:
    print("Backend-only demo: deterministic shot classification + coaching payload")
    rule_engine = RuleEngine()

    _run_case(rule_engine, "Smash Example", _sample_smash_metrics())
    _run_case(rule_engine, "Controlled Example", _sample_controlled_metrics())

    print("\nDemo complete.")


if __name__ == "__main__":
    main()
