"""RuleEngine — Phase 5: Deterministic Shot Classification

Stateless classifier that receives peak_metrics from MotionStateMachine
and applies threshold rules to produce SMASH or CONTROLLED classification.

Design principles:
    - Zero state: classify() is a pure function of its inputs.
    - All thresholds defined as module-level constants — easy to tune.
    - Confidence score = fraction of SMASH criteria met (0.25 steps).
    - Biomechanical flags are short identifier strings — LLM interprets them.
    - No natural language generation here.
    - O(1): four comparisons, one division.

Input (peak_metrics from MotionStateMachine.update()):
    {
        peak_wrist_velocity:         float  (deg/s, abs — max across STRIKE window)
        peak_elbow_velocity:         float  (deg/s, abs — max across STRIKE window)
        peak_shoulder_velocity:      float  (deg/s, abs — max across STRIKE window)
        peak_elbow_extension:        float  (deg   — max elbow ANGLE across STRIKE window)
        elbow_angle_at_strike:       float  (deg   — elbow ANGLE at moment of wrist snap)
        shoulder_angle_at_strike:    float  (deg)
        follow_through_displacement: float  (deg)
    }

    NOTE: peak_wrist/elbow/shoulder_velocity are already stored as abs() by the FSM.
    The velocity hierarchy rule therefore compares magnitudes directly.

Output:
    {
        classified_shot_type:  str          "SMASH" | "CONTROLLED"
        confidence_score:      float        0.0 – 1.0 (0.25 step)
        biomechanical_flags:   list[str]    empty list on perfect SMASH
    }
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Thresholds — all in degrees or degrees/second
# ---------------------------------------------------------------------------

# Wrist snap must exceed this to qualify as a smash (deg/s).
# thresholds.md gives 3.2 rad/s → 183 deg/s.
# Setting 400 deg/s as the live production threshold for clear smash intent;
# controlled clears and drops typically peak below 250 deg/s.
WRIST_SMASH_THRESHOLD_DEG_S: float = 400.0

# Elbow must be near-full extension at impact (deg).
# 180° = perfectly straight. A smash requires the arm almost fully extended.
# thresholds.md: ELBOW_EXTENSION_MAX_DEG = 170°.
ELBOW_SMASH_EXTENSION_DEG: float = 160.0

# Velocity hierarchy tolerance (deg/s).
# wrist_vel > elbow_vel must hold with at least this margin, and
# elbow_vel > shoulder_vel must hold with at least this margin.
# A small positive margin avoids false positives from rounding.
VELOCITY_HIERARCHY_MARGIN_DEG_S: float = 5.0

# Follow-through: shoulder must sweep at least this many degrees (deg)
# from strike entry to follow-through entry.
# Measures how fully the player committed to the stroke.
FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG: float = 30.0


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class RuleEngine:
    """
    Stateless deterministic shot classifier.

    No __init__ state. Call `classify(peak_metrics)` directly.
    Multiple calls are fully independent (no side effects).
    """

    def classify(self, peak_metrics: dict) -> dict:
        """
        Apply SMASH criteria rules to peak metrics from one completed stroke.

        Args:
            peak_metrics: Dict from MotionStateMachine._finalize_strike().
                          Must contain all 6 expected keys.

        Returns:
            {
                "classified_shot_type": "SMASH" | "CONTROLLED",
                "confidence_score":     float in [0.0, 1.0],
                "biomechanical_flags":  list[str],   # empty = ideal smash
            }
        """
        wrist_vel    = peak_metrics.get("peak_wrist_velocity", 0.0)
        elbow_ext    = peak_metrics.get("peak_elbow_extension", 0.0)
        elbow_vel    = peak_metrics.get("peak_elbow_velocity", 0.0)
        shoulder_vel = peak_metrics.get("peak_shoulder_velocity", 0.0)
        displacement = peak_metrics.get("follow_through_displacement", 0.0)

        flags: list[str] = []
        satisfied = 0

        # ------------------------------------------------------------------
        # Rule 1: Wrist snap power
        # ------------------------------------------------------------------
        if wrist_vel > WRIST_SMASH_THRESHOLD_DEG_S:
            satisfied += 1
        else:
            flags.append("weak_wrist_snap")

        # ------------------------------------------------------------------
        # Rule 2: Elbow extension at impact
        # ------------------------------------------------------------------
        if elbow_ext > ELBOW_SMASH_EXTENSION_DEG:
            satisfied += 1
        else:
            flags.append("incomplete_elbow_extension")

        # ------------------------------------------------------------------
        # Rule 3: Proximal-to-distal velocity hierarchy
        # |wrist_vel| > |elbow_vel| AND |elbow_vel| > |shoulder_vel|
        # FSM stores these as abs already; abs() here is defensive.
        # ------------------------------------------------------------------
        hierarchy_ok = (
            abs(wrist_vel) > abs(elbow_vel) + VELOCITY_HIERARCHY_MARGIN_DEG_S
            and abs(elbow_vel) > abs(shoulder_vel) + VELOCITY_HIERARCHY_MARGIN_DEG_S
        )
        if hierarchy_ok:
            satisfied += 1
        else:
            flags.append("velocity_chain_broken")

        # ------------------------------------------------------------------
        # Rule 4: Follow-through commitment
        # ------------------------------------------------------------------
        if displacement > FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG:
            satisfied += 1
        else:
            flags.append("short_follow_through")

        # ------------------------------------------------------------------
        # Decision: all 4 must be met for SMASH
        # ------------------------------------------------------------------
        classified = "SMASH" if satisfied == 4 else "CONTROLLED"
        confidence = round(satisfied / 4, 2)

        return {
            "classified_shot_type": classified,
            "confidence_score":     confidence,
            "biomechanical_flags":  flags,
        }
