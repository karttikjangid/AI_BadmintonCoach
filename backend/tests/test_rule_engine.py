"""test_rule_engine.py — Unit tests for RuleEngine (Phase 5)

All inputs are synthetic peak_metrics dicts. No YOLO, no camera, no SDK.

Covers:
    - Perfect smash (all 4 criteria met) → SMASH, confidence=1.0, no flags
    - Low wrist velocity → CONTROLLED, weak_wrist_snap flag
    - Poor elbow extension → CONTROLLED, incomplete_elbow_extension flag
    - Velocity hierarchy broken → CONTROLLED, velocity_chain_broken flag
    - Short follow-through → CONTROLLED, short_follow_through flag
    - Partial satisfaction → confidence score = satisfied/4
    - Confidence always in [0.0, 1.0]
    - Two of four conditions → confidence=0.5
    - Three of four conditions → confidence=0.75
    - No side effects between calls (statelessness)
    - Missing keys default gracefully (no KeyError)
"""

import unittest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from processors.rule_engine import (
    RuleEngine,
    WRIST_SMASH_THRESHOLD_DEG_S,
    ELBOW_SMASH_EXTENSION_DEG,
    VELOCITY_HIERARCHY_MARGIN_DEG_S,
    FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG,
)


# ---------------------------------------------------------------------------
# Helper: build a perfect-smash peak_metrics dict and allow key overrides
# ---------------------------------------------------------------------------

def _smash_metrics(**overrides) -> dict:
    """Build a peak_metrics dict that satisfies all four SMASH criteria."""
    base = {
        "peak_wrist_velocity":         WRIST_SMASH_THRESHOLD_DEG_S + 100.0,
        "peak_elbow_extension":        ELBOW_SMASH_EXTENSION_DEG + 5.0,
        "peak_elbow_velocity":         WRIST_SMASH_THRESHOLD_DEG_S + 100.0 - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0,
        "peak_shoulder_velocity":      WRIST_SMASH_THRESHOLD_DEG_S + 100.0 - VELOCITY_HIERARCHY_MARGIN_DEG_S * 2 - 20.0,
        "follow_through_displacement": FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG + 10.0,
        "shoulder_angle_at_strike":    85.0,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSmashClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.re = RuleEngine()

    def test_perfect_smash_all_conditions(self):
        result = self.re.classify(_smash_metrics())
        self.assertEqual(result["classified_shot_type"], "SMASH")
        self.assertAlmostEqual(result["confidence_score"], 1.0)
        self.assertEqual(result["biomechanical_flags"], [])

    def test_smash_result_has_required_keys(self):
        result = self.re.classify(_smash_metrics())
        self.assertIn("classified_shot_type", result)
        self.assertIn("confidence_score", result)
        self.assertIn("biomechanical_flags", result)


class TestControlledClassification(unittest.TestCase):
    def setUp(self) -> None:
        self.re = RuleEngine()

    def test_controlled_low_wrist_velocity(self):
        """Rule 1 fails: wrist velocity too low."""
        m = _smash_metrics(peak_wrist_velocity=100.0,
                           peak_elbow_velocity=50.0,
                           peak_shoulder_velocity=20.0)
        result = self.re.classify(m)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertIn("weak_wrist_snap", result["biomechanical_flags"])

    def test_controlled_poor_elbow_extension(self):
        """Rule 2 fails: elbow not extended enough."""
        m = _smash_metrics(peak_elbow_extension=ELBOW_SMASH_EXTENSION_DEG - 20.0)
        result = self.re.classify(m)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertIn("incomplete_elbow_extension", result["biomechanical_flags"])

    def test_controlled_velocity_hierarchy_broken_elbow_exceeds_wrist(self):
        """Rule 3 fails: elbow_vel > wrist_vel (chain not intact)."""
        wrist = WRIST_SMASH_THRESHOLD_DEG_S + 50.0
        elbow = wrist + 100.0  # elbow faster than wrist — wrong
        m = _smash_metrics(peak_wrist_velocity=wrist, peak_elbow_velocity=elbow, peak_shoulder_velocity=50.0)
        result = self.re.classify(m)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertIn("velocity_chain_broken", result["biomechanical_flags"])

    def test_controlled_velocity_hierarchy_broken_shoulder_exceeds_elbow(self):
        """Rule 3 fails: shoulder_vel >= elbow_vel (chain broken at shoulder)."""
        wrist = WRIST_SMASH_THRESHOLD_DEG_S + 50.0
        elbow = wrist - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0
        shoulder = elbow + 50.0   # shoulder faster than elbow
        m = _smash_metrics(peak_wrist_velocity=wrist, peak_elbow_velocity=elbow, peak_shoulder_velocity=shoulder)
        result = self.re.classify(m)
        self.assertIn("velocity_chain_broken", result["biomechanical_flags"])

    def test_controlled_short_follow_through(self):
        """Rule 4 fails: follow-through displacement too small."""
        m = _smash_metrics(follow_through_displacement=FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG - 20.0)
        result = self.re.classify(m)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertIn("short_follow_through", result["biomechanical_flags"])

    def test_all_conditions_fail(self):
        """Zero conditions met → CONTROLLED, confidence=0.0, all four flags."""
        m = {
            "peak_wrist_velocity":         10.0,
            "peak_elbow_extension":        100.0,
            "peak_elbow_velocity":         200.0,   # elbow > wrist (hierarchy broken)
            "peak_shoulder_velocity":      300.0,
            "follow_through_displacement": 5.0,
        }
        result = self.re.classify(m)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertAlmostEqual(result["confidence_score"], 0.0)
        self.assertEqual(len(result["biomechanical_flags"]), 4)


class TestConfidenceScore(unittest.TestCase):
    def setUp(self) -> None:
        self.re = RuleEngine()

    def test_confidence_one_of_four(self):
        # Only wrist velocity passes; everything else fails
        m = {
            "peak_wrist_velocity":         WRIST_SMASH_THRESHOLD_DEG_S + 50.0,
            "peak_elbow_extension":        100.0,
            "peak_elbow_velocity":         200.0,   # hierarchy broken
            "peak_shoulder_velocity":      300.0,
            "follow_through_displacement": 5.0,
        }
        result = self.re.classify(m)
        self.assertAlmostEqual(result["confidence_score"], 0.25)

    def test_confidence_two_of_four(self):
        # Wrist velocity + elbow extension pass; hierarchy + follow-through fail
        wrist = WRIST_SMASH_THRESHOLD_DEG_S + 50.0
        elbow_vel = wrist + 100.0   # elbow > wrist → hierarchy broken
        m = {
            "peak_wrist_velocity":         wrist,
            "peak_elbow_extension":        ELBOW_SMASH_EXTENSION_DEG + 5.0,
            "peak_elbow_velocity":         elbow_vel,
            "peak_shoulder_velocity":      50.0,
            "follow_through_displacement": 5.0,    # short follow-through
        }
        result = self.re.classify(m)
        self.assertAlmostEqual(result["confidence_score"], 0.5)

    def test_confidence_three_of_four(self):
        # Wrist, elbow extension, hierarchy pass; follow-through fails
        wrist = WRIST_SMASH_THRESHOLD_DEG_S + 100.0
        elbow_vel = wrist - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0
        shoulder_vel = elbow_vel - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0
        m = {
            "peak_wrist_velocity":         wrist,
            "peak_elbow_extension":        ELBOW_SMASH_EXTENSION_DEG + 5.0,
            "peak_elbow_velocity":         elbow_vel,
            "peak_shoulder_velocity":      shoulder_vel,
            "follow_through_displacement": FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG - 20.0,
        }
        result = self.re.classify(m)
        self.assertAlmostEqual(result["confidence_score"], 0.75)
        self.assertEqual(len(result["biomechanical_flags"]), 1)
        self.assertIn("short_follow_through", result["biomechanical_flags"])

    def test_confidence_always_in_range(self):
        """Confidence must be in [0.0, 1.0] for every possible combination."""
        import itertools
        # All 16 binary combinations of 4 threshold conditions
        for bits in itertools.product([True, False], repeat=4):
            wrist_ok, elbow_ok, hier_ok, follow_ok = bits
            wrist = (WRIST_SMASH_THRESHOLD_DEG_S + 50) if wrist_ok else 10.0
            elbow_ext = (ELBOW_SMASH_EXTENSION_DEG + 5) if elbow_ok else 100.0
            if hier_ok:
                eVel = wrist - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0
                sVel = eVel - VELOCITY_HIERARCHY_MARGIN_DEG_S - 10.0
            else:
                eVel = wrist + 100.0  # breaks hierarchy
                sVel = 30.0
            follow = (FOLLOW_THROUGH_MIN_DISPLACEMENT_DEG + 10) if follow_ok else 5.0
            m = {"peak_wrist_velocity": wrist, "peak_elbow_extension": elbow_ext,
                 "peak_elbow_velocity": eVel, "peak_shoulder_velocity": sVel,
                 "follow_through_displacement": follow}
            result = self.re.classify(m)
            self.assertGreaterEqual(result["confidence_score"], 0.0)
            self.assertLessEqual(result["confidence_score"], 1.0)


class TestNoSideEffects(unittest.TestCase):
    def test_two_calls_are_independent(self):
        """Second call must not be influenced by first call's input."""
        re = RuleEngine()
        smash = _smash_metrics()
        bad = {"peak_wrist_velocity": 0.0, "peak_elbow_extension": 0.0,
               "peak_elbow_velocity": 0.0, "peak_shoulder_velocity": 0.0,
               "follow_through_displacement": 0.0}

        r1 = re.classify(smash)
        r2 = re.classify(bad)
        r3 = re.classify(smash)  # should match r1 exactly

        self.assertEqual(r1["classified_shot_type"], "SMASH")
        self.assertEqual(r2["classified_shot_type"], "CONTROLLED")
        self.assertEqual(r3["classified_shot_type"], "SMASH")
        self.assertAlmostEqual(r1["confidence_score"], r3["confidence_score"])

    def test_same_input_always_same_output(self):
        """Deterministic: identical inputs must produce identical outputs."""
        re = RuleEngine()
        m = _smash_metrics()
        results = [re.classify(m) for _ in range(5)]
        for r in results[1:]:
            self.assertEqual(r["classified_shot_type"], results[0]["classified_shot_type"])
            self.assertAlmostEqual(r["confidence_score"], results[0]["confidence_score"])


class TestMissingKeysSafety(unittest.TestCase):
    def test_empty_dict_returns_controlled_gracefully(self):
        """Completely empty dict: all .get() return 0.0 → CONTROLLED, no crash."""
        re = RuleEngine()
        result = re.classify({})
        self.assertIn("classified_shot_type", result)
        self.assertEqual(result["classified_shot_type"], "CONTROLLED")
        self.assertAlmostEqual(result["confidence_score"], 0.0)

    def test_partial_dict_no_keyerror(self):
        """Partial dict with only wrist: no KeyError."""
        re = RuleEngine()
        result = re.classify({"peak_wrist_velocity": WRIST_SMASH_THRESHOLD_DEG_S + 50.0})
        self.assertIn("classified_shot_type", result)


if __name__ == "__main__":
    unittest.main()
