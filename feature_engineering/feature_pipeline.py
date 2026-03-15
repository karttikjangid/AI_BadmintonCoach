"""
feature_pipeline.py — Stage 4: Feature Engineering

Exposes two output branches from the same temporal window input.
Callers must select the correct branch for their downstream model type.

Branch A (classical):  build_flat_features    → flat scalar feature dict
Branch B (temporal):   build_sequence_tensor  → 3-D ndarray (windows × timesteps × channels)

Both branches reuse legacy_runtime/processors/ as read-only feature generators.
Do not modify any file under legacy_runtime/.
"""

from __future__ import annotations

# TODO: import legacy_runtime/processors/ modules once interface is validated
# from legacy_runtime.processors import kinematics, one_euro_filter
# from legacy_runtime.processors import motion_state_machine, rule_engine


def build_flat_features(window: dict) -> dict[str, float]:
    """
    Branch A — Classical ML branch.

    Takes a single temporal window (Stage 3 output) and returns a flat dict
    of scalar features suitable for sklearn classifiers (LogisticRegression,
    RandomForestClassifier).

    Feature categories produced:
    - Summary statistics (peak, mean, std, percentile range) per joint signal,
      computed from kinematics.py angular velocity outputs
    - Phase duration ratios (PREP / BACKSWING / STRIKE / FOLLOW-THROUGH),
      computed from motion_state_machine.py phase timing
    - Velocity hierarchy indicators: whether peak velocity follows proximal-to-distal
      ordering (shoulder → elbow → wrist)
    - Temporal relational features between joints:
        wrist_elbow_peak_lag_ms        — time lag between wrist and elbow velocity peaks
        elbow_shoulder_peak_lag_ms     — time lag between elbow and shoulder velocity peaks
        kinetic_chain_compliance_ratio — fraction of frames where wrist > elbow > shoulder speed
        phase_entry_offset_<joint>     — frame offset at which each joint reaches 50% peak velocity
        peak_velocity_dispersion       — std of joint peak timestamps across the kinetic chain

    Upstream callers stack multiple dicts into a (num_windows, num_features) DataFrame
    before passing to sklearn. Use dataset_analysis.report_label_distribution and
    window_sampler before stacking to address class imbalance.

    Args:
        window: a single window dict from window_builder.build_windows(), containing:
                  window["window_id"]   — str
                  window["player_id"]   — str
                  window["labels"]      — dict with stroke_type, power_level, technique_score
                  window["frames"]      — list of frame dicts from Stage 2

    Returns:
        dict mapping feature_name (str) → value (float). All values are numeric scalars.

    Raises:
        NotImplementedError: not yet implemented — pipeline stages 1–3 must be
                             validated before this function is built.
    """
    # TODO: smooth per-frame keypoints with one_euro_filter
    # TODO: compute joint angles and angular velocities with kinematics
    # TODO: run motion_state_machine to get phase timing
    # TODO: run rule_engine to get biomechanical ratio flags
    # TODO: aggregate into scalar features
    raise NotImplementedError


def build_sequence_tensor(windows: list[dict]):
    """
    Branch B — Deep learning / temporal branch.

    Takes a list of temporal windows (Stage 3 output) and returns a 3-D array
    preserving the full frame-by-frame signal sequence without aggregation.

    Per-frame feature channels (same domain sources as Branch A, not aggregated):
    - Joint angles per frame (kinematics.py)
    - Angular velocities per frame (kinematics.py, after one_euro_filter smoothing)
    - Phase state one-hot encoding per frame (motion_state_machine.py)
    - Binary biomechanical rule flags per frame (rule_engine.py)

    Temporal ordering is strictly preserved. Do NOT aggregate or pool across
    the time axis — that is Branch A's responsibility.

    All windows in the input list must have the same number of frames. Windows
    shorter than window_size are excluded upstream by window_builder.py.

    Args:
        windows: list of window dicts from window_builder.build_windows()
                 Length N = number of windows.

    Returns:
        np.ndarray of shape (N, timesteps, per_frame_features) where:
          N                  = len(windows)
          timesteps          = number of frames per window (e.g., 60)
          per_frame_features = number of feature channels per frame

    Raises:
        NotImplementedError: not yet implemented — pipeline stages 1–3 must be
                             validated before this function is built.
    """
    # TODO: smooth per-frame keypoints with one_euro_filter
    # TODO: compute per-frame joint angles and velocities with kinematics
    # TODO: encode motion phase state per frame (one-hot)
    # TODO: compute binary rule flags per frame with rule_engine
    # TODO: stack channels into (timesteps, per_frame_features) array per window
    # TODO: stack windows into (N, timesteps, per_frame_features) ndarray
    raise NotImplementedError
