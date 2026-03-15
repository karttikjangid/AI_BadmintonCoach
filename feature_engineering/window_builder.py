"""
window_builder.py — Stage 3: Temporal Window Builder

Windowing strategy: overlapping sliding windows (FINAL — stroke-bounded windows
are not used in this pipeline).

Default parameters (overridable via dataset/manifest.json):
    window_size = 60 frames
    stride      = 15 frames

Label assignment rule:
    overlap_ratio = (frames in window inside a stroke boundary) / window_size

    overlap_ratio >= 0.50  →  stroke_type = <that stroke's label>
    overlap_ratio <  0.50  →  stroke_type = "background"
    two strokes each >= 0.50 total → flagged "ambiguous", excluded from training

Output schema per window:
    {
        "window_id": str,
        "player_id": str,
        "labels": {
            "stroke_type": "smash | drop | clear | drive | net | serve | background",
            "power_level":     float | None,
            "technique_score": float | None,
        },
        "frames": [<subset of Stage 2 frame dicts>]
    }
"""

from __future__ import annotations


def build_windows(
    frame_sequence: dict,
    annotations: list[dict],
    window_size: int = 60,
    stride: int = 15,
) -> list[dict]:
    """
    Slice a frame sequence into overlapping labeled windows.

    Applies a sliding window across all frames in frame_sequence with the given
    window_size and stride. Each window is labeled by computing its overlap with
    the provided stroke boundary annotations.

    Args:
        frame_sequence: Stage 2 output dict containing:
                          frame_sequence["video_id"]  — str
                          frame_sequence["fps"]        — float
                          frame_sequence["pose_model"] — str
                          frame_sequence["frames"]     — list of frame dicts
        annotations: list of stroke boundary dicts, each containing:
                       annotation["player_id"]    — str
                       annotation["start_frame"]  — int
                       annotation["end_frame"]    — int
                       annotation["stroke_type"]  — str
                       annotation["power_level"]  — float | None  (optional)
                       annotation["technique_score"] — float | None  (optional)
        window_size: number of frames per window (default 60)
        stride: frame step between consecutive window starts (default 15)

    Returns:
        list of window dicts. Windows flagged "ambiguous" are included with
        labels["stroke_type"] = "ambiguous" so callers can filter them out.

    Raises:
        NotImplementedError: not yet implemented.
    """
    # TODO: validate frame_sequence has required keys
    # TODO: iterate start_frame in range(0, total_frames - window_size + 1, stride)
    # TODO: for each window, compute overlap_ratio against each annotation
    # TODO: apply label assignment rule (>= 0.50 → stroke, < 0.50 → background, ambiguous)
    # TODO: build and return list of window dicts
    raise NotImplementedError
