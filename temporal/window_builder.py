"""Offline sliding-window dataset builder for temporal stroke classification.

This module converts a continuous pose timeline into overlapping fixed-size
windows and assigns each window a label from:
- smash
- controlled
- background

The supervision source is interval-level annotations produced in earlier stages.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_INTERVAL_COLUMNS = {"match_id", "rally", "start_frame", "end_frame", "label"}
INTERVAL_COLUMN_ORDER = ["match_id", "rally", "start_frame", "end_frame", "label"]
VALID_STROKE_LABELS = {"smash", "controlled"}
BACKGROUND_LABEL = "background"


def load_intervals(csv_path: str | Path) -> pd.DataFrame:
    """Load stroke interval supervision into a validated DataFrame."""
    path = Path(csv_path)
    intervals_df = pd.read_csv(path)

    missing = REQUIRED_INTERVAL_COLUMNS - set(intervals_df.columns)
    if missing:
        raise ValueError(f"Missing required interval columns: {sorted(missing)}")

    intervals_df = intervals_df[INTERVAL_COLUMN_ORDER].copy()
    intervals_df["start_frame"] = intervals_df["start_frame"].astype(int)
    intervals_df["end_frame"] = intervals_df["end_frame"].astype(int)
    intervals_df["rally"] = intervals_df["rally"].astype(int)
    intervals_df["label"] = intervals_df["label"].astype(str)

    invalid_labels = set(intervals_df["label"].unique()) - VALID_STROKE_LABELS
    if invalid_labels:
        raise ValueError(f"Unsupported labels found in intervals: {sorted(invalid_labels)}")

    bad_rows = intervals_df[intervals_df["start_frame"] > intervals_df["end_frame"]]
    if not bad_rows.empty:
        raise ValueError("Found intervals with start_frame > end_frame")

    return intervals_df.sort_values(["start_frame", "end_frame", "rally"]).reset_index(drop=True)


def simulate_pose_sequence(num_frames: int, feature_dim: int) -> np.ndarray:
    """Create a random pose tensor for offline pipeline testing only."""
    if num_frames <= 0:
        raise ValueError("num_frames must be > 0")
    if feature_dim <= 0:
        raise ValueError("feature_dim must be > 0")

    rng = np.random.default_rng(42)
    return rng.normal(size=(num_frames, feature_dim)).astype(np.float32)


def _overlap_frames(
    window_start: int,
    window_end: int,
    interval_start: int,
    interval_end: int,
) -> int:
    overlap_start = max(window_start, interval_start)
    overlap_end = min(window_end, interval_end)
    if overlap_start > overlap_end:
        return 0
    return overlap_end - overlap_start + 1


def build_sliding_windows(
    pose_tensor: np.ndarray,
    intervals_df: pd.DataFrame,
    window_size: int,
    stride: int,
    overlap_threshold: float,
    label_policy: str = "ratio",
    min_overlap_frames: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Build overlapping windows and labels from a continuous pose timeline."""
    if pose_tensor.ndim != 2:
        raise ValueError("pose_tensor must be a 2D array of shape (num_frames, feature_dim)")
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")
    if not 0.0 <= overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be in [0, 1]")
    if label_policy not in {"ratio", "absolute"}:
        raise ValueError("label_policy must be 'ratio' or 'absolute'")
    if min_overlap_frames <= 0:
        raise ValueError("min_overlap_frames must be > 0")

    missing = REQUIRED_INTERVAL_COLUMNS - set(intervals_df.columns)
    if missing:
        raise ValueError(f"intervals_df missing columns: {sorted(missing)}")

    num_frames, feature_dim = pose_tensor.shape
    if window_size > num_frames:
        raise ValueError("window_size cannot exceed number of frames")

    windows: list[np.ndarray] = []
    labels: list[str] = []

    intervals = intervals_df[["start_frame", "end_frame", "label"]].copy()

    for window_start in range(0, num_frames - window_size + 1, stride):
        window_end = window_start + window_size - 1

        window_block = pose_tensor[window_start : window_start + window_size]

        best_ratio = -1.0
        best_overlap = -1
        best_start = None
        best_label = BACKGROUND_LABEL

        for row in intervals.itertuples(index=False):
            start_frame = int(getattr(row, "start_frame"))
            end_frame = int(getattr(row, "end_frame"))
            overlap = _overlap_frames(window_start, window_end, start_frame, end_frame)
            if overlap == 0:
                continue
            ratio = overlap / window_size
            if label_policy == "absolute":
                if overlap < min_overlap_frames:
                    continue
            else:
                if ratio < overlap_threshold:
                    continue

            # Deterministic tie-break: max ratio -> max overlap -> earlier interval start.
            better = False
            if ratio > best_ratio:
                better = True
            elif ratio == best_ratio and overlap > best_overlap:
                better = True
            elif ratio == best_ratio and overlap == best_overlap:
                if best_start is None or start_frame < best_start:
                    better = True

            if better:
                best_ratio = ratio
                best_overlap = overlap
                best_start = start_frame
                best_label = str(getattr(row, "label"))

        windows.append(window_block)
        labels.append(best_label)

    if windows:
        x_windows = np.stack(windows, axis=0).reshape(-1, window_size, feature_dim)
    else:
        x_windows = np.empty((0, window_size, feature_dim), dtype=pose_tensor.dtype)

    y_labels = np.array(labels, dtype=object)
    return x_windows, y_labels


def print_dataset_statistics(y_labels: np.ndarray) -> None:
    """Print window dataset summary for quick offline inspection."""
    total = int(len(y_labels))
    counts = Counter(y_labels.tolist())
    background_count = counts.get(BACKGROUND_LABEL, 0)

    print("Dataset statistics")
    print(f"  windows: {total}")
    print("  class distribution:")
    for label in ["smash", "controlled", BACKGROUND_LABEL]:
        count = counts.get(label, 0)
        ratio = (count / total) if total else 0.0
        print(f"    {label}: {count} ({ratio:.2%})")

    background_ratio = (background_count / total) if total else 0.0
    print(f"  background ratio: {background_ratio:.2%}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build sliding temporal windows from stroke interval supervision.")
    parser.add_argument(
        "--intervals-csv",
        type=Path,
        default=Path("data/processed/stroke_intervals_match1.csv"),
        help="Path to interval supervision CSV.",
    )
    parser.add_argument(
        "--num-frames",
        type=int,
        default=70000,
        help="Number of timeline frames for simulation mode.",
    )
    parser.add_argument(
        "--feature-dim",
        type=int,
        default=34,
        help="Feature dimension for simulated pose tensor.",
    )
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--overlap-threshold", type=float, default=0.5)
    parser.add_argument("--label-policy", type=str, default="ratio", choices=["ratio", "absolute"])
    parser.add_argument("--min-overlap-frames", type=int, default=15)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    intervals_df = load_intervals(args.intervals_csv)
    pose_tensor = simulate_pose_sequence(num_frames=args.num_frames, feature_dim=args.feature_dim)
    x_windows, y_labels = build_sliding_windows(
        pose_tensor=pose_tensor,
        intervals_df=intervals_df,
        window_size=args.window_size,
        stride=args.stride,
        overlap_threshold=args.overlap_threshold,
        label_policy=args.label_policy,
        min_overlap_frames=args.min_overlap_frames,
    )

    print(f"X_windows shape: {x_windows.shape}")
    print(f"y_labels shape: {y_labels.shape}")
    print_dataset_statistics(y_labels)


if __name__ == "__main__":
    main()
