"""Offline sliding-window dataset builder for temporal stroke classification.

This module converts a continuous pose timeline into overlapping fixed-size
windows and assigns each window a label from:
- smash
- controlled
- background

The supervision source is interval-level annotations produced in earlier stages.

Supported label policies:
- ratio: label by overlap ratio threshold
- absolute: label by absolute overlap frame count
- center: label by center-frame containment priority (smash > controlled)
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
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
    pose_frame_indices: np.ndarray | None = None,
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
    if label_policy not in {"ratio", "absolute", "center"}:
        raise ValueError("label_policy must be 'ratio', 'absolute', or 'center'")
    if min_overlap_frames <= 0:
        raise ValueError("min_overlap_frames must be > 0")

    missing = REQUIRED_INTERVAL_COLUMNS - set(intervals_df.columns)
    if missing:
        raise ValueError(f"intervals_df missing columns: {sorted(missing)}")

    num_frames, feature_dim = pose_tensor.shape
    if window_size > num_frames:
        raise ValueError("window_size cannot exceed number of frames")
    if pose_frame_indices is not None:
        if pose_frame_indices.ndim != 1:
            raise ValueError("pose_frame_indices must be a 1D array when provided")
        if pose_frame_indices.shape[0] != num_frames:
            raise ValueError("pose_frame_indices length must match pose_tensor num_frames")

    windows: list[np.ndarray] = []
    labels: list[str] = []

    intervals = intervals_df[["start_frame", "end_frame", "label"]].copy()

    for window_start in range(0, num_frames - window_size + 1, stride):
        window_end = window_start + window_size - 1

        window_block = pose_tensor[window_start : window_start + window_size]

        if label_policy == "center":
            center_row_idx = window_start + (window_size // 2)
            if pose_frame_indices is not None:
                window_center = int(pose_frame_indices[center_row_idx])
            else:
                window_center = center_row_idx
            center_in_controlled = False
            center_label = BACKGROUND_LABEL

            for row in intervals.itertuples(index=False):
                start_frame = int(getattr(row, "start_frame"))
                end_frame = int(getattr(row, "end_frame"))
                if start_frame <= window_center <= end_frame:
                    label = str(getattr(row, "label"))
                    if label == "smash":
                        center_label = "smash"
                        break
                    if label == "controlled":
                        center_in_controlled = True

            if center_label != "smash" and center_in_controlled:
                center_label = "controlled"

            windows.append(window_block)
            labels.append(center_label)
            continue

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


def compute_window_quality_metrics(x_windows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-window (nan_ratio, mean_confidence) arrays.

    Confidence is computed from every 3rd channel starting at index 2 under
    the Stage-2 pose contract layout (x, y, conf) * 17 keypoints.
    """
    if x_windows.ndim != 3:
        raise ValueError("x_windows must be 3D: (num_windows, window_size, feature_dim)")

    nan_ratio = np.isnan(x_windows).mean(axis=(1, 2)).astype(np.float32)

    feature_dim = x_windows.shape[2]
    if feature_dim < 3:
        raise ValueError("feature_dim must be >= 3 to compute confidence channels")

    conf_values = x_windows[:, :, 2::3]
    conf_sum = np.nansum(conf_values, axis=(1, 2))
    conf_count = np.sum(~np.isnan(conf_values), axis=(1, 2))
    mean_conf = np.divide(
        conf_sum,
        conf_count,
        out=np.full(x_windows.shape[0], np.nan, dtype=np.float32),
        where=conf_count > 0,
    ).astype(np.float32)

    return nan_ratio, mean_conf


def apply_quality_gate(
    x_windows: np.ndarray,
    y_labels: np.ndarray,
    max_nan_ratio: float = 0.1,
    min_mean_confidence: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Filter windows by NaN ratio and mean confidence thresholds."""
    if x_windows.shape[0] != y_labels.shape[0]:
        raise ValueError("x_windows and y_labels must have same number of windows")

    nan_ratio, mean_conf = compute_window_quality_metrics(x_windows)
    keep_mask = (nan_ratio <= max_nan_ratio) & (mean_conf >= min_mean_confidence)

    return x_windows[keep_mask], y_labels[keep_mask], nan_ratio, mean_conf


def summarize_window_dataset(y_labels: np.ndarray, window_nan_ratio: np.ndarray) -> dict:
    """Build dataset statistics required for reporting."""
    counts = Counter(y_labels.tolist())
    class_distribution = {
        "smash": int(counts.get("smash", 0)),
        "controlled": int(counts.get("controlled", 0)),
        "background": int(counts.get("background", 0)),
    }
    return {
        "num_windows": int(len(y_labels)),
        "class_distribution": class_distribution,
        "mean_nan_ratio_per_window": float(np.mean(window_nan_ratio)) if len(window_nan_ratio) else float("nan"),
    }


def save_window_dataset_npz(
    output_path: str | Path,
    x_windows: np.ndarray,
    y_labels: np.ndarray,
    nan_ratio_per_window: np.ndarray,
    mean_conf_per_window: np.ndarray,
    stats: dict,
) -> Path:
    """Persist window dataset arrays and summary metadata to NPZ."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X_windows=x_windows,
        y_labels=y_labels,
        nan_ratio_per_window=nan_ratio_per_window,
        mean_conf_per_window=mean_conf_per_window,
        stats_json=np.array(json.dumps(stats), dtype=object),
    )
    return out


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
    parser.add_argument("--label-policy", type=str, default="ratio", choices=["ratio", "absolute", "center"])
    parser.add_argument("--min-overlap-frames", type=int, default=15)
    parser.add_argument(
        "--pose-tensor-path",
        type=Path,
        default=None,
        help="Optional path to external pose tensor .npy. If omitted, simulation mode is used.",
    )
    parser.add_argument(
        "--pose-frame-indices-path",
        type=Path,
        default=None,
        help=(
            "Optional path to pose frame indices .npy aligned 1:1 with pose tensor rows. "
            "Used by center policy to label using global frame timeline."
        ),
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=Path("data/window_datasets/match_001_windows_real.npz"),
        help="Output NPZ path for real window dataset mode.",
    )
    parser.add_argument("--max-nan-ratio", type=float, default=0.1)
    parser.add_argument("--min-mean-confidence", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    intervals_df = load_intervals(args.intervals_csv)
    if args.pose_tensor_path is not None:
        pose_tensor = np.load(args.pose_tensor_path).astype(np.float32)
    else:
        pose_tensor = simulate_pose_sequence(num_frames=args.num_frames, feature_dim=args.feature_dim)

    pose_frame_indices = None
    if args.pose_frame_indices_path is not None:
        pose_frame_indices = np.load(args.pose_frame_indices_path).astype(np.int64)

    x_windows, y_labels = build_sliding_windows(
        pose_tensor=pose_tensor,
        intervals_df=intervals_df,
        window_size=args.window_size,
        stride=args.stride,
        overlap_threshold=args.overlap_threshold,
        label_policy=args.label_policy,
        min_overlap_frames=args.min_overlap_frames,
        pose_frame_indices=pose_frame_indices,
    )

    print(f"X_windows shape: {x_windows.shape}")
    print(f"y_labels shape: {y_labels.shape}")
    print_dataset_statistics(y_labels)

    if args.pose_tensor_path is not None:
        x_kept, y_kept, nan_ratio_all, mean_conf_all = apply_quality_gate(
            x_windows=x_windows,
            y_labels=y_labels,
            max_nan_ratio=args.max_nan_ratio,
            min_mean_confidence=args.min_mean_confidence,
        )

        kept_mask = (nan_ratio_all <= args.max_nan_ratio) & (mean_conf_all >= args.min_mean_confidence)
        nan_ratio_kept = nan_ratio_all[kept_mask]
        mean_conf_kept = mean_conf_all[kept_mask]

        stats = summarize_window_dataset(y_kept, nan_ratio_kept)
        save_window_dataset_npz(
            output_path=args.output_npz,
            x_windows=x_kept,
            y_labels=y_kept,
            nan_ratio_per_window=nan_ratio_kept,
            mean_conf_per_window=mean_conf_kept,
            stats=stats,
        )

        print("\nQuality gate summary")
        print(f"  total_windows_before_gate: {x_windows.shape[0]}")
        print(f"  total_windows_after_gate: {x_kept.shape[0]}")
        print(f"  rejected_windows: {x_windows.shape[0] - x_kept.shape[0]}")
        print("\nDataset statistics (post-gate)")
        print(f"  num_windows: {stats['num_windows']}")
        print(f"  class_distribution: {stats['class_distribution']}")
        print(f"  mean_nan_ratio_per_window: {stats['mean_nan_ratio_per_window']:.6f}")
        print(f"\nSaved: {args.output_npz}")


if __name__ == "__main__":
    main()
