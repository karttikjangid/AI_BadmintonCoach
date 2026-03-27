from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from temporal.window_builder import (
    apply_quality_gate,
    build_sliding_windows,
    load_intervals,
    save_window_dataset_npz,
    summarize_window_dataset,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone window dataset construction from extracted pose artifacts.")
    parser.add_argument("--pose-tensor", type=Path, required=True)
    parser.add_argument("--pose-frame-indices", type=Path, required=True)
    parser.add_argument("--supervision-csv", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--stride", type=int, default=15)
    parser.add_argument("--overlap-threshold", type=float, default=0.5)
    parser.add_argument("--label-policy", type=str, default="ratio", choices=["ratio", "absolute", "center"])
    parser.add_argument("--min-overlap-frames", type=int, default=15)
    parser.add_argument("--max-nan-ratio", type=float, default=0.1)
    parser.add_argument("--min-mean-confidence", type=float, default=0.5)
    parser.add_argument("--output-npz", type=Path, default=Path("window_dataset.npz"))
    parser.add_argument("--output-stats-json", type=Path, default=Path("dataset_stats.json"))
    parser.add_argument("--debug-max-seconds", type=float, default=5.0)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    start = time.perf_counter()

    pose_tensor = np.load(args.pose_tensor).astype(np.float32)
    pose_frame_indices = np.load(args.pose_frame_indices).astype(np.int64)
    intervals_df = load_intervals(args.supervision_csv)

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

    x_kept, y_kept, nan_ratio_all, mean_conf_all = apply_quality_gate(
        x_windows=x_windows,
        y_labels=y_labels,
        max_nan_ratio=args.max_nan_ratio,
        min_mean_confidence=args.min_mean_confidence,
    )

    keep_mask = (nan_ratio_all <= args.max_nan_ratio) & (mean_conf_all >= args.min_mean_confidence)
    nan_ratio_kept = nan_ratio_all[keep_mask]
    mean_conf_kept = mean_conf_all[keep_mask]

    stats = summarize_window_dataset(y_kept, nan_ratio_kept)

    save_window_dataset_npz(
        output_path=args.output_npz,
        x_windows=x_kept,
        y_labels=y_kept,
        nan_ratio_per_window=nan_ratio_kept,
        mean_conf_per_window=mean_conf_kept,
        stats=stats,
    )

    elapsed_seconds = time.perf_counter() - start

    stats_payload = {
        "num_windows": stats["num_windows"],
        "class_distribution": stats["class_distribution"],
        "mean_nan_ratio_per_window": stats["mean_nan_ratio_per_window"],
        "build_runtime_seconds": elapsed_seconds,
        "config": {
            "window_size": args.window_size,
            "stride": args.stride,
            "overlap_threshold": args.overlap_threshold,
            "label_policy": args.label_policy,
            "min_overlap_frames": args.min_overlap_frames,
            "max_nan_ratio": args.max_nan_ratio,
            "min_mean_confidence": args.min_mean_confidence,
        },
    }

    args.output_stats_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_stats_json.write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    print("Window dataset construction complete")
    print(f"  total_windows_before_gate: {x_windows.shape[0]}")
    print(f"  total_windows_after_gate: {x_kept.shape[0]}")
    print(f"  class_distribution: {stats['class_distribution']}")
    print(f"  runtime_seconds: {elapsed_seconds:.6f}")
    if elapsed_seconds > args.debug_max_seconds:
        print(
            "  WARNING: runtime exceeds debug target "
            f"({elapsed_seconds:.3f}s > {args.debug_max_seconds:.3f}s)"
        )


if __name__ == "__main__":
    main()
