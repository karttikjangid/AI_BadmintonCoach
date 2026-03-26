from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from feature_engineering.pose_extractor import _default_model_path, run_supervision_partial_extraction


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Standalone supervision-guided pose tensor extraction.")
    parser.add_argument("--video-path", type=Path, required=True)
    parser.add_argument("--supervision-csv", type=Path, required=True)
    parser.add_argument("--padding", type=int, required=True)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-pose-tensor", type=Path, default=Path("pose_tensor.npy"))
    parser.add_argument("--output-frame-indices", type=Path, default=Path("pose_frame_indices.npy"))
    parser.add_argument("--output-meta", type=Path, default=Path("pose_meta.json"))
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    model_path = args.model_path or _default_model_path()

    report = run_supervision_partial_extraction(
        video_path=args.video_path,
        model_path=model_path,
        supervision_csv=args.supervision_csv,
        output_npy=args.output_pose_tensor,
        output_meta=args.output_meta,
        frame_indices_output_npy=args.output_frame_indices,
        interval_padding=args.padding,
        conf_threshold=args.conf_threshold,
        device=args.device,
    )

    print("Pose extraction complete")
    print(f"  tensor_shape: {report['tensor_shape']}")
    print(f"  tensor_dtype: {report['tensor_dtype']}")
    print(f"  total_frames_processed: {report['total_frames_processed']}")
    print(f"  frame_indices_count: {report['frame_indices_count']}")
    print(f"  detected_frames: {report['detected_frames']}")
    print(f"  detection_ratio: {report['detection_ratio']:.6f}")
    print(f"  mean_confidence: {report['mean_confidence']}")
    print(f"  extraction_runtime_seconds: {report['extraction_runtime_seconds']:.3f}")


if __name__ == "__main__":
    main()
