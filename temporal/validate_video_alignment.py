"""Download one match video and validate temporal alignment with ShuttleSet annotations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a match video and validate frame alignment.")
    parser.add_argument(
        "--video-path",
        type=Path,
        default=Path("data/videos/match_001.mp4"),
        help="Path to the local MP4 video file.",
    )
    parser.add_argument(
        "--set1-csv",
        type=Path,
        default=Path("dataset/ShuttleSet/VA_match_001/set1.csv"),
        help="Path to set1.csv annotation file.",
    )
    parser.add_argument(
        "--set2-csv",
        type=Path,
        default=Path("dataset/ShuttleSet/VA_match_001/set2.csv"),
        help="Path to set2.csv annotation file.",
    )
    return parser.parse_args()


def _read_max_frame(csv_path: Path) -> int:
    if not csv_path.exists():
        raise FileNotFoundError(f"Annotation CSV not found: {csv_path}")

    max_frame: int | None = None
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "frame_num" not in (reader.fieldnames or []):
            raise ValueError(f"Missing required column 'frame_num' in {csv_path}")

        for row in reader:
            raw_value = row.get("frame_num")
            if raw_value is None or str(raw_value).strip() == "":
                continue
            frame_value = int(float(raw_value))
            if max_frame is None or frame_value > max_frame:
                max_frame = frame_value

    if max_frame is None:
        raise ValueError(f"No valid frame_num values found in {csv_path}")
    return max_frame


def _video_stats(video_path: Path) -> tuple[float, int, float]:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()

    if fps <= 0:
        raise ValueError(f"Invalid fps ({fps}) from video metadata")
    if total_frames <= 0:
        raise ValueError(f"Invalid total frame count ({total_frames}) from video metadata")

    duration_seconds = total_frames / fps
    return fps, total_frames, duration_seconds


def main() -> None:
    args = _parse_args()

    fps, total_frames, duration_seconds = _video_stats(args.video_path)
    max_annotation_frame = max(_read_max_frame(args.set1_csv), _read_max_frame(args.set2_csv))

    assert max_annotation_frame < total_frames, (
        f"Temporal mismatch: max_annotation_frame={max_annotation_frame} "
        f"must be < total_frames={total_frames}"
    )

    print("VIDEO_ALIGNMENT_REPORT")
    print(f"fps: {fps:.6f}")
    print(f"total_frames: {total_frames}")
    print(f"duration_seconds: {duration_seconds:.6f}")
    print(f"max_annotation_frame: {max_annotation_frame}")


if __name__ == "__main__":
    main()
