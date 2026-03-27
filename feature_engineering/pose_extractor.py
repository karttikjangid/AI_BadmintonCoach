"""Stage-2 minimal pose extraction probe (array-first contract).

This probe intentionally processes only the first N frames of one video to
validate Stage-2 data contracts before implementing full-video extraction.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from ultralytics import YOLO

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # pragma: no cover
    _tqdm = None


def tqdm_progress(iterable: Iterable[Any], **kwargs: Any) -> Iterable[Any]:
    if _tqdm is None:
        return iterable
    return _tqdm(iterable, **kwargs)

COCO_17_KEYPOINTS = 17
FEATURES_PER_KEYPOINT = 3  # x, y, confidence
POSE_VECTOR_SIZE = COCO_17_KEYPOINTS * FEATURES_PER_KEYPOINT  # 51

# COCO-17 skeleton pairs for visualization.
SKELETON_EDGES = [
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
]


def _default_model_path() -> Path:
    candidates = [
        Path("backend/yolo26n-pose.pt"),
        Path("backend/yolov8n-pose.pt"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("No local pose model found in backend/ (expected yolo26n-pose.pt or yolov8n-pose.pt)")


def _select_dominant_person(confidences: np.ndarray) -> int | None:
    """Return dominant person index using highest mean keypoint confidence."""
    if confidences.ndim != 2 or confidences.size == 0:
        return None

    means = np.nanmean(confidences, axis=1)
    if not np.isfinite(means).any():
        return None
    return int(np.nanargmax(means))


def _draw_pose_overlay(frame: np.ndarray, keypoints_xyc: np.ndarray) -> np.ndarray:
    """Draw skeleton and keypoints for a single dominant person."""
    canvas = frame.copy()

    for start_idx, end_idx in SKELETON_EDGES:
        x1, y1, c1 = keypoints_xyc[start_idx]
        x2, y2, c2 = keypoints_xyc[end_idx]
        if np.isnan([x1, y1, c1, x2, y2, c2]).any():
            continue
        if c1 <= 0.0 or c2 <= 0.0:
            continue
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        cv2.line(canvas, p1, p2, (0, 255, 0), 2, lineType=cv2.LINE_AA)

    for x, y, c in keypoints_xyc:
        if np.isnan([x, y, c]).any() or c <= 0.0:
            continue
        center = (int(round(x)), int(round(y)))
        cv2.circle(canvas, center, 3, (0, 200, 255), -1, lineType=cv2.LINE_AA)

    return canvas


def _to_numpy(value: object) -> np.ndarray | None:
    """Convert tensor-like keypoint outputs to numpy arrays safely."""
    if value is None:
        return None

    cpu_fn = getattr(value, "cpu", None)
    if callable(cpu_fn):
        cpu_value = cpu_fn()
        numpy_fn = getattr(cpu_value, "numpy", None)
        if callable(numpy_fn):
            return np.asarray(numpy_fn())
        if isinstance(cpu_value, np.ndarray):
            return cpu_value
        return np.asarray(cpu_value)

    if isinstance(value, np.ndarray):
        return value

    return np.asarray(value)


def _first_smash_center_frame(supervision_csv: Path) -> tuple[int, str]:
    """Resolve the first smash frame from supervision CSV.

    Supports two schemas:
    - frame-based: columns include frame_num and label/type
    - interval-based: columns include start_frame/end_frame and label
    """
    with supervision_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])

        has_frame_num = "frame_num" in fieldnames
        has_interval = "start_frame" in fieldnames and "end_frame" in fieldnames

        if not (has_frame_num or has_interval):
            raise ValueError(
                "Supervision CSV must contain either frame_num or start_frame/end_frame columns"
            )

        for row in reader:
            row_text = " ".join(str(v) for v in row.values()).lower()
            if "smash" not in row_text:
                continue

            if has_frame_num and row.get("frame_num") not in (None, ""):
                frame_num = int(float(str(row["frame_num"])))
                return frame_num, "frame_num"

            if has_interval:
                start_frame = int(float(str(row["start_frame"])))
                end_frame = int(float(str(row["end_frame"])))
                center = (start_frame + end_frame) // 2
                return center, "interval_center"

    raise ValueError("No smash row found in supervision CSV")


def _centered_indices(center_frame: int, count: int, max_frame_index: int) -> list[int]:
    """Return `count` frame indices centered around center_frame and clipped to valid range."""
    left = count // 2
    right = count - left - 1
    start = center_frame - left
    end = center_frame + right

    if start < 0:
        end += -start
        start = 0
    if end > max_frame_index:
        shift = end - max_frame_index
        start = max(0, start - shift)
        end = max_frame_index

    indices = list(range(start, end + 1))
    if len(indices) > count:
        indices = indices[:count]
    return indices


def _load_intervals(supervision_csv: Path) -> list[tuple[int, int]]:
    """Load [start_frame, end_frame] intervals from supervision CSV."""
    intervals: list[tuple[int, int]] = []
    with supervision_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        if "start_frame" not in fieldnames or "end_frame" not in fieldnames:
            raise ValueError("Supervision CSV must contain start_frame and end_frame columns")

        for row in reader:
            if row.get("start_frame") in (None, "") or row.get("end_frame") in (None, ""):
                continue
            start = int(float(str(row["start_frame"])))
            end = int(float(str(row["end_frame"])))
            if end < start:
                start, end = end, start
            intervals.append((start, end))

    if not intervals:
        raise ValueError("No valid supervision intervals were found")
    return intervals


def _expand_and_merge_intervals(
    intervals: list[tuple[int, int]],
    padding: int,
    max_frame_index: int,
) -> list[tuple[int, int]]:
    """Expand intervals by padding, clip to range, and merge overlaps/adjacent spans."""
    expanded: list[tuple[int, int]] = []
    for start, end in intervals:
        new_start = max(0, start - padding)
        new_end = min(max_frame_index, end + padding)
        if new_start <= new_end:
            expanded.append((new_start, new_end))

    if not expanded:
        return []

    expanded.sort(key=lambda item: item[0])
    merged: list[tuple[int, int]] = [expanded[0]]
    for start, end in expanded[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + 1:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))

    return merged


def _iter_interval_indices(intervals: list[tuple[int, int]]) -> list[int]:
    """Expand merged intervals into sorted unique frame indices."""
    indices: list[int] = []
    for start, end in intervals:
        indices.extend(range(start, end + 1))
    return indices


def run_stroke_probe(
    video_path: Path,
    model_path: Path,
    supervision_csv: Path,
    output_dir: Path,
    frame_count: int = 10,
    conf_threshold: float = 0.25,
    device: str = "cpu",
) -> dict:
    """Probe pose detection around first smash timestamp and save overlays."""
    if frame_count <= 0:
        raise ValueError("frame_count must be > 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video reported zero total frames")

    center_frame, source = _first_smash_center_frame(supervision_csv)
    indices = _centered_indices(
        center_frame=center_frame,
        count=frame_count,
        max_frame_index=total_frames - 1,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(model_path))

    per_frame: list[dict] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            per_frame.append(
                {
                    "frame_index": idx,
                    "number_of_detections": 0,
                    "mean_keypoint_confidence": float("nan"),
                    "read_ok": False,
                }
            )
            continue

        result = model.predict(
            source=frame,
            conf=conf_threshold,
            verbose=False,
            device=device,
        )[0]

        detections = 0
        mean_conf = float("nan")
        dominant_xyc: np.ndarray | None = None

        if result.keypoints is not None and result.keypoints.data is not None:
            xy = _to_numpy(result.keypoints.xy)
            conf = _to_numpy(result.keypoints.conf)

            if xy is not None and conf is not None and len(xy) > 0 and len(conf) > 0:
                detections = int(len(xy))
                mean_conf = float(np.nanmean(conf))
                dominant_idx = _select_dominant_person(conf)
                if dominant_idx is not None:
                    dominant_xyc = np.concatenate(
                        [xy[dominant_idx], conf[dominant_idx][:, None]],
                        axis=1,
                    ).astype(np.float32)

        out_frame = _draw_pose_overlay(frame, dominant_xyc) if dominant_xyc is not None else frame
        out_path = output_dir / f"frame_{idx:05d}.jpg"
        cv2.imwrite(str(out_path), out_frame)

        per_frame.append(
            {
                "frame_index": idx,
                "number_of_detections": detections,
                "mean_keypoint_confidence": mean_conf,
                "read_ok": True,
            }
        )

    cap.release()

    detected_frames = sum(1 for item in per_frame if item["number_of_detections"] > 0)
    return {
        "video_id": video_path.stem,
        "smash_frame": center_frame,
        "smash_frame_source": source,
        "sampled_indices": indices,
        "detected_frames": detected_frames,
        "sampled_frames": len(indices),
        "per_frame": per_frame,
        "model_name": model_path.name,
    }


def run_pose_probe(
    video_path: Path,
    model_path: Path,
    output_npy: Path,
    output_meta: Path,
    debug_dir: Path,
    max_frames: int = 120,
    conf_threshold: float = 0.25,
    device: str = "cpu",
) -> dict:
    """Run Stage-2 probe and write required artifacts."""
    if max_frames <= 0:
        raise ValueError("max_frames must be > 0")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    model = YOLO(str(model_path))

    output_npy.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    debug_dir.mkdir(parents=True, exist_ok=True)

    debug_targets = set(np.linspace(0, max_frames - 1, num=10, dtype=int).tolist())

    rows: list[np.ndarray] = []
    debug_frames: dict[int, np.ndarray] = {}
    missing_detections = 0

    frame_idx = 0
    while frame_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        result = model.predict(
            source=frame,
            conf=conf_threshold,
            verbose=False,
            device=device,
        )[0]

        row = np.full((POSE_VECTOR_SIZE,), np.nan, dtype=np.float32)
        dominant_xyc: np.ndarray | None = None

        if result.keypoints is not None and result.keypoints.data is not None:
            xy = _to_numpy(result.keypoints.xy)
            conf = _to_numpy(result.keypoints.conf)

            if xy is not None and conf is not None and len(xy) > 0 and len(conf) > 0:
                person_idx = _select_dominant_person(conf)
                if person_idx is not None:
                    dominant_xyc = np.concatenate(
                        [xy[person_idx], conf[person_idx][:, None]],
                        axis=1,
                    ).astype(np.float32)
                    row = dominant_xyc.reshape(POSE_VECTOR_SIZE)

        if np.isnan(row).all():
            missing_detections += 1

        rows.append(row)

        if frame_idx in debug_targets:
            if dominant_xyc is not None:
                debug_frames[frame_idx] = _draw_pose_overlay(frame, dominant_xyc)
            else:
                debug_frames[frame_idx] = frame.copy()

        frame_idx += 1

    cap.release()

    pose_tensor = np.vstack(rows).astype(np.float32) if rows else np.empty((0, POSE_VECTOR_SIZE), dtype=np.float32)
    np.save(output_npy, pose_tensor)

    meta = {
        "video_id": video_path.stem,
        "fps": fps,
        "frame_count": int(pose_tensor.shape[0]),
        "model_name": model_path.name,
    }
    output_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Ensure exactly 10 files for the probe when enough frames were processed.
    for idx in sorted(debug_targets):
        if idx not in debug_frames:
            continue
        out_path = debug_dir / f"frame_{idx:04d}.jpg"
        cv2.imwrite(str(out_path), debug_frames[idx])

    return {
        "tensor_shape": tuple(int(v) for v in pose_tensor.shape),
        "tensor_dtype": str(pose_tensor.dtype),
        "missing_detection_frames": missing_detections,
        "processed_frames": int(pose_tensor.shape[0]),
        "fps": fps,
        "model_name": model_path.name,
    }


def run_supervision_partial_extraction(
    video_path: Path,
    model_path: Path,
    supervision_csv: Path,
    output_npy: Path,
    output_meta: Path,
    frame_indices_output_npy: Path | None = None,
    interval_padding: int = 50,
    conf_threshold: float = 0.25,
    device: str = "cpu",
) -> dict:
    """Extract dominant-player pose vectors only for supervision-guided frame regions."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0.0:
        fps = 30.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError("Video reported zero total frames")

    base_intervals = _load_intervals(supervision_csv)
    merged_intervals = _expand_and_merge_intervals(
        intervals=base_intervals,
        padding=interval_padding,
        max_frame_index=total_frames - 1,
    )
    frame_indices = _iter_interval_indices(merged_intervals)

    output_npy.parent.mkdir(parents=True, exist_ok=True)
    output_meta.parent.mkdir(parents=True, exist_ok=True)
    if frame_indices_output_npy is None:
        frame_indices_output_npy = output_npy.parent / "pose_frame_indices.npy"
    frame_indices_output_npy.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(model_path))
    rows: list[np.ndarray] = []
    detected_frames = 0
    dominant_conf_means: list[float] = []

    start_time = time.perf_counter()
    for idx in tqdm_progress(frame_indices, desc="Extracting supervision-guided pose", unit="frame"):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()

        row = np.full((POSE_VECTOR_SIZE,), np.nan, dtype=np.float32)
        if ok:
            result = model.predict(
                source=frame,
                conf=conf_threshold,
                verbose=False,
                device=device,
            )[0]

            if result.keypoints is not None and result.keypoints.data is not None:
                xy = _to_numpy(result.keypoints.xy)
                conf = _to_numpy(result.keypoints.conf)

                if xy is not None and conf is not None and len(xy) > 0 and len(conf) > 0:
                    person_idx = _select_dominant_person(conf)
                    if person_idx is not None:
                        dominant_xyc = np.concatenate(
                            [xy[person_idx], conf[person_idx][:, None]],
                            axis=1,
                        ).astype(np.float32)
                        row = dominant_xyc.reshape(POSE_VECTOR_SIZE)
                        detected_frames += 1
                        dominant_conf_means.append(float(np.nanmean(conf[person_idx])))

        rows.append(row)

    runtime_seconds = time.perf_counter() - start_time
    cap.release()

    pose_tensor = np.vstack(rows).astype(np.float32) if rows else np.empty((0, POSE_VECTOR_SIZE), dtype=np.float32)
    np.save(output_npy, pose_tensor)
    pose_frame_indices = np.asarray(frame_indices, dtype=np.int32)
    np.save(frame_indices_output_npy, pose_frame_indices)

    total_processed = int(pose_tensor.shape[0])
    detection_ratio = float(detected_frames / total_processed) if total_processed > 0 else 0.0
    mean_confidence = float(np.nanmean(dominant_conf_means)) if dominant_conf_means else float("nan")

    meta = {
        "video_id": video_path.stem,
        "fps": fps,
        "model_name": model_path.name,
        "interval_padding_frames": int(interval_padding),
        "num_source_intervals": len(base_intervals),
        "num_merged_intervals": len(merged_intervals),
        "total_frames_processed": total_processed,
        "frame_indices_count": int(pose_frame_indices.shape[0]),
        "detection_ratio": detection_ratio,
        "mean_confidence": mean_confidence,
        "extraction_runtime_seconds": runtime_seconds,
        "frame_indices_path": str(frame_indices_output_npy),
    }
    output_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "tensor_shape": tuple(int(v) for v in pose_tensor.shape),
        "tensor_dtype": str(pose_tensor.dtype),
        "total_frames_processed": total_processed,
        "frame_indices_count": int(pose_frame_indices.shape[0]),
        "detected_frames": detected_frames,
        "detection_ratio": detection_ratio,
        "mean_confidence": mean_confidence,
        "extraction_runtime_seconds": runtime_seconds,
        "num_source_intervals": len(base_intervals),
        "num_merged_intervals": len(merged_intervals),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Stage-2 minimal pose extraction probe.")
    parser.add_argument(
        "--mode",
        type=str,
        default="intro_probe",
        choices=["intro_probe", "stroke_probe", "supervision_partial"],
        help=(
            "intro_probe: first-N frame contract probe; "
            "stroke_probe: supervision-centered probe; "
            "supervision_partial: expanded-interval partial extraction"
        ),
    )
    parser.add_argument("--video-path", type=Path, default=Path("data/videos/match_001.mp4"))
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-npy", type=Path, default=Path("data/pose_samples/match_001_probe.npy"))
    parser.add_argument(
        "--output-meta",
        type=Path,
        default=Path("data/pose_samples/match_001_probe_meta.json"),
    )
    parser.add_argument("--debug-dir", type=Path, default=Path("data/pose_samples/debug_frames"))
    parser.add_argument(
        "--supervision-csv",
        type=Path,
        default=Path("data/processed/stroke_intervals_match1.csv"),
    )
    parser.add_argument(
        "--stroke-debug-dir",
        type=Path,
        default=Path("data/pose_samples/stroke_probe_frames"),
    )
    parser.add_argument("--stroke-frame-count", type=int, default=10)
    parser.add_argument(
        "--partial-output-npy",
        type=Path,
        default=Path("data/pose_segments/match_001_pose_partial.npy"),
    )
    parser.add_argument(
        "--partial-output-meta",
        type=Path,
        default=Path("data/pose_segments/match_001_pose_partial_meta.json"),
    )
    parser.add_argument(
        "--partial-frame-indices-output",
        type=Path,
        default=Path("data/pose_segments/pose_frame_indices.npy"),
    )
    parser.add_argument("--interval-padding", type=int, default=50)
    parser.add_argument("--max-frames", type=int, default=120)
    parser.add_argument("--conf-threshold", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="cpu")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    model_path = args.model_path or _default_model_path()

    if args.mode == "stroke_probe":
        report = run_stroke_probe(
            video_path=args.video_path,
            model_path=model_path,
            supervision_csv=args.supervision_csv,
            output_dir=args.stroke_debug_dir,
            frame_count=args.stroke_frame_count,
            conf_threshold=args.conf_threshold,
            device=args.device,
        )

        print("Stage-2 stroke probe complete")
        print(f"  video_id: {report['video_id']}")
        print(f"  smash_frame: {report['smash_frame']} ({report['smash_frame_source']})")
        print(f"  sampled_indices: {report['sampled_indices']}")
        print(f"  detected_frames: {report['detected_frames']}/{report['sampled_frames']}")
        print(f"  model_name: {report['model_name']}")
        print("  per_frame_metrics:")
        for item in report["per_frame"]:
            print(
                "    frame="
                f"{item['frame_index']}, "
                f"number_of_detections={item['number_of_detections']}, "
                f"mean_keypoint_confidence={item['mean_keypoint_confidence']}"
            )
        return

    if args.mode == "supervision_partial":
        report = run_supervision_partial_extraction(
            video_path=args.video_path,
            model_path=model_path,
            supervision_csv=args.supervision_csv,
            output_npy=args.partial_output_npy,
            output_meta=args.partial_output_meta,
            frame_indices_output_npy=args.partial_frame_indices_output,
            interval_padding=args.interval_padding,
            conf_threshold=args.conf_threshold,
            device=args.device,
        )

        print("Stage-2 supervision partial extraction complete")
        print(f"  tensor_shape: {report['tensor_shape']}")
        print(f"  tensor_dtype: {report['tensor_dtype']}")
        print(f"  total_frames_processed: {report['total_frames_processed']}")
        print(f"  frame_indices_count: {report['frame_indices_count']}")
        print(f"  detected_frames: {report['detected_frames']}")
        print(f"  detection_ratio: {report['detection_ratio']:.6f}")
        print(f"  mean_confidence: {report['mean_confidence']}")
        print(f"  extraction_runtime_seconds: {report['extraction_runtime_seconds']:.3f}")
        print(f"  num_source_intervals: {report['num_source_intervals']}")
        print(f"  num_merged_intervals: {report['num_merged_intervals']}")
        return

    report = run_pose_probe(
        video_path=args.video_path,
        model_path=model_path,
        output_npy=args.output_npy,
        output_meta=args.output_meta,
        debug_dir=args.debug_dir,
        max_frames=args.max_frames,
        conf_threshold=args.conf_threshold,
        device=args.device,
    )

    print("Stage-2 probe complete")
    print(f"  tensor_shape: {report['tensor_shape']}")
    print(f"  tensor_dtype: {report['tensor_dtype']}")
    print(f"  processed_frames: {report['processed_frames']}")
    print(f"  missing_detection_frames: {report['missing_detection_frames']}")
    print(f"  fps: {report['fps']:.3f}")
    print(f"  model_name: {report['model_name']}")


if __name__ == "__main__":
    main()
