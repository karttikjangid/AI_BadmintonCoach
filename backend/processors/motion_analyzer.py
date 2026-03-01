"""MotionAnalyzerProcessor -- Phase 3: Pose + Smoothing + Kinematics

Composes YOLO pose model internally to:
1. Run pose inference on each frame
2. Extract right-arm keypoints (shoulder, elbow, wrist)
3. Smooth coordinates via OneEuroFilter
4. Compute joint angles and angular velocities
5. Print pipeline output to console

No FSM or classification yet.
"""

import time

import numpy as np
from ultralytics import YOLO

from processors.kinematics import KinematicsModule
from processors.one_euro_filter import OneEuroFilter

# SDK-aligned keypoint indices (mirrored camera view)
KEYPOINT_MAP = {
    "right_shoulder": 5,
    "right_elbow": 7,
    "right_wrist": 9,
}
REQUIRED_KINEMATICS_KEYPOINTS = tuple(KEYPOINT_MAP.keys())

# Minimum confidence to consider a keypoint valid
MIN_KEYPOINT_CONF = 0.5

# Stability guards (Phase 3 hardening)
MAX_TRACKING_JUMP_PX = 180.0
MAX_PERSON_SWITCH_PX = 220.0


class MotionAnalyzerProcessor:
    """
    Custom processor that composes YOLO pose detection internally.

    For MVP: extracts right-arm keypoints and prints them.
    Later: will inherit from VideoProcessorPublisher for SDK integration.
    """

    def __init__(
        self,
        model_path: str = "yolov8n-pose.pt",
        device: str = "cpu",
        conf_threshold: float = 0.5,
        debug: bool = False,
    ):
        self.conf_threshold = conf_threshold
        self.debug = debug
        self.model = YOLO(model_path)
        self.model.to(device)

        # 6 filter instances: x,y for each of 3 keypoints
        self._filters: dict[str, dict[str, OneEuroFilter]] = {}
        for name in KEYPOINT_MAP:
            self._filters[name] = {
                "x": OneEuroFilter(min_cutoff=1.0, beta=0.007),
                "y": OneEuroFilter(min_cutoff=1.0, beta=0.007),
            }

        # Kinematics: angles + angular velocities (Phase 3)
        self._kinematics = KinematicsModule()

        # Tracking state to keep person identity stable frame-to-frame
        self._prev_pose: dict[str, dict] = {}
        self._prev_shoulder_xy: tuple[float, float] | None = None

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run pose detection on a single frame.

        Args:
            frame: BGR numpy array from cv2.VideoCapture

        Returns:
            (annotated_frame, pose_data) where pose_data contains
            right-arm keypoints if a person is detected.
        """
        # One timestamp per frame -- shared across all filters (context.md #2)
        now = time.perf_counter()

        results = self.model(
            frame,
            verbose=False,
            conf=self.conf_threshold,
        )

        if not results:
            return frame, {}

        result = results[0]
        annotated_frame = result.plot()

        # Acquisition: pure raw data (context.md #1)
        raw_pose = self._extract_right_arm(result)
        raw_pose = self._reject_outlier_jumps(raw_pose)

        # If tracking is mostly lost, reset temporal modules to avoid stale-state artifacts
        if len(raw_pose) < 2:
            self._reset_temporal_state()

        # Signal processing: smoothing applied separately
        smoothed_pose = self._apply_smoothing(raw_pose, now)

        # Geometry: angles + angular velocities (context.md #8)
        kinematics = self._kinematics.compute(smoothed_pose, now)

        if self.debug:
            if raw_pose:
                self._print_keypoints(raw_pose, smoothed_pose)
            if kinematics:
                self._print_kinematics(kinematics)
            elif smoothed_pose:
                missing = [
                    name
                    for name in REQUIRED_KINEMATICS_KEYPOINTS
                    if name not in smoothed_pose
                ]
                print(f"  Kinematics: waiting for keypoints={missing}")

        return annotated_frame, {
            "smoothed_pose": smoothed_pose,
            "kinematics": kinematics,
        }

    def _reset_temporal_state(self) -> None:
        """Reset filters + kinematics when tracking quality is insufficient."""
        for per_joint in self._filters.values():
            per_joint["x"].reset()
            per_joint["y"].reset()
        self._kinematics.reset()
        self._prev_pose = {}
        self._prev_shoulder_xy = None

    def _extract_right_arm(self, result) -> dict:
        """
        Extract right shoulder, elbow, wrist from YOLO result.

        Returns:
            Dict with keypoint names -> [x, y, conf] or empty dict.
        """
        if result.keypoints is None:
            return {}

        keypoints = result.keypoints
        if keypoints.data is None or len(keypoints.data) == 0:
            return {}

        # Build candidate arm data for each detected person
        candidates = []
        for person_idx in range(len(keypoints.data)):
            kpts = keypoints.data[person_idx].cpu().numpy()
            arm_data = {}
            for name, idx in KEYPOINT_MAP.items():
                if idx < len(kpts):
                    x, y, conf = kpts[idx]
                    if conf >= MIN_KEYPOINT_CONF:
                        arm_data[name] = {
                            "x": round(float(x), 1),
                            "y": round(float(y), 1),
                            "conf": round(float(conf), 3),
                        }
            if arm_data:
                candidates.append(arm_data)

        if not candidates:
            return {}

        # Keep person identity stable using shoulder proximity when available
        if self._prev_shoulder_xy is not None:
            px, py = self._prev_shoulder_xy
            best_candidate = None
            best_dist = float("inf")
            for candidate in candidates:
                shoulder = candidate.get("right_shoulder")
                if shoulder is None:
                    continue
                dx = shoulder["x"] - px
                dy = shoulder["y"] - py
                dist = (dx * dx + dy * dy) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_candidate = candidate

            if best_candidate is not None and best_dist <= MAX_PERSON_SWITCH_PX:
                return best_candidate

        # Fallback: choose candidate with highest average confidence
        def score(candidate: dict) -> float:
            return sum(pt["conf"] for pt in candidate.values()) / len(candidate)

        return max(candidates, key=score)

    def _reject_outlier_jumps(self, raw_pose: dict) -> dict:
        """
        Reject abrupt per-keypoint jumps that likely come from ID switches/noise.

        Raw acquisition remains pure in _extract_right_arm(); this method performs
        deterministic validation before smoothing.
        """
        if not raw_pose:
            return {}

        if not self._prev_pose:
            self._prev_pose = {k: v.copy() for k, v in raw_pose.items()}
            shoulder = raw_pose.get("right_shoulder")
            if shoulder:
                self._prev_shoulder_xy = (shoulder["x"], shoulder["y"])
            return raw_pose

        filtered = {}
        for name, coords in raw_pose.items():
            prev = self._prev_pose.get(name)
            if prev is None:
                filtered[name] = coords
                continue

            dx = coords["x"] - prev["x"]
            dy = coords["y"] - prev["y"]
            dist = (dx * dx + dy * dy) ** 0.5

            if dist <= MAX_TRACKING_JUMP_PX:
                filtered[name] = coords
            elif self.debug:
                print(
                    f"  Reject outlier: {name} jump={dist:.1f}px > {MAX_TRACKING_JUMP_PX:.1f}px"
                )

        # Update tracking state only from accepted points
        if filtered:
            self._prev_pose = {k: v.copy() for k, v in filtered.items()}
            shoulder = filtered.get("right_shoulder")
            if shoulder:
                self._prev_shoulder_xy = (shoulder["x"], shoulder["y"])

        return filtered

    def _apply_smoothing(self, raw_pose: dict, timestamp: float) -> dict:
        """
        Apply OneEuroFilter to raw keypoint coordinates.

        Args:
            raw_pose: Output from _extract_right_arm() -- raw coords only.
            timestamp: Shared per-frame timestamp (context.md #2).

        Returns:
            Dict with same structure, but x/y replaced with smoothed values.
            Keypoints missing from raw_pose are excluded (context.md #3).
        """
        smoothed = {}
        for name, coords in raw_pose.items():
            # Only smooth if this keypoint has valid filters
            if name not in self._filters:
                continue

            fx = self._filters[name]["x"]
            fy = self._filters[name]["y"]

            smoothed[name] = {
                "x": round(fx(coords["x"], timestamp), 1),
                "y": round(fy(coords["y"], timestamp), 1),
                "conf": coords["conf"],
            }

        return smoothed

    def _print_keypoints(self, raw: dict, smoothed: dict) -> None:
        """Print raw -> smoothed keypoints to console."""
        parts = []
        for name in KEYPOINT_MAP:
            if name not in raw:
                continue
            r = raw[name]
            label = name.replace("right_", "R.").replace("_", " ").title()
            if name in smoothed:
                s = smoothed[name]
                parts.append(
                    f"{label}: ({r['x']}, {r['y']}) -> ({s['x']}, {s['y']}) [{r['conf']:.2f}]"
                )
            else:
                parts.append(f"{label}: ({r['x']}, {r['y']}) [raw] [{r['conf']:.2f}]")

        if parts:
            print(" | ".join(parts))

    @staticmethod
    def _print_kinematics(kin: dict) -> None:
        """Print angles and velocities to console."""
        print(
            f"  Angles: Shoulder={kin['shoulder_angle']:6.1f}deg"
            f"  Elbow={kin['elbow_angle']:6.1f}deg"
            f"  Wrist={kin['wrist_angle']:6.1f}deg"
            f"  |  Vel: S={kin['shoulder_velocity']:+7.1f}"
            f"  E={kin['elbow_velocity']:+7.1f}"
            f"  W={kin['wrist_velocity']:+7.1f} deg/s"
        )
