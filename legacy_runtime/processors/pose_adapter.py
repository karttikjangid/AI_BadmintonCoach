"""PoseAdapter — keypoint extraction and outlier rejection.

Extracts right-arm keypoints (shoulder, elbow, wrist) from YOLO pose output
and filters out abrupt tracking jumps to maintain person identity across frames.
"""

from typing import Any, cast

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


class PoseAdapter:
    """Stateful adapter: raw YOLO pose → right-arm keypoints with stable tracking."""

    def __init__(self, *, debug: bool = False) -> None:
        self.debug = debug
        self._prev_pose: dict[str, dict] = {}
        self._prev_shoulder_xy: tuple[float, float] | None = None

    def reset(self) -> None:
        """Clear tracking state (call when tracking quality is insufficient)."""
        self._prev_pose = {}
        self._prev_shoulder_xy = None

    def extract_right_arm(self, pose_source: Any) -> dict:
        """Extract right shoulder, elbow, wrist from SDK pose output.

        Expected SDK format (YOLOPoseProcessor):
            {
              "persons": [
                 {
                   "person_id": int,
                   "keypoints": [[x, y, conf], ...],
                   "confidence": float
                 },
                 ...
              ]
            }

        Returns:
            Dict with keypoint names -> {x, y, conf} or empty dict.
        """
        candidates: list[dict[str, dict]] = []

        # SDK payload path
        if isinstance(pose_source, dict) and "persons" in pose_source:
            for person in pose_source.get("persons", []):
                kpts = person.get("keypoints", [])
                arm_data = _candidate_from_keypoints(kpts)
                if arm_data:
                    candidates.append(arm_data)

        # Backward-compatible fallback path (used by some local tests)
        elif hasattr(pose_source, "keypoints"):
            source_obj = cast(Any, pose_source)
            keypoints = source_obj.keypoints
            if keypoints is None:
                return {}
            if keypoints.data is not None and len(keypoints.data) > 0:
                for person_idx in range(len(keypoints.data)):
                    kpts = keypoints.data[person_idx].cpu().numpy()
                    arm_data = _candidate_from_keypoints(kpts)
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

    def reject_outlier_jumps(self, raw_pose: dict) -> dict:
        """Reject abrupt per-keypoint jumps that likely come from ID switches/noise.

        Raw acquisition remains pure in extract_right_arm(); this method performs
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

        # Update tracking state only from accepted points
        if filtered:
            self._prev_pose = {k: v.copy() for k, v in filtered.items()}
            shoulder = filtered.get("right_shoulder")
            if shoulder:
                self._prev_shoulder_xy = (shoulder["x"], shoulder["y"])

        return filtered


def _candidate_from_keypoints(kpts: Any) -> dict[str, dict]:
    """Build right-arm candidate dict from a single person's keypoints array."""
    arm_data: dict[str, dict] = {}
    for name, idx in KEYPOINT_MAP.items():
        if idx < len(kpts):
            x, y, conf = kpts[idx]
            if float(conf) >= MIN_KEYPOINT_CONF:
                arm_data[name] = {
                    "x": round(float(x), 1),
                    "y": round(float(y), 1),
                    "conf": round(float(conf), 3),
                }
    return arm_data
