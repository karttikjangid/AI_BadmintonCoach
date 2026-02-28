"""
MotionAnalyzerProcessor — Phase 1: Pose Extraction

Composes YOLO pose model internally to:
1. Run pose inference on each frame
2. Extract right-arm keypoints (shoulder, elbow, wrist)
3. Print coordinates to console

No filtering, angles, FSM, or classification yet.
"""

import numpy as np
from ultralytics import YOLO

# SDK-aligned keypoint indices (mirrored camera view)
KEYPOINT_MAP = {
    "right_shoulder": 5,
    "right_elbow": 7,
    "right_wrist": 9,
}

# Minimum confidence to consider a keypoint valid
MIN_KEYPOINT_CONF = 0.5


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
    ):
        self.conf_threshold = conf_threshold
        self.model = YOLO(model_path)
        self.model.to(device)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Run pose detection on a single frame.

        Args:
            frame: BGR numpy array from cv2.VideoCapture

        Returns:
            (annotated_frame, pose_data) where pose_data contains
            right-arm keypoints if a person is detected.
        """
        results = self.model(
            frame,
            verbose=False,
            conf=self.conf_threshold,
        )

        if not results:
            return frame, {}

        result = results[0]
        annotated_frame = result.plot()

        pose_data = self._extract_right_arm(result)

        if pose_data:
            self._print_keypoints(pose_data)

        return annotated_frame, pose_data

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

        # Take the first (most confident) person
        kpts = keypoints.data[0].cpu().numpy()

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

        return arm_data

    def _print_keypoints(self, pose_data: dict) -> None:
        """Print right-arm keypoints to console in a single line."""
        parts = []
        for name, coords in pose_data.items():
            label = name.replace("right_", "R.").replace("_", " ").title()
            parts.append(f"{label}: ({coords['x']}, {coords['y']}) [{coords['conf']:.2f}]")

        if parts:
            print(" | ".join(parts))
