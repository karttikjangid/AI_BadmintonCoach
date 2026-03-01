"""
main.py — Phase 1: Local Webcam Pose Extraction

Opens webcam, runs MotionAnalyzerProcessor per frame,
displays annotated video, prints right-arm keypoints.

Usage: cd backend && uv run python main.py
Press 'q' to quit.
"""

import argparse
import os

# Configure Qt/OpenCV GUI environment before importing cv2.
# Some OpenCV wheels expect an internal qt/fonts directory that may not exist.
DEFAULT_QT_FONTDIR = "/usr/share/fonts/truetype/dejavu"
if os.path.isdir(DEFAULT_QT_FONTDIR):
    os.environ.setdefault("QT_QPA_FONTDIR", DEFAULT_QT_FONTDIR)
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

import cv2
from processors.motion_analyzer import MotionAnalyzerProcessor


def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose pose/kinematics terminal output.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable terminal diagnostics (overrides default verbose mode).",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    debug_enabled = True
    if args.quiet:
        debug_enabled = False
    if args.debug:
        debug_enabled = True

    processor = MotionAnalyzerProcessor(
        model_path="yolov8n-pose.pt",
        device="cpu",
        conf_threshold=0.5,
        debug=debug_enabled,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check /dev/video*")
        return

    if debug_enabled:
        print("Webcam opened in DEBUG mode. Press 'q' to quit.")
    else:
        print("Webcam opened in QUIET mode. Press 'q' to quit.")

    window_name = "Badminton Coach - Pose"

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame.")
                break

            annotated, data = processor.process_frame(frame)

            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # q or ESC
                break

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                # Some backends may not support window property query consistently
                pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Clean exit.")


if __name__ == "__main__":
    main()
