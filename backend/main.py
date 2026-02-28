"""
main.py — Phase 1: Local Webcam Pose Extraction

Opens webcam, runs MotionAnalyzerProcessor per frame,
displays annotated video, prints right-arm keypoints.

Usage: cd backend && uv run python main.py
Press 'q' to quit.
"""

import cv2
from processors.motion_analyzer import MotionAnalyzerProcessor


def main():
    processor = MotionAnalyzerProcessor(
        model_path="yolov8n-pose.pt",
        device="cpu",
        conf_threshold=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check /dev/video*")
        return

    print("Webcam opened. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame.")
            break

        annotated, pose_data = processor.process_frame(frame)

        cv2.imshow("Badminton Coach - Pose", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Clean exit.")


if __name__ == "__main__":
    main()
