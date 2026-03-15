"""Local/offline mode stubs and helpers.

Contains the noop LLM, noop EdgeTransport, and the webcam run loop used
when Stream is not available (--local flag).
"""

from __future__ import annotations

import cv2

from vision_agents.core.edge import EdgeTransport
from vision_agents.core.edge.types import User
from vision_agents.core.llm.llm import LLM, LLMResponseEvent


class LocalNoopLLM(LLM):
    """Minimal placeholder LLM required by SDK Agent in local video-only mode."""

    async def simple_response(self, text, processors=None, participant=None):
        return LLMResponseEvent(original={"text": text}, text="")


class _LocalCall:
    def __init__(self, call_id: str):
        self.id = call_id


class LocalNoopEdge(EdgeTransport):
    """Minimal EdgeTransport stub for local SDK bootstrapping (no Stream Edge)."""

    async def create_user(self, user: User):
        return None

    async def create_call(self, call_id: str, **kwargs):
        return _LocalCall(call_id)

    def create_audio_track(self):
        raise RuntimeError("Audio track is not available in LocalNoopEdge")

    async def close(self):
        return None

    def open_demo(self, *args, **kwargs):
        return None

    async def join(self, agent, call, **kwargs):
        raise RuntimeError("LocalNoopEdge does not support join(); local mode only")

    async def publish_tracks(self, audio_track, video_track):
        return None

    async def create_conversation(self, call, user, instructions: str):
        return None

    def add_track_subscriber(self, track_id: str):
        return None

    async def send_custom_event(self, data: dict):
        return None


def run_local_mode(processor, camera_index: int = 0) -> None:
    """Webcam execution loop (no Stream Edge)."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check /dev/video*")
        return

    window_name = "Badminton Coach - Pose"
    if processor.debug:
        print("Webcam opened in DEBUG mode. Press 'q' to quit.")
    else:
        print("Webcam opened in QUIET mode. Press 'q' to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame.")
                break

            annotated, _ = processor.process_frame(frame)
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            try:
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                pass
    finally:
        cap.release()
        cv2.destroyAllWindows()
