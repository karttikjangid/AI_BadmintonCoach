"""
main.py — Phase 7: Stream Edge + Local Webcam (--local) Mode

Stream mode (default): joins a Stream WebRTC call and processes live video
  via the SDK pipeline: Edge → Agent → MotionAnalyzerProcessor → Gemini.
  Requires STREAM_API_KEY, STREAM_API_SECRET, STREAM_CALL_ID in environment.

Local mode (--local flag): opens webcam directly, no Stream connection.
  Suitable for offline testing and development.

Usage:
  cd backend && uv run python main.py              # Stream mode
  cd backend && uv run python main.py --local      # Webcam fallback
  cd backend && uv run python main.py --local --debug
"""

import argparse
import asyncio
import os
from pathlib import Path

# ── Load .env FIRST — uv never does this automatically ────────────────────
# Use __file__ so the path is correct regardless of working directory.
from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)

# Configure Qt/OpenCV GUI environment before importing cv2.
# Some OpenCV wheels expect an internal qt/fonts directory that may not exist.
DEFAULT_QT_FONTDIR = "/usr/share/fonts/truetype/dejavu"
if os.path.isdir(DEFAULT_QT_FONTDIR):
    os.environ.setdefault("QT_QPA_FONTDIR", DEFAULT_QT_FONTDIR)
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

from vision_agents.core import Agent
from vision_agents.core.edge import EdgeTransport
from vision_agents.core.edge.types import User
from vision_agents.core.llm.llm import LLM, LLMResponseEvent

from processors.motion_analyzer import MotionAnalyzerProcessor
from processors.events import StrikeCompletedEvent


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
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force local webcam mode even when STREAM_CALL_ID is set.",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    debug_enabled = True
    if args.quiet:
        debug_enabled = False
    if args.debug:
        debug_enabled = True

    asyncio.run(_run(debug_enabled, local_mode=args.local))


async def _run(debug_enabled: bool, local_mode: bool = False) -> None:

    processor = MotionAnalyzerProcessor(
        model_path="yolo26n-pose.pt",
        device="cpu",
        conf_threshold=0.5,
        debug=debug_enabled,
    )

    # LLM setup: Gemini when API key present, noop fallback otherwise.
    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_api_key:
        try:
            from vision_agents.plugins.gemini import LLM as GeminiLLM
            _coaching_instructions = ""
            _instructions_path = os.path.join(os.path.dirname(__file__), "coaching_agent.md")
            if os.path.isfile(_instructions_path):
                with open(_instructions_path, encoding="utf-8") as _f:
                    _coaching_instructions = _f.read()
            active_llm: LLM = GeminiLLM(
                model="gemini-2.0-flash",
                api_key=gemini_api_key,
            )
            agent_instructions = _coaching_instructions or "Badminton coaching agent."
            print("[main] Gemini LLM active — coaching feedback enabled.")
        except Exception as exc:  # pragma: no cover
            print(f"[main] Gemini LLM unavailable ({exc}); falling back to noop.")
            active_llm = LocalNoopLLM()
            agent_instructions = "Video-only local mode. No LLM."
    else:
        active_llm = LocalNoopLLM()
        agent_instructions = "Video-only local mode. No LLM."
        if debug_enabled:
            print("[main] No GEMINI_API_KEY — coaching feedback disabled.")

    # Phase 7: choose Stream Edge or local webcam mode.
    stream_call_id = os.environ.get("STREAM_CALL_ID", "").strip()
    stream_api_key = os.environ.get("STREAM_API_KEY", "").strip()
    stream_api_secret = os.environ.get("STREAM_API_SECRET", "").strip()
    use_stream = (
        not local_mode
        and bool(stream_call_id)
        and bool(stream_api_key)
        and bool(stream_api_secret)
    )

    if use_stream:
        from vision_agents.plugins.getstream import Edge as StreamEdge
        active_edge = StreamEdge()
        agent_user_id = "badminton-coach"
    else:
        active_edge = LocalNoopEdge()
        agent_user_id = "badminton-local-agent"

    # Agent.__init__ calls processor.attach_agent(agent) — registers coaching tool + event sub.
    agent = Agent(
        edge=active_edge,
        llm=active_llm,
        agent_user=User(id=agent_user_id, name="Badminton AI Coach"),
        processors=[processor],
        instructions=agent_instructions,
    )

    if use_stream:
        call_type = os.environ.get("STREAM_CALL_TYPE", "default")
        print(f"[Agent] Connecting to Stream (call_type={call_type}, call_id={stream_call_id})...")
        try:
            # agent.create_user() calls StreamEdge.create_user() which both upserts
            # the user via the SDK AND sets StreamEdge.agent_user_id — required
            # before get_or_create_call to pass server-side auth validation.
            await agent.create_user()
            print(f"[Agent] User '{agent_user_id}' upserted.")

            call = await agent.create_call(call_type, stream_call_id)
            async with agent.join(call):
                print("[Agent] Joined. Waiting for video track from participants...")
                await agent.finish()
        finally:
            await agent.close()
            print("[Agent] Call ended. Clean exit.")
    else:
        if debug_enabled:
            print("[main] Local webcam mode.")
        try:
            await asyncio.to_thread(processor.run_local_mode, 0)
        finally:
            await agent.close()
            print("Clean exit.")


if __name__ == "__main__":
    main()
