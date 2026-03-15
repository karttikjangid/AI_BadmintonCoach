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
import logging
import os
import sys

# config must be imported before any other project module so that .env is
# loaded and Qt environment is configured before cv2 is pulled in.
import config

if not ((3, 11) <= sys.version_info[:2] < (3, 13)):
    raise RuntimeError(
        "Unsupported Python version for backend. "
        "Use Python 3.11 or 3.12 (current: "
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})."
    )

from vision_agents.core import Agent
from vision_agents.core.edge.types import User
from vision_agents.core.llm.llm import LLM

from processors.motion_analyzer import MotionAnalyzerProcessor
from local_stubs import LocalNoopLLM, LocalNoopEdge, run_local_mode

logger = logging.getLogger(__name__)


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

    config.configure_logging(debug=args.debug, quiet=args.quiet)
    asyncio.run(_run(debug_enabled, local_mode=args.local))


async def _run(debug_enabled: bool, local_mode: bool = False) -> None:

    processor = MotionAnalyzerProcessor(
        model_path=config.YOLO_MODEL_PATH,
        device=config.YOLO_DEVICE,
        conf_threshold=config.YOLO_CONF_THRESHOLD,
        debug=debug_enabled,
    )

    # LLM setup: Gemini when API key present, noop fallback otherwise.
    gemini_api_key = config.GEMINI_API_KEY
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
            logger.info("Gemini LLM active — coaching feedback enabled.")
        except Exception as exc:  # pragma: no cover
            logger.warning("Gemini LLM unavailable (%s); falling back to noop.", exc)
            active_llm = LocalNoopLLM()
            agent_instructions = "Video-only local mode. No LLM."
    else:
        active_llm = LocalNoopLLM()
        agent_instructions = "Video-only local mode. No LLM."
        logger.info("No GEMINI_API_KEY — coaching feedback disabled.")

    # Choose Stream Edge or local webcam mode.
    stream_call_id = config.STREAM_CALL_ID.strip()
    stream_api_key = config.STREAM_API_KEY.strip()
    stream_api_secret = config.STREAM_API_SECRET.strip()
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

    agent = Agent(
        edge=active_edge,
        llm=active_llm,
        agent_user=User(id=agent_user_id, name="Badminton AI Coach"),
        processors=[processor],
        instructions=agent_instructions,
    )

    if use_stream:
        call_type = config.STREAM_CALL_TYPE
        logger.info("Connecting to Stream (call_type=%s, call_id=%s)...", call_type, stream_call_id)
        try:
            await agent.create_user()
            logger.info("User '%s' upserted.", agent_user_id)

            call = await agent.create_call(call_type, stream_call_id)
            async with agent.join(call):
                logger.info("Joined. Waiting for video track from participants...")
                await agent.finish()
        finally:
            await agent.close()
            logger.info("Call ended. Clean exit.")
    else:
        logger.info("Local webcam mode.")
        try:
            await asyncio.to_thread(run_local_mode, processor, 0)
        finally:
            await agent.close()
            logger.info("Clean exit.")


if __name__ == "__main__":
    main()
