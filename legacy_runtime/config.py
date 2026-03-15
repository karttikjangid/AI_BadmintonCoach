"""Centralised configuration — single source of truth for env vars and logging.

Every module that needs environment values imports from here instead of
calling os.environ / load_dotenv independently.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env once, relative to this file's directory.
load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)

# Configure Qt/OpenCV GUI environment before any module imports cv2.
# Some OpenCV wheels expect an internal qt/fonts directory that may not exist.
_DEFAULT_QT_FONTDIR = "/usr/share/fonts/truetype/dejavu"
if os.path.isdir(_DEFAULT_QT_FONTDIR):
    os.environ.setdefault("QT_QPA_FONTDIR", _DEFAULT_QT_FONTDIR)
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

# ── Stream.io ──────────────────────────────────────────────────────────────
STREAM_API_KEY: str = os.environ.get("STREAM_API_KEY", "")
STREAM_API_SECRET: str = os.environ.get("STREAM_API_SECRET", "")
STREAM_CALL_ID: str = os.environ.get("STREAM_CALL_ID", "badminton-demo-1")
STREAM_CALL_TYPE: str = os.environ.get("STREAM_CALL_TYPE", "default")

# ── Token server ───────────────────────────────────────────────────────────
TOKEN_SERVER_HOST: str = os.environ.get("TOKEN_SERVER_HOST", "127.0.0.1")
TOKEN_SERVER_PORT: int = int(os.environ.get("TOKEN_SERVER_PORT", "8080"))
TOKEN_EXPIRY_SECONDS: int = int(os.environ.get("TOKEN_EXPIRY_SECONDS", "3600"))

# ── Gemini LLM ─────────────────────────────────────────────────────────────
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "").strip()

# ── YOLO pose model ────────────────────────────────────────────────────────
YOLO_MODEL_PATH: str = os.environ.get("YOLO_MODEL_PATH", "yolo26n-pose.pt")
YOLO_DEVICE: str = os.environ.get("YOLO_DEVICE", "cpu")
YOLO_CONF_THRESHOLD: float = float(os.environ.get("YOLO_CONF_THRESHOLD", "0.5"))


# ── Logging ─────────────────────────────────────────────────────────────────

def configure_logging(*, debug: bool = False, quiet: bool = False) -> None:
    """Set up root logger. Call once from the entry point."""
    level = logging.WARNING if quiet else (logging.DEBUG if debug else logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )
