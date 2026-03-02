# Real-Time Badminton Shot Validator

## Requirements
- Python 3.11 or 3.12
- uv package manager
- GEMINI_API_KEY
- STREAM_API_KEY
- STREAM_API_SECRET

## Setup
uv sync
cp .env.example .env
uv run main.py

## Quick Backend-Only Demo (No Frontend)
From `backend/`:

- Deterministic terminal demo (no webcam required):
	- `uv run python demo_backend_only.py`
- Live local webcam demo (no Stream/frontend required):
	- `uv run python main.py --local --debug`
	- press `q` to exit

## Architecture
See PROJECT_PLAN.md

## Development Rules
See RULES.md