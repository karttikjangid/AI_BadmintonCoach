"""
token_server.py — Phase 7: Stream user token endpoint for frontend.

Standalone aiohttp HTTP server on port 8080.
Run separately from main.py before starting the frontend.

Usage:
  cd backend && uv run python token_server.py
"""

import json
import logging

from aiohttp import web
from getstream import Stream

import config

logger = logging.getLogger(__name__)

STREAM_API_KEY = config.STREAM_API_KEY
STREAM_API_SECRET = config.STREAM_API_SECRET
STREAM_CALL_ID = config.STREAM_CALL_ID
STREAM_CALL_TYPE = config.STREAM_CALL_TYPE
TOKEN_EXPIRY_SECONDS = config.TOKEN_EXPIRY_SECONDS

_CORS = {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
}


async def handle_token(request: web.Request) -> web.Response:
    """GET /token?user_id=<id>  →  { token, api_key, call_id, call_type, user_id }"""
    user_id = request.rel_url.query.get("user_id", "player-1")

    if not STREAM_API_KEY or not STREAM_API_SECRET:
        return web.Response(
            status=500,
            content_type="application/json",
            headers=_CORS,
            text=json.dumps({"error": "STREAM_API_KEY / STREAM_API_SECRET not set"}),
        )

    try:
        client = Stream(api_key=STREAM_API_KEY, api_secret=STREAM_API_SECRET)

        # Upsert the frontend user so Stream recognises the identity.
        # Without this, call.join() on the frontend is rejected.
        try:
            client.create_user(name=user_id, id=user_id)
        except Exception:
            pass  # idempotent upsert; may already exist

        token = client.create_token(user_id, expiration=TOKEN_EXPIRY_SECONDS)
    except Exception as exc:
        return web.Response(
            status=500,
            content_type="application/json",
            headers=_CORS,
            text=json.dumps({"error": f"Token generation failed: {exc}"}),
        )

    logger.info("Issued token  user_id=%r  call_id=%r", user_id, STREAM_CALL_ID)

    return web.Response(
        content_type="application/json",
        headers=_CORS,
        text=json.dumps(
            {
                "token": token,
                "api_key": STREAM_API_KEY,
                "call_id": STREAM_CALL_ID,
                "call_type": STREAM_CALL_TYPE,
                "user_id": user_id,
            }
        ),
    )


async def handle_options(request: web.Request) -> web.Response:
    return web.Response(status=204, headers=_CORS)


def main() -> None:
    app = web.Application()
    app.router.add_get("/token", handle_token)
    app.router.add_route("OPTIONS", "/token", handle_options)

    config.configure_logging()
    logger.info(
        "http://%s:%d  STREAM_CALL_TYPE=%r  STREAM_CALL_ID=%r  GET /token?user_id=player-1",
        config.TOKEN_SERVER_HOST, config.TOKEN_SERVER_PORT, STREAM_CALL_TYPE, STREAM_CALL_ID,
    )
    web.run_app(app, host=config.TOKEN_SERVER_HOST, port=config.TOKEN_SERVER_PORT, print=None)


if __name__ == "__main__":
    main()
