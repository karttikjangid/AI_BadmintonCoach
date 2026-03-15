"""Tests for token_server.py — verifies the aiohttp token endpoint."""

import unittest
from unittest.mock import MagicMock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer


def _make_app():
    from token_server import handle_token, handle_options
    app = web.Application()
    app.router.add_get("/token", handle_token)
    app.router.add_route("OPTIONS", "/token", handle_options)
    return app


class TestTokenServer(unittest.IsolatedAsyncioTestCase):

    async def test_returns_expected_keys(self):
        """GET /token?user_id=player-1 returns all required JSON fields."""
        mock_client = MagicMock()
        mock_client.create_token.return_value = "mock.jwt.token"
        mock_client.create_user.return_value = None

        with patch.multiple(
            "token_server",
            STREAM_API_KEY="test_key",
            STREAM_API_SECRET="test_secret",
            STREAM_CALL_ID="test-call-1",
            STREAM_CALL_TYPE="default",
            Stream=MagicMock(return_value=mock_client),
        ):
            app = _make_app()
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/token?user_id=player-1")
                self.assertEqual(resp.status, 200, await resp.text())
                data = await resp.json()

        for key in ("token", "api_key", "call_id", "call_type", "user_id"):
            self.assertIn(key, data, f"Missing key in response: {key}")

        self.assertEqual(data["token"], "mock.jwt.token")
        self.assertEqual(data["api_key"], "test_key")
        self.assertEqual(data["call_id"], "test-call-1")
        self.assertEqual(data["call_type"], "default")
        self.assertEqual(data["user_id"], "player-1")

    async def test_options_returns_204_with_cors(self):
        """OPTIONS /token returns 204 with CORS headers."""
        with patch.multiple(
            "token_server",
            STREAM_API_KEY="test_key",
            STREAM_API_SECRET="test_secret",
        ):
            app = _make_app()
            async with TestClient(TestServer(app)) as client:
                resp = await client.options("/token")
                self.assertEqual(resp.status, 204)
                self.assertIn("Access-Control-Allow-Origin", resp.headers)
                self.assertIn("Access-Control-Allow-Methods", resp.headers)

    async def test_missing_credentials_returns_500(self):
        """GET /token with empty credentials returns 500 with error message."""
        with patch.multiple(
            "token_server",
            STREAM_API_KEY="",
            STREAM_API_SECRET="",
        ):
            app = _make_app()
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/token?user_id=test")
                self.assertEqual(resp.status, 500)
                data = await resp.json()
                self.assertIn("error", data)

    async def test_default_user_id_is_player_1(self):
        """GET /token without user_id query param defaults to 'player-1'."""
        mock_client = MagicMock()
        mock_client.create_token.return_value = "tok"

        with patch.multiple(
            "token_server",
            STREAM_API_KEY="k",
            STREAM_API_SECRET="s",
            STREAM_CALL_ID="c",
            STREAM_CALL_TYPE="default",
            Stream=MagicMock(return_value=mock_client),
        ):
            app = _make_app()
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/token")
                self.assertEqual(resp.status, 200)
                data = await resp.json()
                self.assertEqual(data["user_id"], "player-1")

    async def test_stream_sdk_error_returns_500(self):
        """If the Stream SDK raises during token creation, returns 500."""
        broken_stream = MagicMock(side_effect=RuntimeError("SDK unavailable"))

        with patch.multiple(
            "token_server",
            STREAM_API_KEY="k",
            STREAM_API_SECRET="s",
            Stream=broken_stream,
        ):
            app = _make_app()
            async with TestClient(TestServer(app)) as client:
                resp = await client.get("/token?user_id=test")
                self.assertEqual(resp.status, 500)
                data = await resp.json()
                self.assertIn("error", data)
                self.assertIn("Token generation failed", data["error"])


if __name__ == "__main__":
    unittest.main()
