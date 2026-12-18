"""Local protocol checks and optional physical regression tests. No model service required."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from hua import Request, profile
from hua.a3.assets import POLICY_REL, verify_assets
from hua.chat import Chat, ChatHTTPError
from hua.replay import digest

HERE = Path(__file__).resolve().parents[1]


class DeploymentTests(unittest.TestCase):
    def test_resources_and_body(self):
        from hua.a3.assets import FILES, ONNX

        root = verify_assets()
        self.assertEqual(digest((root / POLICY_REL / ONNX).read_bytes()), FILES[ONNX])
        self.assertEqual(set(profile("a3")["actions"]), {"five_point", "finish", "abort"})

    def test_bad_explicit_root_does_not_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"HUA_A3_ASSETS": tmp}):
            with self.assertRaisesRegex(FileNotFoundError, "HUA_A3_ASSETS"):
                verify_assets()

    def test_chat_request_is_public_only(self):
        with patch.dict(
            os.environ,
            {
                "HUA_CHAT_URL": "https://example.invalid/v1/chat/completions",
                "HUA_CHAT_MODEL": "example",
            },
            clear=True,
        ):
            provider = Chat()
            req = Request(
                "Display",
                json.dumps({"body": profile("a3"), "task": "Inspect."}),
                (b"head", b"wrist", b"side"),
            )
            result = io.BytesIO(b'{"choices":[{"message":{"content":"test-reply"}}]}')
            with patch.object(provider.http, "open", return_value=result) as call:
                self.assertEqual(provider.respond(req), "test-reply")
            call.assert_called_once()
            packet = json.loads(call.call_args.args[0].data)
            system, user = packet["messages"]
            self.assertEqual(len(user["content"]), 4)
            self.assertEqual(system["content"] + user["content"][0]["text"], req.prompt)
            self.assertEqual(packet["response_format"]["json_schema"]["name"], "hua_decision")
            self.assertNotIn("qpos", str(packet))

    def test_no_default_online_service(self):
        with patch.dict(os.environ, {}, clear=True), self.assertRaises(ValueError):
            Chat()

    def test_chat_error_reports_bounded_detail_without_secrets_or_retries(self):
        env = {
            "HUA_CHAT_URL": "https://example.invalid/v1/chat/completions",
            "HUA_CHAT_MODEL": "example",
            "HUA_CHAT_KEY": "secret-test-key",
        }
        request = Request("System", json.dumps({"body": profile("a3")}), (b"a", b"b", b"c"))
        cases = (
            (400, b'{"error":{"message":"unsupported anyOf","input":"private"}}', "anyOf"),
            (401, b"Invalid key secret-test-key\nBearer private", "Invalid key"),
            (422, b'{"detail":[{"msg":"bad schema","input":"private"}]}', "bad schema"),
            (500, b"<html>private</html>", "HTTP 500"),
            (503, b"busy " + b"x" * 1000, "busy"),
        )
        with patch.dict(os.environ, env, clear=True):
            provider = Chat()
            for code, body, detail in cases:
                error = HTTPError(provider.endpoint, code, "failure", {}, io.BytesIO(body))
                with (
                    self.subTest(code=code),
                    patch.object(provider.http, "open", side_effect=error) as call,
                ):
                    with self.assertRaises(ChatHTTPError) as caught:
                        provider.respond(request)
                    call.assert_called_once()
                    message = str(caught.exception)
                    self.assertIn(f"HTTP {code}", message)
                    self.assertIn(detail, message)
                    self.assertNotRegex(message, "secret-test-key|private|\n")
                    self.assertLess(len(message), 550)
                    self.assertTrue(error.closed)
