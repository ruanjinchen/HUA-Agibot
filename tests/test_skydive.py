"""Lifecycle, projection and HTTP tests for the single-slot operator console."""

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from hua.a3.skydive import Console, Handler


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(
            task="Test",
            operator="automation",
            controller="sonic",
            viewer_speed=4,
            no_sequences=False,
        )
        self.c = Console(args)
        self.c.data.update(status="READY", state_version=1)
        self.session = {"session": self.c.data["session"]}
        self.input = {
            **self.session,
            "id": "a",
            "state_version": 1,
            "source": "command",
            "text": "F5",
        }

    def test_one_slot_no_stale_duplicate_or_reset_replay(self):
        c = self.c
        self.assertEqual(c.post("command", self.input)[0], 202)
        for change in ({}, {"text": "F10"}, {"id": "b"}):
            self.assertEqual(c.post("command", {**self.input, **change})[0], 409)
        row, commands = c.pending
        self.assertEqual(commands[0].text, "F5")
        self.assertEqual(len(c.data["history"]), 1)
        c.pending = None
        c.data.update(state_version=2)
        c.receipt(row, "READY", "Executed")
        self.assertEqual(c.post("command", self.input)[0], 409)
        self.assertEqual(c.post("command", {**self.input, "id": "b"})[0], 409)
        c.publish(2000, (b"a", b"b", b"c"))
        c.begin()
        self.assertFalse(c.frames)
        self.assertEqual(c.post("command", self.input)[0], 409)
        self.assertEqual(c.post("control/reset", self.session)[0], 409)
        self.assertFalse(c.pending)

    def test_validate_all_grammar_reject_without_advancing_and_retry(self):
        c = self.c
        for i, value in enumerate(("T5 | bad", "S0\nEND", "A nan 1")):
            self.assertEqual(c.post("command", {**self.input, "id": str(i), "text": value})[0], 422)
            self.assertIsNone(c.pending)
            self.assertEqual(c.data["status"], "REJECTED")
            self.assertEqual(c.data["state_version"], 1)
        c.args.no_sequences = True
        self.assertEqual(c.post("command", {**self.input, "text": "LC | LO", "id": "off"})[0], 422)
        extra = {"key": "k", "hand": "L", "step": 1}
        self.assertEqual(c.post("command", {**self.input, **extra})[0], 400)
        jog = {**self.input, **extra, "source": "jog"}
        self.assertEqual(c.post("command", {**jog, "id": "bad", "hand": "x"})[0], 422)
        self.assertIsNone(c.pending)
        self.assertEqual(c.post("command", jog)[0], 202)
        self.assertEqual(c.pending[1][0].text, "L -0.5 0 0")

    def test_invalid_later_step_rejects_whole_line_before_motion(self):
        for backend in ("sonic",):
            self.c.args.controller = backend
            c = Console(self.c.args)
            c.data.update(status="READY", state_version=1)
            payload = {**self.input, "session": c.data["session"]}
            for i, text in enumerate(("F2 | R 1 0 0 C", "F2 | T100", "F2 | A 200 200", "F2 | S25")):
                with self.subTest(backend=backend, text=text):
                    code, _ = c.post("command", {**payload, "id": str(i), "text": text})
                    self.assertEqual(code, 422)
                    self.assertIsNone(c.pending)
                    self.assertEqual(c.data["state_version"], 1)
            code, _ = c.post("command", {**payload, "text": "F2 | R 1 0 0"})
            self.assertEqual(code, 202)

    @unittest.skipUnless(find_spec("mujoco") and find_spec("numpy"), "install a3")
    def test_sonic_delta_uses_commanded_heading(self):
        from hua.a3.skydive_commands import parse_line
        from hua.a3.skydive_telemetry import feedback

        start = {"base": [1, 2, 10], "reference_yaw": 0}
        end = {"base": [51, 2, 10], "reference_yaw": 0}
        _, _, result = feedback(parse_line("F50")[0], {}, start, end, {})
        self.assertEqual(result["error"], "0.0 mm")

    def test_cancelled_suffix_never_resumes(self):
        c = self.c
        c.post("command", {**self.input, "text": "F5 | T5"})
        row, _ = c.pending
        c.pending = None
        c.post("control/stop", self.session)
        self.assertFalse(c.continue_sequence())
        c.receipt(row, "READY", "Tail cancelled")
        self.assertEqual(c.data["status"], "PAUSED")
        self.assertEqual(c.post("command", {**self.input, "id": "b"})[0], 409)
        c.post("control/resume", self.session)
        self.assertIsNone(c.pending)
        self.assertEqual(c.data["status"], "READY")

    def test_anonymous_poll_cannot_keep_a_sequence_alive(self):
        c = self.c
        self.assertEqual(c.post("command", {**self.input, "text": "F5 | T5"})[0], 202)
        with patch("hua.a3.skydive.time.monotonic", return_value=c.last_seen + 1):
            submitted = c.last_seen
            c.state()
            self.assertEqual(c.last_seen, submitted)

    def test_only_original_tab_keeps_a_sequence_alive(self):
        c = self.c
        c.post("command", {**self.input, "text": "F5 | T5"}, client="tab")
        with patch("hua.a3.skydive.HEARTBEAT_S", 0.05):
            c.state("other")
            self.assertFalse(c.continue_sequence())
            c.state("tab")
            self.assertTrue(c.cancelled())
        self.assertEqual(c.stop, "Connection lost")

    def test_http_allowlist_and_origin(self):
        c = self.c
        c.publish(1800, (b"head", b"left_wrist", b"side"))
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.console = c
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}{c.prefix}"
            try:
                with urlopen(url + "rgb/1?1") as response:
                    self.assertEqual(response.read(), b"left_wrist")
                    self.assertEqual(response.headers["Cache-Control"], "no-store")
                for name in (
                    "rgb/0?2",
                    "rgb/3?1",
                    "frame",
                    "../state",
                    "physics.npz",
                    "review.log",
                ):
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(url + name)
                    self.assertEqual(ctx.exception.code, 404)
                headers = {"Content-Type": "application/json", "X-HUA": "skydive"}
                for extra, body, code in [
                    ({"Origin": "http://example.invalid"}, b"{}", 403),
                    ({"X-HUA": "viewer"}, b"{}", 403),
                    ({}, b'{"value":NaN}', 400),
                    ({}, b"x" * 17000, 400),
                    ({}, b'{"session":"wrong"}', 409),
                ]:
                    with self.assertRaises(HTTPError) as ctx:
                        urlopen(Request(url + "command", data=body, headers={**headers, **extra}))
                    self.assertEqual(ctx.exception.code, code)
                self.assertIsNone(c.pending)
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "set HUA_TEST_A3=1 for MuJoCo")
    def test_rejected_reach_and_disconnect(self):
        from hua.a3.skydive_session import run_world

        c = self.c
        c.data["status"] = "LOADING"
        errors = []

        def drive():
            try:
                deadline = time.monotonic() + 90

                def wait(status):
                    while time.monotonic() < deadline:
                        with c.cv:
                            if c.data["status"] == status:
                                return
                        time.sleep(0.02)
                    self.fail(f"Timed out waiting for {status}")

                wait("READY")
                c.post("command", {**self.input, "text": "L 120 0 0 C | F10"})
                wait("REJECTED")
                self.assertEqual(c.data["state_version"], 1)
                self.assertEqual(c.data["readings"]["left"]["grip"], 0)
                self.assertEqual(c.data["history"][-1]["step"], 1)
                c.post("command", {**self.input, "id":"b", "state_version":1, "text":"LC | LO"})
                wait("PAUSED")
                self.assertEqual(c.data["state_version"], 2)
                self.assertEqual(c.data["readings"]["left"]["grip"], 1)
            except BaseException as exc:
                errors.append(exc)
            finally:
                c.post("control/end", self.session)

        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            thread = threading.Thread(target=drive, daemon=True)
            thread.start()
            run_world(c, folder)
            thread.join()
            if errors:
                raise errors[0]
            summary = json.loads((folder / "summary.json").read_text())
            self.assertEqual(summary["submits"], 2)
            self.assertEqual(summary["segments"], 1)
            self.assertEqual(summary["model_calls"], 0)
            self.assertIsNone(summary["skydive_client_calls"])
