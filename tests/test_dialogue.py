"""Exercise the chat session over real HTTP with a local camera, body and model double."""

import json
import sys
import tempfile
import time
import unittest
from argparse import Namespace
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hua.a3.dialogue import ChatViewer, converse
from hua.chat import ChatHTTPError


def reply(kind):
    return json.dumps(
        {
            "action": {"type": kind, "state_version": 1},
            "evidence": "Visible.",
            "progress": "Testing.",
            "landmarks": [],
        }
    )


def request(task, remaining, dialogue):
    payload = json.dumps({"task": task, "remaining": remaining, "dialogue": dialogue})
    return SimpleNamespace(prompt=payload, payload=payload, system="", rgb=(b"h", b"w", b"s"))


def apply(raw, number):
    kind = json.loads(raw)["action"]["type"]
    return (kind if kind in ("finish", "abort") else "accepted"), None


class DialogueTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory())) / "chat"
        camera = Mock()
        camera.LiveCamera.return_value.frame.return_value = b"frame"
        stack.enter_context(patch.dict(sys.modules, {"hua.a3.live_camera": camera}))
        self.terminal = stack.enter_context(patch("builtins.print"))
        args = Namespace(viewer=True, viewer_port=0, no_browser=True, viewer_speed=4.0)
        self.v = stack.enter_context(ChatViewer(args))
        self.provider = Mock()
        self.provider.respond.return_value = reply("finish")
        self.bodies = []

        @contextmanager
        def open_body(viewer, folder):
            body = SimpleNamespace(
                model=None,
                initial_qpos=[1.0],
                warmup=Mock(),
                request=Mock(side_effect=request),
                apply=Mock(side_effect=apply),
            )
            self.bodies.append(body)
            yield body

        self.release = Event()
        self.done = Future()

        def run():
            try:
                result = converse(self.v, self.provider, self.folder, limit=3, open_body=open_body)
            except Exception as exc:
                self.done.set_exception(exc)
            else:
                self.done.set_result(result)

        Thread(target=run, daemon=True).start()
        self.addCleanup(self.stop)
        with self.v.cv:
            self.assertTrue(self.v.cv.wait_for(lambda: self.v.frame is not None, timeout=4))
        self.wait_for("idle", 0)

    def stop(self):
        self.release.set()
        if not self.done.done():
            self.post("end")
            self.v.seen.set()
        self.done.result(timeout=5)

    def http(self, path, data=None, **headers):
        conn = HTTPConnection(*self.v.server.server_address, timeout=3)
        try:
            method = "POST" if data is not None else "GET"
            conn.request(method, self.v.prefix + path, data, headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def state(self):
        code, data = self.http("state")
        self.assertEqual(code, 200)
        return json.loads(data)

    def post(self, command="message", status=204, **data):
        if "revision" not in data:
            data["revision"] = self.state()["chat"]["revision"]
        headers = {"Content-Type": "application/json", "X-HUA": "viewer"}
        code, _ = self.http("control/" + command, json.dumps(data), **headers)
        self.assertEqual(code, status)

    def wait_for(self, phase, count, episode=1, *, with_reply=False):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            if self.done.done():
                self.done.result()
                self.fail("Conversation unexpectedly ended")
            s = self.state()
            current = s["phase"], s["round"], s["chat"]["episode"]
            if current == (phase, count, episode) and (not with_reply or s["decision"] is not None):
                return s
            time.sleep(0.01)
        self.fail(f"Expected {phase} after {count} requests, got {s!r}")

    def test_message_access_validation_and_stale_tab(self):
        rev = self.state()["chat"]["revision"]
        url = "control/message"
        data = json.dumps({"revision": rev, "text": "Hello"})
        headers = {"Content-Type": "application/json"}
        self.assertEqual(self.http(url, data, **headers)[0], 403)
        headers.update({"Origin": "https://example.invalid", "X-HUA": "viewer"})
        self.assertEqual(self.http(url, data, **headers)[0], 403)
        for text in ("   ", "x" * 2001, ["bad"]):
            self.post(text=text, status=400)
        self.provider.respond.assert_not_called()
        self.post(text="拿起红罐。", revision=rev)
        self.wait_for("idle", 1)
        self.post(text="Duplicate", revision=rev, status=409)
        self.post("reset", revision=rev, status=409)
        self.assertEqual(self.provider.respond.call_count, 1)

    def test_follow_up_keeps_body_and_dialogue_after_finish(self):
        self.post(text="Pick up the can.")
        first = self.wait_for("idle", 1)
        self.assertEqual(first["chat"]["messages"][-1]["text"], "Visible.\nTesting.")
        self.post(text="Put it back.")
        self.wait_for("idle", 2)
        self.assertEqual(len(self.bodies), 1)
        body = self.bodies[0]
        body.warmup.assert_called_once()
        payload = json.loads(self.provider.respond.call_args.args[0].payload)
        self.assertEqual((payload["task"], payload["remaining"]), ("Put it back.", 2))
        self.assertEqual(payload["dialogue"], [{"task": "Pick up the can.", "status": "finish"}])

    def test_change_while_waiting_discards_old_reply_but_counts_it(self):
        started = Event()

        def respond(packet):
            if json.loads(packet.payload)["task"] == "Old":
                started.set()
                self.assertTrue(self.release.wait(4))
                return reply("forward")
            return reply("finish")

        self.provider.respond.side_effect = respond
        self.post(text="Old")
        self.assertTrue(started.wait(3))
        self.post(text="New")
        self.release.set()
        s = self.wait_for("idle", 2)
        self.bodies[0].apply.assert_called_once_with(reply("finish"), 2)
        self.assertEqual(s["history"][0]["result"], "superseded")
        self.assertEqual(s["task"], "New")

    def test_change_during_motion_takes_effect_at_the_action_boundary(self):
        started = Event()

        def move(raw, number):
            if number == 1:
                started.set()
                self.assertTrue(self.release.wait(4))
            return apply(raw, number)

        self.bodies[0].apply.side_effect = move
        self.provider.respond.side_effect = [reply("forward"), reply("finish")]
        self.post(text="Move.")
        self.assertTrue(started.wait(3))
        self.post(text="Turn instead.")
        self.assertEqual(self.provider.respond.call_count, 1)
        self.release.set()
        s = self.wait_for("idle", 2)
        self.assertEqual([row["result"] for row in s["history"]], ["accepted", "finish"])
        self.assertEqual(
            json.loads(self.provider.respond.call_args.args[0].payload)["task"], "Turn instead."
        )

    def test_reset_after_one_step_clears_memory_without_refilling_budget(self):
        self.provider.respond.side_effect = [reply("forward"), reply("finish"), reply("forward")]
        self.post(text="Walk.", step=True)
        self.assertTrue(self.wait_for("observing", 1)["paused"])
        self.post("reset")
        state = self.wait_for("idle", 1, episode=2)
        self.assertEqual(len(self.bodies), 2)
        self.assertEqual(state["ms"], 0)
        self.assertNotIn("Walk.", json.dumps(state["chat"]["messages"]))
        self.post(text="Look around.")
        self.wait_for("idle", 2, episode=2)
        payload = json.loads(self.provider.respond.call_args.args[0].payload)
        self.assertEqual((payload["remaining"], payload["dialogue"]), (2, []))
        self.post(text="Go.")
        self.wait_for("exhausted", 3, episode=2)
        self.post(text="Over budget", status=409)
        self.assertEqual(self.provider.respond.call_count, 3)

    def test_provider_failure_does_not_expose_sensitive_details_or_automatically_retry(self):
        self.provider.respond.side_effect = TimeoutError("private service detail")
        self.post(text="Wait.")
        s = self.wait_for("idle", 1)
        self.assertNotIn("private service detail", json.dumps(s))
        self.assertEqual(s["history"][-1]["result"], "provider_error")
        self.provider.respond.assert_called_once()
        self.bodies[0].apply.assert_not_called()

    def test_chat_endpoint_diagnostics_stay_in_terminal(self):
        message = "Chat endpoint returned HTTP 400 — unsupported schema"
        error = ChatHTTPError(message)
        self.provider.respond.side_effect = error
        self.post(text="Wait.")
        state = self.wait_for("idle", 1)
        self.terminal.assert_any_call(error, file=sys.stderr)
        self.assertNotIn(message, json.dumps(state))
        self.assertEqual(state["history"][-1]["result"], "provider_error")

    def test_reset_discards_a_reply_held_by_pause_and_preserves_its_receipt(self):
        started = Event()

        def respond(packet):
            started.set()
            self.assertTrue(self.release.wait(4))
            return reply("forward")

        self.provider.respond.side_effect = respond
        self.post(text="Walk.")
        self.assertTrue(started.wait(3))
        self.assertEqual(self.http("control/pause", b"", **{"X-HUA": "viewer"})[0], 204)
        self.release.set()
        # A paused reply has arrived but cannot yet enter body.apply().
        self.assertTrue(self.wait_for("waiting", 1, with_reply=True)["paused"])
        self.post("reset")
        s = self.wait_for("idle", 1, episode=2)
        self.assertEqual((s["rgb_round"], s["decision"], s["history"]), (0, None, []))
        self.bodies[0].apply.assert_not_called()
        trace = json.loads((self.folder / "world-001/public/trace.json").read_text())
        self.assertEqual(trace["turns"][0]["result"], "superseded")

    def test_step_after_rejection_and_end_while_paused(self):
        self.bodies[0].apply.side_effect = [("rejected", "format"), ("accepted", None)]
        self.provider.respond.return_value = reply("turn")
        self.post(text="Turn.", step=True)
        s = self.wait_for("observing", 1)
        self.assertTrue(s["paused"])
        self.assertEqual(s["history"][0]["error"], "format")
        self.assertEqual(self.http("control/step", b"", **{"X-HUA": "viewer"})[0], 204)
        self.assertTrue(self.wait_for("observing", 2)["paused"])
        self.post("end")
        self.wait_for("finished", 2)
        summary = self.done.result(timeout=3)
        self.assertEqual((summary["outcome"], summary["requests"]), ("end", 2))
        self.assertEqual(self.provider.respond.call_count, 2)

    def test_body_fault_requires_reset_and_releases_the_old_world(self):
        self.bodies[0].apply.side_effect = RuntimeError("private diagnostic")
        self.post(text="Move.")
        s = self.wait_for("failed", 1)
        self.assertNotIn("private diagnostic", json.dumps(s))
        self.post(text="Another goal", status=409)
        self.post("reset")
        self.wait_for("idle", 1, episode=2)
        self.post(text="New goal")
        self.wait_for("idle", 2, episode=2)
        self.bodies[1].apply.assert_called_once()

    def test_disconnected_viewer_holds_before_next_request(self):
        gate = Event()

        def observe(task, remaining, dialogue):
            if remaining == 2:
                with self.v.cv:
                    self.v.last_seen = time.monotonic() - 20
                gate.set()
            return request(task, remaining, dialogue)

        self.bodies[0].request.side_effect = observe
        self.provider.respond.side_effect = [reply("forward"), reply("finish")]
        self.post(text="Walk.")
        self.assertTrue(gate.wait(3))
        time.sleep(0.08)
        self.assertTrue(self.state()["paused"])
        self.assertEqual(self.provider.respond.call_count, 1)
        self.assertEqual(self.http("control/play", b"", **{"X-HUA": "viewer"})[0], 204)
        self.wait_for("idle", 2)
