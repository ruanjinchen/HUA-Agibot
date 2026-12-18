"""Loopback viewer tests, with optional offline MuJoCo rendering checks."""

import argparse
import json
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

from hua.a3.__main__ import main
from hua.a3.live import LiveViewer, add_viewer_options

RGB = (b"head", b"wrist", b"side")
RUN = {"scene": "kitchen", "task": "Pick up the can.", "limit": 3, "recorded": False}


def viewer():
    parser = argparse.ArgumentParser()
    add_viewer_options(parser)
    return LiveViewer(parser.parse_args(["--viewer", "--viewer-port", "0", "--no-browser"]))


def http(v, path, method="GET", **headers):
    host, port = v.server.server_address
    connection = HTTPConnection(host, port, timeout=3)
    try:
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


class LiveTests(unittest.TestCase):
    def test_controller_interface(self):
        console = Mock()
        with (
            patch.dict(sys.modules, {"hua.a3.skydive": console}),
            patch.object(
                sys, "argv", ["hua.a3", "skydive", "--controller", "hua-5p", "--backend", "sonic"]
            ),
            patch("hua.a3.assets.verify_assets"),
        ):
            main()
            self.assertEqual(console.serve.call_args.args[0].controller, "sonic")

    def test_original_demo_does_not_open_a_listener(self):
        runtime = Mock()
        runtime.demo.return_value = {}
        with (
            patch.dict(os.environ),
            patch.dict(sys.modules, {"hua.a3.runtime": runtime}),
            patch.object(sys, "argv", ["hua.a3", "demo", "--output", "runs/example"]),
            patch("hua.a3.assets.verify_assets"),
            patch("hua.a3.live.ThreadingHTTPServer") as listener,
            patch("builtins.print"),
        ):
            os.environ.pop("OPENBLAS_NUM_THREADS", None)
            main()
            self.assertEqual(os.environ["OPENBLAS_NUM_THREADS"], "1")
        listener.assert_not_called()
        runtime.demo.assert_called_once()
        self.assertIsNone(runtime.demo.call_args.kwargs["viewer"])

    def test_viewer_run_passes_the_task_and_default_provider_to_simulation(self):
        runtime = Mock()
        runtime.simulate.return_value = {}
        with (
            patch.dict(sys.modules, {"hua.a3.runtime": runtime}),
            patch("hua.a3.assets.verify_assets"),
            patch("hua.a3.__main__.factory") as factory,
            patch("hua.a3.__main__.LiveViewer") as live,
            patch("builtins.print"),
            patch.object(sys, "argv", ["hua.a3", "run", "--task", RUN["task"], "--viewer"]),
        ):
            main()
        factory.assert_called_once_with("hua.chat:Chat")
        self.assertIs(runtime.simulate.call_args.args[0], factory.return_value)
        self.assertEqual(runtime.simulate.call_args.kwargs["task"], RUN["task"])
        self.assertEqual(
            runtime.simulate.call_args.kwargs["viewer"], live.return_value.__enter__.return_value
        )
        live.return_value.__enter__.return_value.finish.assert_called_once_with({})

    def test_session_resources_and_control_allowlist(self):
        camera = Mock()
        camera.LiveCamera.return_value.frame.return_value = b"spectator"
        with (
            patch.dict(sys.modules, {"hua.a3.live_camera": camera}),
            patch("builtins.print"),
            viewer() as v,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            self.assertEqual(v.server.server_address[0], "127.0.0.1")
            ready = pool.submit(v.start, None, [123.45], **RUN)
            try:
                with v.cv:
                    self.assertTrue(v.cv.wait_for(lambda: v.frame is not None, timeout=3))
                self.assertFalse(ready.done())
                self.assertEqual(http(v, v.prefix), (200, v.page))
                self.assertEqual(http(v, v.prefix + "frame"), (200, b"spectator"))
                for path in ("/state", v.prefix + "scene.json", v.prefix + "../physics.npz"):
                    self.assertEqual(http(v, path)[0], 404)
                url = v.prefix + "control/"
                key = {"X-HUA": "viewer"}
                self.assertEqual(http(v, url + "play", "POST")[0], 403)
                origin = {"Origin": "https://example.invalid", **key}
                self.assertEqual(http(v, url + "play", "POST", **origin)[0], 403)
                for invalid in ("forward", "abort", "finish", "speed-0"):
                    self.assertEqual(http(v, url + invalid, "POST", **key)[0], 400)
                self.assertTrue(v.paused)
                for command in ("hand", "speed-2", "play"):
                    self.assertEqual(http(v, url + command, "POST", **key)[0], 204)
                ready.result(timeout=3)
                v.request(RGB)
                status, data = http(v, v.prefix + "state")
                self.assertEqual(status, 200)
                state = json.loads(data)
                self.assertEqual(
                    (state["speed"], state["view"], state["phase"]), (2, "hand", "waiting")
                )
                self.assertNotIn(b"123.45", data)
                self.assertEqual(http(v, v.prefix + "rgb/1?1"), (200, b"wrist"))
                self.assertEqual(http(v, v.prefix + "rgb/1?0")[0], 404)
            finally:
                v.control("play")
        camera.LiveCamera.return_value.close.assert_called_once()
        self.assertFalse(v.worker.is_alive())
        self.assertFalse(v.http.is_alive())

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 runtime")
    def test_live_views_preserve_robot_images_and_calibration(self):
        import mujoco
        import numpy as np
        from PIL import Image

        from hua.a3.model import kitchen
        from hua.a3.rgb import Cameras

        model = kitchen()
        data = mujoco.MjData(model)
        base = np.zeros(3), np.eye(3)
        with Cameras(model) as cameras, viewer() as v, patch("builtins.print"):
            before, calibration = cameras.frames(data, base)
            v.control("play")
            v.start(model, data.qpos, **RUN)
            v.control("pause")
            frames = set()
            for view in ("hand", "wide", "follow"):
                with v.cv:
                    previous = v.frame_id
                    self.assertTrue(v.control(view))
                    changed = v.cv.wait_for(
                        lambda n=previous: v.frame_id > n or v.camera_error, timeout=10
                    )
                    self.assertIsNone(v.camera_error)
                    self.assertTrue(changed, view)
                status, frame = http(v, v.prefix + "frame")
                self.assertEqual(status, 200)
                with Image.open(BytesIO(frame)) as image:
                    image.load()
                    self.assertEqual((image.format, image.size), ("JPEG", (960, 540)))
                frames.add(frame)
            self.assertEqual(len(frames), 3)
            after, updated = cameras.frames(data, base)
            self.assertEqual(updated, calibration)
            np.testing.assert_array_equal(after, before)
        self.assertFalse(v.worker.is_alive())
        self.assertIsNone(v.camera_error)

    def test_single_step_counts_a_rejection_and_excludes_wait_from_motion(self):
        v = viewer()
        v.limit, v.task, v.scene, v.recorded = 3, "Test", "kitchen", False
        v.control("step")
        with patch("hua.a3.live.time") as clock:
            clock.monotonic.return_value = 10
            v.request(RGB)
            clock.monotonic.return_value = 15
            self.assertEqual(v.state()["wait_s"], 5)
            v.reply("malformed private response")
            clock.monotonic.return_value = 20
            self.assertEqual(v.state()["wait_s"], 5)
        v.receipt("rejected", "format")
        self.assertEqual(v.state()["history"][-1]["error"], "format")
        self.assertTrue(v.paused)
        self.assertEqual(v.ms, 0)
        self.assertNotIn("private", json.dumps(v.state()))
        blocked = Event()

        def next_request():
            with v.cv:
                blocked.set()
                v.request(RGB)

        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(next_request)
            try:
                self.assertTrue(blocked.wait(timeout=3))
                self.assertTrue(v.state()["paused"])
                self.assertFalse(pending.done())
                self.assertEqual(v.round, 1)
            finally:
                v.control("step")
            pending.result(timeout=3)
        v.reply(
            '{"action":{"type":"five_point","support":"both","state_version":1},"debug":"private"}'
        )
        self.assertEqual(v.state()["decision"]["action"]["type"], "five_point")
        v.tick(20, [1])
        v.receipt("accepted")
        self.assertTrue(v.paused)
        self.assertEqual((v.round, v.ms), (2, 20))
        v.verifying()
        self.assertFalse(v.control("play"))
        v.seen.set()
        v.finish({"outcome": "finish", "strict": False, "debug": "private"})
        self.assertNotIn("private", json.dumps(v.state()))
        self.assertEqual(v.state()["summary"], {"outcome": "finish", "strict": False})

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 runtime")
    def test_interrupt_at_step_boundary_does_not_charge_an_unsent_request(self):
        from hua.a3.recording import Recording

        sim, provider = Mock(), Mock()
        sim.viewer.request.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as tmp:
            log = Recording(Path(tmp), provider, sim, RUN["task"], 2)
            with self.assertRaises(KeyboardInterrupt):
                log.respond(Mock(rgb=RGB))
            self.assertEqual(log.trace["turns"], [])
            self.assertFalse((log.root / "001").exists())
            provider.respond.assert_not_called()

    def test_unsolicited_nested_fields_never_reach_the_webpage(self):
        v = viewer()
        v.limit, v.task, v.scene, v.recorded = 3, "Test", "kitchen", False
        v.control("play")
        v.request(RGB)
        v.reply(
            json.dumps(
                {
                    "action": {
                        "type": "five_point",
                        "grip": 1,
                        "left_wrist": [{"debug": "private"}],
                        "debug": "private",
                    },
                    "progress": {"internal": "private"},
                    "evidence": "Visible.",
                }
            )
        )
        data = v.state()
        self.assertNotIn("private", json.dumps(data))
        self.assertEqual(data["decision"]["action"], {"type": "five_point", "grip": 1})

    def test_error_teardown_does_not_publish_exception_text(self):
        with (
            self.assertRaises(TimeoutError),
            patch.dict(sys.modules, {"hua.a3.live_camera": Mock()}),
            patch("builtins.print"),
            viewer() as v,
        ):
            v.control("play")
            v.start(None, [0], **RUN)
            v.seen.set()
            raise TimeoutError("private service detail")
        self.assertEqual(v.phase, "error")
        self.assertEqual(v.summary, {"outcome": "TimeoutError"})
        self.assertFalse(v.http.is_alive())
