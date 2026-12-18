"""A second, independent screen must not become an operator or an input to A3."""

import json
import os
import threading
import unittest
from contextlib import closing
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
from types import SimpleNamespace

from hua.a3.skydive import Console
from hua.a3.spectator import Stage, StageHandler, spectator


class SpectatorTests(unittest.TestCase):
    def setUp(self):
        self.console = Console(
            SimpleNamespace(
                controller="sonic",
                task="Test",
                operator="automation",
                no_sequences=False,
                spectator=None,
                no_browser=True,
            )
        )

    def test_opt_in_and_read_only_routes(self):
        c = self.console
        with spectator(c):
            self.assertIsNone(c.stage)
        c.data.update(status="EXECUTING", active="F30", ms=1880)
        stage = Stage(c)
        with ThreadingHTTPServer(("127.0.0.1", 0), StageHandler) as server:
            server.stage = stage
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()

            def request(path, method="GET"):
                with closing(HTTPConnection(*server.server_address, timeout=3)) as http:
                    http.request(method, path)
                    res = http.getresponse()
                    return res.status, res.headers, res.read()

            try:
                self.assertNotEqual(stage.prefix, c.prefix)
                status, _, body = request(stage.prefix + "state")
                self.assertEqual(status, 200)
                self.assertEqual(
                    json.loads(body),
                    {"controller": "sonic", "status": "EXECUTING", "ms": 1880, "active": "F30"},
                )
                self.assertEqual(c.last_seen, 0)
                for path in [
                    c.prefix + "state",
                    stage.prefix + "rgb/0",
                    stage.prefix + "scene.json",
                ]:
                    self.assertEqual(request(path)[0], 404)
                for name in ["command", "control/end", "control/reset", "control/stop"]:
                    self.assertEqual(request(stage.prefix + name, "POST")[0], 405)
                self.assertIsNone(c.closing)
                stage.frame, stage.frame_id, stage.frame_ms = b"jpeg", 1, 1860
                code, headers, data = request(stage.prefix + "frame?0")
                self.assertEqual((code, data), (200, b"jpeg"))
                self.assertEqual(headers["X-Sim-Ms"], "1860")
                self.assertEqual(headers["X-Frame"], "1")
                stage.close()
                self.assertEqual(request(stage.prefix + "frame?1")[0], 204)
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(os.environ.get("HUA_TEST_A3") == "1", "needs A3 renderer")
    def test_front_follows_heading_and_resets_without_changing_body(self):
        import mujoco as mj
        import numpy as np
        from PIL import Image

        from hua.a3.live_camera import LiveCamera
        from hua.a3.model import kitchen

        model = kitchen()
        initial = model.qpos0.copy()
        lens = model.vis.global_.fovy
        camera = LiveCamera(model, "kitchen")
        try:
            for yaw in (0, 90, -90, 179, -179):
                camera.heading = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
                camera.xy = np.zeros(2)
                _, azimuth, elevation, distance, _ = camera._view("front")
                self.assertAlmostEqual(azimuth + 180 - yaw, 55)
                self.assertLess(elevation, 0)
                self.assertGreater(distance, 0)
        finally:
            camera.close()
        stage = Stage(self.console)

        def wait_for(ms, last):
            with stage.cv:
                self.assertTrue(
                    stage.cv.wait_for(
                        lambda: stage.frame_id > last and stage.frame_ms == ms, timeout=10
                    )
                )
                return stage.frame_id, stage.frame

        try:
            stage.start_world(model, 1800, initial)
            n, first = wait_for(1800, 0)
            with Image.open(BytesIO(first)) as image:
                self.assertEqual(image.size, (1280, 720))
            pose = initial.copy()
            mj.mju_axisAngle2Quat(pose[3:7], np.array([0.0, 0.0, 1.0]), 1.2)
            stage.submit(2800, pose)
            n, turned = wait_for(2800, n)
            self.assertNotEqual(first, turned)
            stage.start_world(model, 1800, initial)
            _, reset = wait_for(1800, n)
            self.assertEqual(first, reset)
            self.assertEqual(model.vis.global_.fovy, lens)
            np.testing.assert_array_equal(model.qpos0, initial)
        finally:
            stage.close()
        self.assertFalse(stage.worker.is_alive())
