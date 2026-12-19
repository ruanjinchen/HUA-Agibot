import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from hua.a3 import continuous
from hua.a3.dialogue import ChatViewer, _decide


class ContinuousTests(unittest.TestCase):
    def test_measured_landing_corrections(self):
        from hua.a3.rtc import compensate

        for x, y, dx, dy in [
            (-0.25591, 0.24948, 1.55, -1.05),
            (-0.26092, 0.14391, 1.75, 0.1),
            (-0.06176, -0.49801, 0.25, 0.8),
        ]:
            obs = {"measured": {"pelvis": [x, y, 1, 0, 0, 5.7]}}
            (shift, move), reason = compensate(obs, [dx, dy])
            self.assertIsNone(reason)
            self.assertAlmostEqual(shift[0] + move[0], dx)
            self.assertAlmostEqual(shift[1] + move[1], dy)
        for x, yaw in [(0.6, 0), (0.2, 7), (0.4, 0)]:
            obs = {"measured": {"pelvis": [x, 0, 1, 0, 0, yaw]}}
            self.assertIsNone(compensate(obs, [0.2, 0])[0])
        obs = {"measured": {"pelvis": [-0.3, 0, 1, 0, 0, 0]}}
        self.assertLessEqual(compensate(obs, [2.5, 0])[0][1][0], 2.5)

    def test_invalid_plan_is_dropped(self):
        for moves in ([[3, 0]], [[0, 0]], [[0, 1]] * 3, [[True, 0]], "go"):
            raw = json.dumps({"action": {}, "next_moves": moves})
            self.assertEqual(continuous.unpack(raw), ('{"action":{}}', []))

    def test_off_track_stops(self):
        for x, yaw, allowed in [(0, 0, True), (0.2, 0, False), (0, 9, False)]:
            obs = {"measured": {"pelvis": [x, 0, 1, 0, 0, yaw]}}
            self.assertEqual(continuous.on_track(obs), allowed)

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 renderer")
    def test_one_request_three_walks(self):
        from hua.a3.body import open_body
        from hua.a3.demo import A3Demo

        viewer = ChatViewer(SimpleNamespace(viewer=True, viewer_speed=4, continuous=True))
        viewer.task = "沿着前方空地行走"
        viewer.round = 0
        viewer.limit = 1
        viewer.active = {"status": "active"}
        viewer.paused = False
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with open_body(None, folder) as body:
                body.warmup()
                request = body.request(viewer.task, 1)
                first = json.loads(A3Demo().respond(request))
                provider = Mock()
                provider.respond.return_value = json.dumps(
                    {**first, "next_moves": [[0.6, 0], [0.6, 0]]}
                )
                turns = []
                viewer.last_seen = time.monotonic()
                _decide(viewer, provider, body, folder, turns, viewer.revision, request)
                provider.respond.assert_called_once()
                self.assertIn(
                    "next_moves", provider.respond.call_args.args[0].response_schema["required"]
                )
                self.assertEqual(viewer.round, 1)
                self.assertEqual(body.decisions.version, 4, turns)
                self.assertEqual(len(turns[0]["segments"]), 2)
                self.assertGreater(body.sim.read()[0, 0], 1.5)

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 renderer")
    def test_early_inference_and_cap(self):
        self.walk_trial("baseline")

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 renderer")
    def test_natural_joins_and_cap(self):
        self.walk_trial("natural")

    def walk_trial(self, motion):
        from hua.a3.body import open_body
        from hua.a3.demo import A3Demo
        from hua.a3.rtc import RouteRequest

        viewer = ChatViewer(SimpleNamespace(viewer=True, viewer_speed=4, rtc=True))
        viewer.task = "朝前走"
        viewer.limit = 3
        viewer.active = {"status": "active"}
        viewer.paused = False
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with open_body(None, folder, metadata={"motion": motion}) as body:
                body.warmup()
                request = body.request(viewer.task, 3)
                frames = []

                def respond(req):
                    frames.append(body.sim.ms)
                    if isinstance(req, RouteRequest):
                        time.sleep(0.1)
                        return json.dumps(
                            {"dx": 0.6, "dy": 0, "evidence": "clear", "progress": "forward"}
                        )
                    return A3Demo().respond(req)

                provider = Mock()
                provider.respond.side_effect = respond
                turns = []
                viewer.last_seen = time.monotonic()
                _decide(viewer, provider, body, folder, turns, viewer.revision, request)
                if motion == "natural":
                    import numpy as np

                    self.assertEqual([t["joined"] for t in turns], [True, True, False])
                    for turn in turns[1:]:
                        index = turn["landing_ms"] // 20
                        x = [row[0][0, 0] for row in body.sim.logs[index - 1 : index + 2]]
                        self.assertTrue(np.allclose(np.diff(x) * 50, 0.17, atol=0.015), x)
                    self.assertAlmostEqual(body.sim.read()[0, 0], 1.8, delta=0.15)
                self.assertEqual(viewer.round, 3)
                self.assertEqual(len(frames), 3)
                self.assertEqual(body.decisions.version, 4, turns)
                self.assertEqual(viewer.phase, "exhausted")
                for i in (1, 2):
                    self.assertEqual(turns[i]["trigger_tick"], (turns[i]["walk_ticks"] + 4) // 5)
                    self.assertLess(frames[i], turns[i - 1]["end_ms"])
                    self.assertLess(turns[i]["blocked_s"], 0.08)
                    self.assertEqual(turns[i]["landing_ms"], turns[i - 1]["end_ms"])
                self.assertGreater(body.sim.read()[0, 0], 1.5)
