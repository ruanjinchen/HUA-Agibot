"""Visual policy gates and the original kitchen placement contract."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hua.a3.kitchen_eval import TASK
from hua.a3.protocol import FivePointRequest
from hua.a3.transfer import KitchenTransfer, LostTarget, _triangulate


class TransferTests(unittest.TestCase):
    def test_triangulate_and_reject_ambiguous_view(self):
        target = np.array([1.0, 0.3, 0.7])
        rays = []
        for x in (0, 0.5):
            origin = np.array([x, 0, 1.2])
            direction = target - origin
            rays.append((origin, direction / np.linalg.norm(direction)))
        np.testing.assert_allclose(_triangulate(rays), target)
        with self.assertRaises(LostTarget):
            _triangulate([rays[0], rays[0]])

    def test_lost_grasp_aborts_before_transport(self):
        obs = {
            "state_version": 8,
            "frame_in_start_xy_yaw_deg": [3.12, 0.0, 0.0],
            "left_tcp_xyz": [0.46, 0.16, 1.2],
            "left_jaw_width": 0.001,
            "grip": 1,
        }
        req = FivePointRequest(
            "", json.dumps({"task": TASK, "observation": obs, "history": []}), ()
        )
        decision = json.loads(KitchenTransfer().respond(req))
        self.assertEqual(decision["action"], {"type": "abort", "state_version": 8})

    def test_missing_red_can_stops_visual_approach(self):
        from io import BytesIO

        from PIL import Image

        blank = BytesIO()
        Image.new("RGB", (640, 480), "gray").save(blank, format="PNG")
        obs = {
            "state_version": 2,
            "grip": 0,
            "left_jaw_width": 0.114,
            "left_tcp_xyz": [0.12, 0.28, 0.7],
            "frame_in_start_xy_yaw_deg": [2.49, 0, 0],
            "cameras": [{"name": "head"}],
        }
        req = FivePointRequest(
            "", json.dumps({"task": TASK, "observation": obs, "history": []}), (blank.getvalue(),)
        )
        decision = json.loads(KitchenTransfer().respond(req))
        self.assertEqual(decision["action"]["type"], "abort")
        self.assertIn("红罐", decision["progress"])

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "needs A3 renderer")
    def test_transfer_from_rgb_and_fresh_physics(self):
        from hua.a3.runtime import simulate, verify_episode

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "episode"
            result = simulate(
                KitchenTransfer(), folder, motion="natural", limit=KitchenTransfer.budget
            )
            self.assertEqual(
                (result["requests"], result["model_calls"], result["rejected"]), (15, 0, 0)
            )
            self.assertTrue(result["strict"], result)
            report = verify_episode(folder)
            self.assertEqual(report["evaluated_goal"], TASK)
            self.assertTrue(report["passed"] and report["placement_complete"])
            self.assertTrue(all(report["checks"].values()) and all(report["quality"].values()))
            self.assertGreater(report["object_m"], 2)
