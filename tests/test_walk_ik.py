"""Independent gait and arm IK regressions. Never call a model service."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from hua.a3.five_point import Frame, _interpolate, packet, plan
from hua.a3.profile import GROUNDED_WALK, SYSTEM, WALK_SYSTEM
from hua.a3.protocol import Decisions
from hua.a3.walk_ik import WalkIK, gait


class GaitTests(unittest.TestCase):
    def test_support_and_landing(self):
        start = np.zeros((5, 7))
        start[:, 3] = 1
        start[:, 2] = [1.06, 0.88, 0.88, 0.06736, 0.06736]
        start[:, 1] = [0, 0.27, -0.27, 0.129, -0.129]
        end = start.copy()
        end[:, 1] -= 0.32
        poses = _interpolate(start, end, 166, 5, "alternate")
        task, _, _, left = gait(poses, 5, 22)
        self.assertEqual(task.shape, ((166 + 22) * 5 + 1, 14))
        np.testing.assert_allclose(left[[0, -1]], 0.5)
        np.testing.assert_allclose(left[task[:, 8] > 0.068], 0)
        np.testing.assert_allclose(left[task[:, 11] > 0.068], 1)
        np.testing.assert_allclose(task[-1, 6:12].reshape(2, 3)[:, :2], end[3:, :2])
        self.assertGreater(task[:, 8].max(), 0.086)
        self.assertGreater(task[:, 11].max(), 0.086)

    def test_backend_specific_timing(self):
        self.assertFalse(Decisions(system=SYSTEM).walk_ik)
        self.assertTrue(Decisions(system=WALK_SYSTEM).walk_ik)
        self.assertNotIn("SONIC", WALK_SYSTEM)

    def test_visual_evidence_is_bounded_and_versioned(self):
        raw = json.dumps(
            {"action": {"type": "other"}, "progress": "look again", "evidence": "x" * 600}
        )
        old, current = Decisions(system=WALK_SYSTEM), Decisions(system=GROUNDED_WALK)
        for controller in (old, current):
            self.assertEqual(controller.submit(raw, None)[0], "rejected")
        self.assertNotIn("evidence", old.history[-1])
        self.assertEqual(current.history[-1]["evidence"], "x" * 480)
        self.assertTrue(current.walk_ik)


@unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "requires A3")
class WalkIKTests(unittest.TestCase):
    def test_pad_update_only_changes_contact_impedance(self):
        from hua.a3 import gripper
        from hua.a3.geometry import SEED
        from hua.a3.model import recorded_kitchen

        old = recorded_kitchen({"seed": SEED})
        new = recorded_kitchen({"seed": SEED, "pad_model": gripper.FIRM})
        ids = np.flatnonzero((old.geom_solimp != new.geom_solimp).any(axis=1))
        self.assertEqual(
            {old.geom(i).name for i in ids},
            {f"{side}_pad_{n}" for n in (1, 2) for side in ("left", "right")},
        )
        for field in ("geom_size", "geom_friction", "geom_solref", "actuator_ctrlrange"):
            np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
        self.assertTrue((new.geom_solimp[ids, 0] > old.geom_solimp[ids, 0]).all())
        with self.assertRaisesRegex(ValueError, "contact model"):
            recorded_kitchen({"seed": SEED, "pad_model": "unknown"})

    def test_lateral_travel_with_raised_arm(self):
        from hua.a3.model import kitchen

        sim = WalkIK(kitchen())
        sim.hold(90)
        start = sim.read()[0].copy()
        pose = packet(Frame.at(sim.ref).local(sim.ref))
        pose["left_wrist"] = [0.32, 0.281, 1.444, 0, 63, 0]
        action = dict(
            type="five_point", state_version=1, grip=0, duration_s=2, support="both", **pose
        )
        sim.execute(plan(action, 1, sim.ref, walk_ik=True))
        before = sim.read()
        for point in pose.values():
            point[1] -= 2.08
        action.update(state_version=2, support="alternate", duration_s=7, **pose)
        path = plan(action, 2, sim.ref, walk_ik=True)
        callbacks = []
        sim.execute(path, on_progress=lambda _, i, n: callbacks.append((i, n)))
        self.assertEqual(callbacks, [(138, 686)])
        after = sim.read()
        self.assertAlmostEqual(after[0, 1] - before[0, 1], -2.08, delta=0.045)
        self.assertAlmostEqual(after[0, 0], start[0], delta=0.05)
        self.assertAlmostEqual(after[1, 2], 1.444, delta=0.035)
        self.assertGreater(after[0, 2], 1.0)

    def test_demo_reintegrates_without_policy(self):
        from hua.a3.runtime import demo, verify_episode

        with (
            tempfile.TemporaryDirectory() as folder,
            patch("hua.a3.sonic.controller.Policy", side_effect=AssertionError("unexpected SONIC")),
        ):
            out = Path(folder) / "demo"
            summary = demo(out, backend="walk-ik", motion="natural")
            self.assertEqual(summary["controller"], "walk-ik")
            self.assertEqual(summary["model_calls"], 0)
            self.assertTrue(verify_episode(out)["exercise_passed"])
            with np.load(out / "physics.npz") as data:
                self.assertNotIn("sonic_obs", data)
                self.assertEqual(len(data["gait"]) * 20, len(data["ctrl"]))
            path = out / "scene.json"
            scene = json.loads(path.read_bytes())
            self.assertNotIn("checkpoint", scene)
            from PIL import Image

            from hua.a3 import gripper

            self.assertEqual(scene["pad_model"], gripper.FIRM)
            first = json.loads((out / "public/trace.json").read_text())["turns"][0]
            cameras = first["input"]["observation"]["cameras"]
            self.assertEqual([c["size_px"] for c in cameras], [[640, 480], [640, 480], [1152, 864]])
            for c, key in zip(cameras, first["rgb_sha256"], strict=True):
                with Image.open(out / "public/media" / (key + ".png")) as im:
                    self.assertEqual(list(im.size), c["size_px"])
                k = np.array(c["K"])
                np.testing.assert_allclose(2 * k[:2, 2] + 1, c["size_px"])
            self.assertAlmostEqual(cameras[-1]["K"][1][1], 864 / (2 * np.tan(np.deg2rad(35))))
            path.write_text(json.dumps({**scene, "pad_model": gripper.STANDARD}))
            with self.assertRaisesRegex(ValueError, "pad model"):
                verify_episode(out)
            scene["controller"] = "sonic"
            path.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError, "controller"):
                verify_episode(out)
