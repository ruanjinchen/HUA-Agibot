"""Exercise the A3-fast observation and the actual offline simulator."""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

from hua.a3.protocol import Decisions


class VersionTests(unittest.TestCase):
    def test_rejections_never_advance_state(self):
        decisions = Decisions()
        invalid = {"action": {"type": "finish", "state_version": 7}, "evidence": "", "progress": ""}
        for raw in ("bad", json.dumps(invalid)):
            result, error, path = decisions.submit(raw, None)
            self.assertEqual(result, "rejected")
            self.assertTrue(error)
            self.assertIsNone(path)
            self.assertEqual(decisions.version, 1)
        invalid["action"]["state_version"] = 1
        self.assertEqual(decisions.submit(json.dumps(invalid), None), ("finish", None, None))


@unittest.skipUnless(find_spec("onnxruntime"), "requires A3 dependencies")
class PolicyTests(unittest.TestCase):
    def test_history_order_clipping_and_motor_conversion(self):
        import numpy as np

        from hua.a3.sonic.policy import DEFAULT, SCALE, TO_LAB, Policy

        p = Policy.__new__(Policy)
        p.history = None
        p.action = np.zeros(29, dtype=np.float32)
        p.model = Mock()
        raw = np.arange(-28, 29, 2, dtype=np.float32)
        p.model.run.return_value = [raw[None]]
        q = np.arange(290).reshape(10, 29)
        ref = (q, -q, np.tile(np.eye(3), (10, 1, 1)))
        target, out = p.step(np.eye(3), [1, 2, 3], DEFAULT, q[0], *ref)
        np.testing.assert_array_equal(raw, out)
        np.testing.assert_allclose(((target - DEFAULT) / SCALE)[TO_LAB], np.clip(raw, -20, 20))
        data = p.model.run.call_args.args[1]["obs_dict"]
        self.assertEqual(data.shape, (1, 1570))
        self.assertEqual(data.dtype, np.float32)
        np.testing.assert_array_equal(data[0, :290], q[:, TO_LAB].ravel())
        np.testing.assert_array_equal(data[0, 290:580], -q[:, TO_LAB].ravel())
        np.testing.assert_array_equal(data[0, 580:640], np.tile([1, 0, 0, 1, 0, 0], 10))
        np.testing.assert_array_equal(data[0, 640:670], np.tile([1, 2, 3], 10))
        np.testing.assert_array_equal(data[0, -320:-30], 0)
        p.step(np.eye(3), [4, 5, 6], DEFAULT, q[1], *ref)
        np.testing.assert_array_equal(p.packet[664:670], [1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(p.packet[-59:-30], np.clip(raw, -20, 20))
        np.testing.assert_array_equal(p.packet[-30:], np.tile([0, 0, -1], 10))


@unittest.skipUnless(os.environ.get("HUA_TEST_A3") == "1", "needs A3 renderer")
class ExerciseTests(unittest.TestCase):
    def test_offline_exercise_and_independent_replay(self):
        import numpy as np

        from hua.a3.demo import TASK
        from hua.a3.runtime import demo, verify_episode

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "episode"
            result = demo(folder)
            self.assertTrue(result["exercise_passed"])
            self.assertEqual(
                (result["model_calls"], result["rejected"], result["requests"]), (0, 0, 6)
            )
            with np.load(folder / "physics.npz", allow_pickle=False) as data:
                self.assertEqual(data["ctrl"].shape, (18240, 31))
                self.assertEqual(data["raw"].shape, (912, 29))
                self.assertEqual(data["sonic_obs"].shape, (912, 1570))
            trace = json.loads((folder / "public" / "trace.json").read_bytes())
            for row in trace["turns"]:
                obs = row["input"]["observation"]
                self.assertFalse(set(obs) & {"qpos", "qvel", "object_pose", "contact_forces"})
            score = verify_episode(folder)
            self.assertEqual(score["evaluated_goal"], TASK)
            self.assertTrue(score["passed"] and all(score["exercise_checks"].values()))
            self.assertNotIn("placement_complete", score)
            scene = folder / "scene.json"
            scene.write_text(json.dumps({**json.loads(scene.read_bytes()), "checkpoint": "other"}))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                verify_episode(folder)
