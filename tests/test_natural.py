import json
import os
import unittest

import numpy as np

from hua.a3.five_point import HZ, Path, _interpolate, ease
from hua.a3.natural import blend_velocity, gradual, join_velocity


class MotionTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((5, 7))
        self.a[:, 3] = 1
        self.a[:, 2] = [1.06, 0.89, 0.89, 0.067, 0.067]
        self.a[:, 1] = [0, 0.27, -0.27, 0.129, -0.129]
        self.b = self.a.copy()
        self.b[:, 0] += 0.6

    def walk(self):
        return _interpolate(self.a, self.b, 115, 5, "alternate", natural=True, swing=True)

    def test_swing_and_stationary_foot(self):
        p = self.walk()
        np.testing.assert_array_equal(p[[0, -1]], [self.a, self.b])
        np.testing.assert_array_equal(p[:24, 4], np.tile(self.a[4], (24, 1)))
        self.assertLess(p[23, 1, 0], p[23, 0, 0])
        self.assertGreater(p[23, 2, 0], p[23, 0, 0])
        self.assertLess(ease(0.001), 1.1e-8)

    def test_smooth_rebase(self):
        p = self.walk()
        p[:, :, 0] += 0.08
        end = p[-1].copy()
        gradual(Path(p, 5, 0, True), self.a)
        np.testing.assert_array_equal(p[0], self.a)
        np.testing.assert_array_equal(p[-1], end)
        self.assertLess(p[1, 0, 0], 0.001)
        np.testing.assert_allclose(p[:24, 4, :3], np.tile(self.a[4, :3], (24, 1)), atol=1e-10)

    def test_join_or_stop(self):
        p = self.walk()
        for delta in ([0, 0], [0, 0.6], [-0.6, 0], [0.1, 0]):
            self.assertIsNone(join_velocity(p, delta))
        velocity = join_velocity(p, [0.6, 0])
        q = p.copy()
        q[:, :, 0] += 0.6
        blend_velocity(p, velocity, incoming=False)
        blend_velocity(q, velocity, incoming=True)
        np.testing.assert_allclose(p[-1], q[0])
        for step in (p[-1] - p[-2], q[1] - q[0]):
            np.testing.assert_allclose(step[0, :3] * HZ, velocity, atol=0.01)

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "requires A3")
    def test_impossible_wrist_rejected_before_physics(self):
        from hua.a3.five_point import Frame, packet
        from hua.a3.model import kitchen
        from hua.a3.natural import proprio
        from hua.a3.profile import NATURAL_SYSTEM
        from hua.a3.protocol import Decisions
        from hua.a3.sonic.controller import SonicPlant

        robot = SonicPlant(kitchen(), natural=True)
        frame = Frame.at(robot.ref)
        obs = proprio(robot, frame)
        obs["grip"] = 0
        self.assertGreater(obs["a3"]["neutral_xyz_extent_m"][2], 1.6)
        self.assertEqual(len(obs["joint_rad"]), 29)
        decisions = Decisions(system=NATURAL_SYSTEM)
        decisions.request("伸手", 1, obs, ())
        poses = packet(frame.local(robot.ref))
        poses["left_wrist"] = [1.2, 0.2, 1.25, 0, 0, 0]
        raw = json.dumps(
            {
                "action": dict(
                    type="five_point",
                    state_version=1,
                    support="both",
                    duration_s=2,
                    grip=0,
                    **poses,
                ),
                "evidence": "",
                "progress": "",
            }
        )
        result, reason, path = decisions.submit(raw, robot.ref)
        self.assertEqual(result, "rejected")
        self.assertIn("wrist IK gap", reason)
        self.assertIsNone(path)
        self.assertEqual((decisions.version, robot.ms), (1, 0))

    def test_gripper_rises_before_extension(self):
        from hua.a3.five_point import _lift_first, _lifting_wrists

        b = self.a.copy()
        b[1, :3] += [0.20, -0.10, 0.21]
        poses = _interpolate(self.a, b, 75, 0, "both", natural=True)
        wrists = list(_lifting_wrists(self.a, b, {}))
        self.assertEqual(wrists, [1])
        _lift_first(poses, self.a, b, wrists)
        np.testing.assert_allclose(poses[30, 1, :2], self.a[1, :2])
        self.assertGreater(poses[30, 1, 2], b[1, 2])
        np.testing.assert_array_equal(poses[-1], b)

    def test_rtc_shortens_only_translation(self):
        from hua.a3.continuous import bounded_delta, segment
        from hua.a3.five_point import packet
        from hua.a3.protocol import Decisions

        a = self.a.copy()
        a[0, 2] = 1.06
        obs = {"reference": packet(a), "grip": 0, "state_version": 1}
        decisions = Decisions()
        decisions.request("walk", 1, obs, ())
        result, error, path = decisions.submit(segment(obs, [2.4, 0]), a, walk_limit=1.2)
        self.assertEqual(result, "accepted", error)
        self.assertAlmostEqual(path.poses[-1, 0, 0], 1.2)
        self.assertAlmostEqual(decisions.history[-1]["action"]["pelvis"][0], 1.2)
        np.testing.assert_allclose(bounded_delta([1.8, -1.35], 1.2), [0.96, -0.72])
