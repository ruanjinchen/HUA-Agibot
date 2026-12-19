"""Task-independent tests for multi-joint reaches and carrying."""

import os
import unittest

import numpy as np

from hua.a3.five_point import Frame, _interpolate, decode_pose, rot
from hua.a3.humanlike import carry, free_arms, reach
from hua.a3.profile import GROUNDED_NATURAL, HUMANLIKE_SONIC, HUMANLIKE_WALK


class HumanlikeTests(unittest.TestCase):
    def setUp(self):
        self.a = np.zeros((5, 7))
        self.a[:, 3] = 1
        self.a[:, 2] = [1.06, 0.89, 0.89, 0.067, 0.067]
        self.a[:, 1] = [0, 0.27, -0.27, 0.129, -0.129]
        self.obs = {"grip": 0, "left_tcp_offset": [0.21, 0, 0], "right_tcp_offset": [0.21, 0, 0]}

    def test_prompt_preserves_grasp_choice(self):
        for text in ("Approach above the target", "keep the grasp steady relative to the torso"):
            self.assertIn(text, GROUNDED_NATURAL)
            for system in (HUMANLIKE_WALK, HUMANLIKE_SONIC):
                self.assertNotIn(text, system)
                self.assertIn("side, oblique and overhead", system)

    def test_pinch_path_leads_with_lift_and_keeps_goals(self):
        b = self.a.copy()
        b[1] = decode_pose(np.array([[0.32, 0.27, 1.24, 0, 30, 0]]))[0]
        poses = _interpolate(self.a, b, 100, 0, "both", natural=True)
        reach(poses, self.a, b, self.obs)
        tcp = poses[:, 1, :3] + rot(poses[:, 1]).apply(self.obs["left_tcp_offset"])
        np.testing.assert_array_equal(poses[[0, -1]], [self.a, b])
        np.testing.assert_allclose(poses[:, 2], np.tile(self.a[2], (101, 1)), atol=1e-12)
        self.assertGreater(tcp[50, 2], (tcp[0, 2] + tcp[-1, 2]) / 2)
        self.assertGreater(tcp[50, 0], tcp[0, 0])
        self.assertTrue((np.diff(tcp[:, [0, 2]], axis=0) > -1e-10).all())
        self.assertLess(np.linalg.norm(tcp[1] - tcp[0]), 1e-4)

    def test_independent_swing_and_provider_selected_retraction(self):
        self.a[1, 0] = 0.34
        self.obs["grip"] = 1
        b = self.a.copy()
        b[:, 0] += 0.75
        body = Frame.at(b).local(b)
        arms = free_arms(self.a, body, self.obs, 1)
        self.assertEqual(arms, [2])
        p = _interpolate(self.a, b, 225, 6, "alternate", natural=True, free=arms)
        before = p.copy()
        carry(p, self.a, body, self.obs)
        np.testing.assert_array_equal(p, before)
        np.testing.assert_allclose(p[:, 1, 0] - p[:, 0, 0], 0.34)
        self.assertGreater(np.ptp(p[:, 2, 0] - p[:, 0, 0]), 0.035)
        b[1, 0] -= 0.15
        body = Frame.at(b).local(b)
        p = _interpolate(self.a, b, 225, 6, "alternate", natural=True, free=arms)
        carry(p, self.a, body, self.obs)
        np.testing.assert_array_equal(p[[0, -1]], [self.a, b])
        self.assertAlmostEqual(p[110, 1, 0] - p[110, 0, 0], 0.19)
        np.testing.assert_array_equal(p[:, 2:], before[:, 2:])
        body[2, 0] += 0.1
        self.assertEqual(free_arms(self.a, body, self.obs, 1), [])

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "requires A3")
    def test_elbow_cost_respects_wrist_and_joint_limits(self):
        import mujoco as mj

        from hua.a3.model import fixture, kitchen
        from hua.a3.sonic.ik import ReferenceIK
        from hua.a3.sonic.policy import DEFAULT
        from hua.a3.walk_ik import WalkIK

        robot = WalkIK(kitchen(), humanlike=True)
        target = robot.ref.copy()
        target[1] = decode_pose(np.array([[0.20, 0.26, 1.12, 0, 35, 0]]))[0]
        offsets = []
        for new in (False, True):
            ik = ReferenceIK(fixture(tools=False).compile(), DEFAULT, humanlike=new)
            for _ in range(20):
                q = ik.solve(target)
            self.assertTrue(((ik.lo <= q) & (q <= ik.hi)).all())
            d = ik.data
            d.qpos[ik.q] = q
            mj.mj_kinematics(ik.model, d)
            error = d.xpos[ik.links[0]] - ik.origin - (target[1, :3] - target[0, :3])
            self.assertLess(np.linalg.norm(error), 0.002)
            offsets.append(
                d.joint("left_elbow_joint").xanchor - d.joint("left_shoulder_roll_joint").xanchor
            )
        self.assertLess(offsets[1][2], offsets[0][2])
        self.assertLess(abs(offsets[1][1]), abs(offsets[0][1]))
