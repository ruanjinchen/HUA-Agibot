"""Offline checks of HUA-5P reference projection. No tracking policy required."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("mujoco") and find_spec("scipy"), "requires A3 and SciPy")
class ReferenceIKTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):

        from hua.a3.model import BODY, fixture

        cls.model = fixture(tools=False).compile()
        from hua.a3.sonic.policy import DEFAULT
        cls.q0 = DEFAULT.copy()
        cls.indices = [cls.model.joint(name).qposadr[0] for name in BODY]

    def setUp(self):
        from hua.a3.sonic.ik import ReferenceIK

        self.ik = ReferenceIK(self.model, self.q0)

    def fk(self, q):
        import mujoco as mj
        import numpy as np

        from hua.a3.model import LINKS

        d = mj.MjData(self.model)
        d.qpos[self.indices] = q
        mj.mj_kinematics(self.model, d)
        return np.array([np.r_[d.body(name).xpos, d.body(name).xquat] for name in LINKS])

    def test_four_limbs_track_with_translated_and_rotated_pelvis(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        from hua.a3.five_point import quat, rot

        frame = Rotation.from_euler("xyz", [0.1, -0.12, 2.8])
        for u in np.linspace(0, 0.12, 16):
            local = self.fk(self.q0 + u * np.cos(np.arange(29)))
            world = np.c_[frame.apply(local[:, :3]) + [1, 2, 3], quat(frame * rot(local))]
            recovered = self.fk(self.ik.solve(world))
            np.testing.assert_allclose(recovered[:, :3], local[:, :3], atol=0.0005)
            self.assertLess((rot(recovered).inv() * rot(local)).magnitude().max(), 0.003)

    def test_saturation_and_lookahead_preserve_history(self):
        import numpy as np

        start = self.fk(self.q0)
        far = start.copy()
        far[1, :3] += 5
        q = self.ik.solve(far, seed=self.q0)
        self.assertTrue(np.all((self.ik.lo <= q) & (q <= self.ik.hi)))
        self.assertGreater(np.linalg.norm(q - self.q0), 0.1)
        np.testing.assert_array_equal(self.ik.solve(start), self.q0)

    def test_bad_input_does_not_change_warm_start(self):
        import numpy as np

        start = self.fk(self.q0)
        for value in (np.nan, np.inf, 0.0):
            invalid = start.copy()
            invalid[1, 3:] = value
            with self.assertRaises(ValueError):
                self.ik.solve(invalid)
        with self.assertRaises(ValueError):
            self.ik.solve(start[:-1])
        np.testing.assert_array_equal(self.ik.solve(start), self.q0)
