"""Skydive's grammar and transformations require no scene or model requests."""

import copy
import math
import unittest
from importlib.util import find_spec

from hua.a3.skydive_commands import build_action, capabilities, jog, parse_line


def command(text):
    (result,) = parse_line(text)
    return result


class Grammar(unittest.TestCase):
    def test_units_suffix_and_original_input(self):
        commands = parse_line(" f+50 | a -5 .5 | T-90 | l 10 2 -5 0 15 -5 c | abort 失去视野 ")
        self.assertEqual([c.op for c in commands], ["F", "A", "T", "L", "ABORT"])
        self.assertEqual(commands[1].args, (-5, 0.5))
        self.assertEqual(commands[3].args, (10, 2, -5, 0, 15, -5))
        self.assertEqual(commands[3].grip, 1)
        self.assertEqual(commands[3].text, "l 10 2 -5 0 15 -5 c")
        self.assertEqual(commands[4].reason, "失去视野")
        self.assertEqual(command("R1 2 3 O").grip, 0)
        self.assertEqual(command("rc").grip, 1)
        self.assertIsNone(command("L 0 0 0").grip)

    def test_malformed_lines_never_return_a_prefix(self):
        for text in (
            None,
            "",
            "|",
            "T1 |",
            "F1||S0",
            "T1|L 1 2",
            "END | F10",
            "ABORT stop|LC",
            "ABORT",
            "ABORT " + "a" * 513,
            "F1|" * 8 + "END",
            "S",
            "Q",
            "T -",
            "F1e2",
            "A NaN 3",
            "F" + "9" * 400,
            "T -INF",
            "F3.2.3",
            "F５",
            "F1\n",
            "L 0 0\r0",
            "S1;F10",
            "A 1 2 3",
            "R 0 1 2 3",
            "L 1 2 3 C O",
            "LC 1",
            "F1\0",
            "F1\u2028T2",
            "END now",
            "L 0 1 2 +",
            "LC | exec('a')",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_line(text)

    def test_jog(self):
        for key, expected in zip(
            "wsadqeikjluocv",
            [
                "A 2 0",
                "A -2 0",
                "A 0 2",
                "A 0 -2",
                "T5",
                "T-5",
                "R 2 0 0",
                "R -2 0 0",
                "R 0 2 0",
                "R 0 -2 0",
                "R 0 0 2",
                "R 0 0 -2",
                "RC",
                "RO",
            ],
            strict=True,
        ):
            self.assertEqual(command(jog(key, 2, "R")), command(expected))
        self.assertEqual(jog("U", 1, "L"), "L 0 0 0.5")
        self.assertEqual(jog("E", 3, "L"), "T-15")
        for args in (("F", 1, "L"), ("W", True, "L"), ("U", 4, "R"), ("V", 1, "Z")):
            with self.assertRaises(ValueError):
                jog(*args)

    def test_capabilities_and_terminals(self):
        for controller in ("sonic",):
            limits = capabilities(controller)
            self.assertEqual(limits["right_wrist"], controller == "sonic")
            self.assertFalse(limits["right_grip"])
            state = {"state_version": 8}
            abort = build_action(command("ABORT blocked"), state, controller)
            expected = {"type": "abort", "state_version": 8}

            self.assertEqual(abort, expected)
            self.assertEqual(
                build_action(command("END"), state, controller), {"type": "finish", **state}
            )
            for text in ("RC", "RO", "R 0 0 3 C", "R 5 0 0 1 2 3 O"):
                with self.assertRaises(ValueError):
                    build_action(command(text), state, controller)
            for version in (0, -1, True, 1.0, None):
                with self.assertRaises(ValueError):
                    build_action(command("END"), {"state_version": version}, controller)


@unittest.skipUnless(find_spec("scipy") and find_spec("numpy"), "install the a3 extra")
class A3Commands(unittest.TestCase):
    def setUp(self):
        self.reference = {
            "pelvis": [0, 0, 1.069, 0, 0, 0],
            "left_wrist": [0.1, 0.2, 0.98, 16, 44, 0],
            "right_wrist": [0.1, -0.2, 0.98, -16, 44, 0],
            "left_ankle": [0, 0.129, 0.06736, 0, 0, 0],
            "right_ankle": [0, -0.129, 0.06736, 0, 0, 0],
        }
        self.observation = {
            "state_version": 9,
            "reference": self.reference,
            "grip": 0,
            "left_tcp_xyz": [0.11, 0.417, 0.99],
            "left_tcp_offset": [0.207, 0, 0],
            "right_tcp_offset": [0.207, 0, 0],
            "measured": {
                "left_wrist": [0.11, 0.21, 0.99, 0, 0, 90],
                "right_wrist": [0.12, -0.21, 0.98, 0, 0, 0],
            },
        }

    def action(self, text, **kwargs):
        import numpy as np

        from hua.a3.five_point import POINTS, decode_pose, plan

        original = copy.deepcopy(self.observation)
        a = build_action(command(text), self.observation, "sonic", **kwargs)
        self.assertEqual(self.observation, original)
        path = plan(a, 9, decode_pose(np.array([self.reference[key] for key in POINTS])))
        self.assertEqual(path.steps > 0, a["support"] == "alternate")
        return a

    def test_rigid_body_transform_and_squat(self):
        import numpy as np

        forward = self.action("F50")
        adjust = self.action("A -5 3")
        turn = self.action("T-90")
        squat = self.action("S9.7", standing_z=1.069)
        for key, pose in self.reference.items():
            x, y, z = pose[:3]
            np.testing.assert_allclose(forward[key][:3], [x + 0.5, y, z])
            np.testing.assert_allclose(adjust[key][:3], [x - 0.05, y + 0.03, z])
            np.testing.assert_allclose(turn[key][:3], [y, -x, z], atol=1e-12)
            self.assertEqual(turn[key][5], -90)
            if "ankle" in key:
                self.assertEqual(squat[key], pose)
            else:
                self.assertAlmostEqual(squat[key][2], pose[2] - 0.097)
        self.assertEqual(capabilities("sonic", standing_z=1.01)["squat_cm"], 9)
        with self.assertRaises(ValueError):
            self.action("S16", standing_z=1.069)
        for key in self.reference:
            self.reference[key] = squat[key]
        self.assertEqual(self.action("S5", standing_z=1.069)["pelvis"][2], 1.019)
        self.assertEqual(self.action("S0", squat_m=0.097)["pelvis"][2], 1.069)

    def test_wrist_from_measured_tcp_and_unchanged_references(self):
        import numpy as np
        from scipy.spatial.transform import Rotation

        TCP = self.observation["left_tcp_offset"]

        left = self.action("L 1 0 0 15 0 0 C")
        wrist = left["left_wrist"]
        rotation = Rotation.from_euler("xyz", wrist[3:], degrees=True)
        tcp = wrist[:3] + rotation.apply(TCP)
        np.testing.assert_allclose(tcp, [0.12, 0.417, 0.99])
        self.assertAlmostEqual(rotation.apply([1, 0, 0])[2], math.sin(math.radians(15)))
        self.assertEqual(left["grip"], 1)
        self.assertEqual(left["support"], "both")
        right = self.action("R 5 0 10")
        np.testing.assert_allclose(right["right_wrist"], [0.17, -0.21, 1.08, 0, 0, 0])
        close = self.action("LC")
        for key, pose in self.reference.items():
            self.assertEqual(close[key], pose)
            if key != "left_wrist":
                self.assertEqual(left[key], pose)
            if key != "right_wrist":
                self.assertEqual(right[key], pose)
