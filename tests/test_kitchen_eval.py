"""Offline tests of the kitchen handoff criteria without an online model or renderer."""

import json
import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("mujoco") and find_spec("numpy"), "install the a3 extra")
class KitchenEvaluationTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        from hua.a3.kitchen_eval import _Trace

        # The gripper lifts at 100 ms, carries until 900 ms, then opens on
        # the upper shelf. The last 500 intervals begin at 1,000 ms.
        t = self.trace = _Trace(1501)
        t.base[:] = (0, 0, 0.8)
        t.base[:, 0] = np.clip((np.arange(1501) - 100) / 1000, 0, 0.8)
        t.com[:] = t.base + (0.3, 0, 0.2)
        t.axis[:] = (0, 0, 1)
        t.velocity.fill(0)
        t.up.fill(1)
        t.yaw.fill(0)
        t.source[:100] = 1
        t.external[:100] = 1
        t.opposed[100:900] = True
        t.hand[100:950] = 1
        t.target[900:] = 1
        t.external[900:] = 1
        t.margin[:] = t.base[:, 0] - 0.70
        t.clearance[:] = 0.1
        t.opened[950:] = True
        t.gap[1000:] = 0.02

    def score(self, changes=(80, 920), outcome="finish", window=True):
        from hua.a3.kitchen_eval import _score

        return _score(self.trace, changes, outcome, window, 1.0)

    def test_one_unbroken_carry_and_measured_release(self):
        report = self.score()
        self.assertTrue(report["passed"])
        self.assertEqual(report["held_ms"], 800)
        self.assertFalse(self.score(outcome="abort")["placement_complete"])
        self.assertFalse(self.score(window=False)["placement_complete"])
        self.assertFalse(self.score((80,))["placement_complete"])
        self.assertFalse(self.score((80, 970))["placement_complete"])  # unrelated open
        self.trace.opened[:] = False
        self.assertFalse(self.score()["checks"]["transport_to_target"])

    def test_cannot_combine_two_carries(self):
        self.trace.external[500] = 0.1
        self.assertFalse(self.score()["checks"]["sustained_transport"])
        self.trace.external[500] = 0
        self.trace.com[:, 0] *= -1
        self.assertFalse(self.score()["checks"]["sustained_transport"])

    def test_final_window_includes_both_endpoints(self):
        for key, field, k, value in (
            ("inside", "margin", 1000, -0.001),
            ("supported", "target", 1500, 0.79),
            ("stable", "velocity", 1000, (0, 0, 0, 0.02, 0, 0)),
            ("hand_open", "opened", 1500, False),
        ):
            with self.subTest(key=key):
                array = getattr(self.trace, field)
                old = array[k].copy()
                array[k] = value
                self.assertFalse(self.score()["checks"][key])
                array[k] = old

    def test_quality_is_stricter_than_the_placement_goal(self):
        self.trace.gap[-1] = 0.019
        report = self.score()
        self.assertTrue(report["placement_complete"])
        self.assertFalse(report["quality"]["hand_clear"])
        self.assertFalse(report["passed"])
        self.trace.gap[-1] = 0.03
        self.trace.other[-1] = 0.01
        report = self.score()
        self.assertTrue(report["placement_complete"])
        self.assertFalse(report["quality"]["independent_support"])
        self.assertFalse(report["passed"])

    def test_time_and_rejected_grip_command(self):
        from hua.a3.kitchen_eval import _changes

        reply = json.dumps({"action": {"type": "five_point", "grip": 1}})
        row = {
            "at_ms": 1800,
            "end_ms": 2300,
            "result": "accepted",
            "reply": reply,
            "grip_at_ms": 2300,
        }
        with self.assertRaisesRegex(ValueError, "timestamp"):
            _changes([row])
        row["end_ms"] = 2800
        self.assertEqual(_changes([row]), [500])
        row["result"] = "rejected"
        self.assertEqual(_changes([row]), [])
