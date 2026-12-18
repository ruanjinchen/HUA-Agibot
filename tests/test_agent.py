"""Exercise the public interface without a physics engine or model service."""

import copy
import json
import math
import unittest
from pathlib import Path

from hua import Agent, Rejected, profile, run, schema
from hua.action import canonical, decode, validate
from hua.memory import Memory
from hua.replay import verify

HERE = Path(__file__).resolve().parents[1]
RGB = (b"head", b"wrist", b"side")


def trace(body="r2v2"):
    return json.loads((HERE / "examples" / "S6-D-T6" / (body + ".json")).read_bytes())


def state(body="r2v2", i=0):
    return trace(body)["turns"][i]["input"]["observation"]


def reply(command="finish", version=1, **extra):
    return json.dumps(
        {
            "action": dict(type=command, state_version=version, **extra),
            "evidence": "Current view.",
            "progress": "Checking.",
            "landmarks": [],
        }
    )


class TraceTests(unittest.TestCase):
    def test_archived_trace(self):
        for body, n, rejections in [("r2v2", 9, [])]:
            with self.subTest(body=body):
                rows = verify(trace(body))
                self.assertEqual(len(rows), n)
                self.assertEqual(
                    [r["round"] for r in rows if r["status"] == "rejected"], rejections
                )
                self.assertEqual(rows[-1]["status"], "finish")

    def test_modified_prompt_and_reply(self):
        for field in ("task", "reply"):
            with self.subTest(field=field):
                data = trace()
                if field == "task":
                    data["task"] += " Different."
                else:
                    data["turns"][0]["reply"] += " "
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    verify(data)

    def test_incomplete_episode(self):
        data = trace()
        data["turns"].pop()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            verify(data)

    def test_independent_driver_replays_recorded_response_stream(self):
        for body in ("r2v2",):
            with self.subTest(body=body):
                self.check_driver(body)

    def check_driver(self, body):
        data = trace(body)
        rows = iter(data["turns"])
        self.captures = 0
        self.executed = 0
        test = self

        class Rig:
            def observe(self):
                test.captures += 1
                return data["turns"][test.calls]["input"]["observation"], RGB

            def respond(self, req):
                self.current = next(rows)
                test.calls += 1
                test.assertEqual(req.rgb, RGB)
                payload = json.loads(req.payload)
                test.assertEqual(payload["task"], data["task"])
                test.assertEqual(payload["remaining"], data["limit"] - test.calls + 1)
                return self.current["reply"]

            def execute(self, action):
                test.assertEqual(action, json.loads(self.current["reply"])["action"])
                if self.current["error"]:
                    raise Rejected(self.current["error"])
                test.executed += 1

        rig = Rig()
        self.calls = 0
        result = run(rig, rig, body=body, task=data["task"], limit=data["limit"])
        self.assertEqual(result, "finish")
        self.assertEqual(self.captures, self.executed + 1)
        self.assertEqual(self.calls, len(data["turns"]))


class InterfaceTests(unittest.TestCase):
    def test_projection(self):
        for body in ("r2v2",):
            s = state(body)
            s["object_xyz"] = "PRIVATE"
            s["cameras"][1]["segmentation"] = "PRIVATE"
            s["grip"]["force"] = "PRIVATE"
            agent = Agent(body, "Inspect both sides.", 3)
            agent.capture(s)
            self.assertNotIn("PRIVATE", agent.payload())
            self.assertEqual(
                set(json.loads(agent.payload())),
                {"task", "body", "observation", "memory", "error", "remaining"},
            )

    def test_camera_order_and_telemetry(self):
        s = state()
        s["cameras"].reverse()
        with self.assertRaises(ValueError):
            Agent("r2v2", "Observe.", 1).capture(s)
        s = state()
        s["joints_rad"][0] = math.inf
        with self.assertRaises(ValueError):
            Agent("r2v2", "Observe.", 1).capture(s)

    def test_rejected_payload_does_not_leak_text(self):
        agent = Agent("r2v2", "Test.", 2)
        agent.capture(state())
        bad = reply("forward", distance_m=0.2, frame="base_at_obs", debug="PRIVATE")
        self.assertEqual(agent.submit(bad, self.fail), "rejected")
        self.assertNotIn("PRIVATE", agent.payload())
        self.assertEqual(agent.version, 1)
        self.assertEqual(agent.remaining, 1)
        self.assertEqual(agent.submit(reply(version=2), self.fail), "rejected")
        self.assertEqual(agent.outcome, "request_limit")
        with self.assertRaises(RuntimeError):
            agent.submit(reply(), self.fail)

    def test_backend_cannot_leak_diagnostics_or_mutate_memory(self):
        a = Agent("r2v2", "Move.", 3)
        a.capture(state())
        packet = reply("forward", frame="base_at_obs", distance_m=0.25)

        def reject(_):
            raise Rejected("PRIVATE")

        a.submit(packet, reject)
        self.assertEqual(a.error, "format")
        self.assertNotIn("PRIVATE", a.payload())
        a.submit(packet, lambda act: act.update(private="PRIVATE"))
        a.capture(state(i=1))
        self.assertNotIn("PRIVATE", a.payload())

    def test_execution_exception_is_not_retried(self):
        agent = Agent("r2v2", "Test.", 2)
        agent.capture(state())

        def fail(_):
            raise RuntimeError("mid-segment")

        with self.assertRaisesRegex(RuntimeError, "mid-segment"):
            agent.submit(reply("forward", frame="base_at_obs", distance_m=0.1), fail)
        self.assertEqual(agent.outcome, "interrupted")
        with self.assertRaises(RuntimeError):
            agent.submit(reply(), self.fail)

    def test_output_envelope(self):
        bad = [
            reply().replace('"finish"', '"finish", "type": "finish"'),
            reply(version=True),
            reply("forward", distance_m=float("nan")),
            "[]",
            "{}",
        ]
        for raw in bad:
            with self.assertRaises(Rejected):
                decode(raw)

    def test_action_schema_matches_bodies(self):
        for name in ("a3", "r2v2"):
            body = profile(name)
            kinds = {
                a["properties"]["type"]["enum"][0]
                for a in schema(body)["properties"]["action"]["anyOf"]
            }
            self.assertEqual(kinds, set(body["actions"]))
            self.assertEqual("posture" in kinds, name == "r2v2")
            self.assertEqual("five_point" in kinds, name == "a3")
        with self.assertRaises(ValueError):
            profile("../r2v2")

    def test_motion_bounds(self):
        o = state(i=3)
        motion = json.loads(trace()["turns"][3]["reply"])["action"]
        for key, val in [
            ("duration_s", 0.21),
            ("duration_s", 5.02),
            ("quat_wxyz", [0] * 4),
            ("grip", False),
            ("xyz_m", [1, 2]),
            ("grip", 2),
        ]:
            action = copy.deepcopy(motion)
            action["actions"][0][key] = val
            with self.assertRaises(Rejected):
                validate(action, profile("r2v2"), o)

    def test_landmarks_transform_expire_and_reset(self):
        memory = Memory()
        d = decode(reply())
        d["landmarks"] = [{"label": "point", "xyz_m": [1, 0, 0], "confidence": 0.8}]
        memory.accept(d, 1)
        transform = [[0, -1, 0, 2], [1, 0, 0, 3], [0, 0, 1, 4], [0, 0, 0, 1]]
        memory.advance(transform, 2)
        self.assertEqual(memory.public()["landmarks"][0]["xyz_m"], [2, 4, 4])
        memory.advance(transform, 8)
        self.assertEqual(memory.public()["landmarks"], [])
        self.assertEqual(
            canonical(Memory().public()), canonical(trace()["turns"][0]["input"]["memory"])
        )
