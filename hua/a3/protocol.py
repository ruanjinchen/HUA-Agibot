"""HUA-5P decision envelope shared by the live loop and the verifier."""

import json
from collections import deque

from ..action import _unique, canonical
from ..agent import Request
from .profile import POINTS, SYSTEM


def response_schema():
    def obj(**fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    def action(kind, **fields):
        return obj(
            type={"type": "string", "enum": [kind]}, state_version={"type": "integer"}, **fields
        )

    pose = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6}
    target = action(
        "five_point",
        duration_s={"type": "number"},
        support={"type": "string", "enum": ["left", "right", "both", "alternate"]},
        grip={"type": "integer", "enum": [0, 1]},
        **dict.fromkeys(POINTS, pose),
    )
    return obj(
        action={"anyOf": [target, action("finish"), action("abort")]},
        evidence={"type": "string"},
        progress={"type": "string"},
    )


class FivePointRequest(Request):
    @property
    def prompt(self):
        return self.system + "\n" + self.payload

    @property
    def response_schema(self):
        return response_schema()


def _decode(raw):
    try:
        if not isinstance(raw, str) or len(raw) > 16384:
            return None
        data = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(data, dict) or set(data) != {"action", "evidence", "progress"}:
            return None
        if not isinstance(data["action"], dict) or not isinstance(data["action"].get("type"), str):
            return None
        if any(
            not isinstance(data[k], str) or len(data[k]) > 2048 for k in ("evidence", "progress")
        ):
            return None
        canonical(data).encode()
        return data
    except (ValueError, RecursionError, OverflowError):
        return None


class Decisions:
    """Bounded memory. Preflight failures leave the robot and observation untouched."""

    def __init__(self, *, system=SYSTEM):
        self.system = system
        self.history = deque(maxlen=5)
        self.version = 1

    def request(self, task, remaining, observation, images, dialogue=None):
        payload = {
            "task": task,
            "remaining": remaining,
            "observation": observation,
            "history": list(self.history),
        }
        if dialogue:
            payload["dialogue"] = dialogue
        return FivePointRequest(self.system, canonical(payload), images)

    def submit(self, raw, reference):
        data = _decode(raw)
        error = None
        path = None
        if data is None:
            error = "format"
            data = {"action": {"type": "invalid"}, "progress": ""}
        action = data["action"]
        if not error:
            if action["type"] in ("finish", "abort"):
                if set(action) != {"type", "state_version"}:
                    error = "format"
                elif (
                    type(action["state_version"]) is not int
                    or action["state_version"] != self.version
                ):
                    error = "stale state_version"
                else:
                    return action["type"], None, None
            else:
                try:
                    from .five_point import plan

                    path = plan(action, self.version, reference)
                except ValueError as exc:
                    error = str(exc)
        result = "rejected" if error else "accepted"
        self.history.append(
            {"action": action, "progress": data["progress"], "result": error or result}
        )
        if path is not None:
            self.version += 1
        return result, error, path
