"""Structured responses and protocol-level validation for the two HUA profiles."""

import json
import math


class Rejected(ValueError):
    """Only the error code may be returned to a policy."""


def require(condition, code="format"):
    if not condition:
        raise Rejected(code)


def number(x):
    require(type(x) in (int, float) and abs(x) < 1e10)
    return float(x)


def vector(x, n):
    require(isinstance(x, list) and len(x) == n)
    return [number(v) for v in x]


PUBLIC_ERRORS = frozenset(
    [
        "format",
        "stale",
        "duplicate",
        "frame",
        "quaternion",
        "duration",
        "workspace",
        "speed",
        "forward_distance",
        "turn_angle",
        "adjust_distance",
        "squat_depth",
        "grip_hold",
        "unreachable",
        "collision",
        "wrong_mode",
        "unsupported",
        "path",
    ]
)
# Bounded context, independent of the per-episode decision budget.
REJECTION_HISTORY = 5


def canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _unique(items):
    out = dict(items)
    require(len(out) == len(items))
    return out


def _text(x, limit):
    require(type(x) is str and 0 < len(x.strip()) <= len(x) <= limit)
    x.encode("utf-8")
    return x


def decode(raw):
    """Validate the model envelope. Only action crosses the existing session gate."""
    try:
        obj = json.loads(_text(raw, 16384), object_pairs_hook=_unique)
        require(type(obj) is dict and set(obj) == {"action", "evidence", "progress", "landmarks"})
        canonical(obj).encode("utf-8")
        action = obj["action"]
        require(type(action) is dict and type(action.get("type")) is str)
        require(type(action.get("state_version")) is int)
        _text(obj["evidence"], 512)
        _text(obj["progress"], 512)
        points = obj["landmarks"]
        require(type(points) is list and len(points) <= 8)
        for p in points:
            require(type(p) is dict and set(p) == {"label", "xyz_m", "confidence"})
            _text(p["label"], 64)
            vector(p["xyz_m"], 3)
            require(0 <= number(p["confidence"]) <= 1)
        require(len({p["label"] for p in points}) == len(points))
        return obj
    except (ValueError, TypeError, KeyError, RecursionError, OverflowError):
        raise Rejected("format") from None


def schema(body):
    """The body gate still enforces numerical limits."""
    if "five_point" in body["actions"]:
        from .a3.protocol import response_schema

        return response_schema()

    def obj(**fields):
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }

    def choice(*options):
        return {"type": "string", "enum": list(options)}

    def action(name, **fields):
        return obj(type=choice(name), state_version={"type": "integer"}, **fields)

    num = {"type": "number"}
    text = {"type": "string"}
    vector = {"type": "array", "items": num}
    frame = choice("base_at_obs")
    waypoint = obj(
        xyz_m=vector,
        quat_wxyz=vector,
        grip={"type": "integer", "enum": [0, 1]},
        duration_s=num,
    )
    actions = [
        action("squat", drop_m=num)
        if "squat" in body["actions"]
        else action("posture", mode=choice("walk", "operate", "carry")),
        action("turn", frame=frame, yaw_rad=num),
        action("forward", frame=frame, distance_m=num),
        action("adjust", frame=frame, dx_m=num, dy_m=num),
        action(
            "motion",
            hand=choice("left"),
            frame=frame,
            actions={"type": "array", "items": waypoint},
        ),
        action("finish"),
        action("abort", reason=text),
    ]
    return obj(
        action={"anyOf": actions},
        evidence=text,
        progress=text,
        landmarks={
            "type": "array",
            "items": obj(label=text, xyz_m=vector, confidence=num),
        },
    )


def validate(packet, body, observation):
    """Check the wire contract. IK, grip holds and speed handling belong to the adapter."""
    common = {"type", "state_version"}
    kind = packet["type"]
    require(packet["state_version"] == observation["state_version"], "stale")
    require(kind in body["actions"], "unsupported")
    if kind == "finish":
        require(set(packet) == common)
    elif kind == "abort":
        require(set(packet) == common | {"reason"})
        _text(packet["reason"], 512)
    elif kind == "squat":
        require(set(packet) == common | {"drop_m"})
        require(0 <= number(packet["drop_m"]) <= 0.206, "squat_depth")
    elif kind == "posture":
        require(set(packet) == common | {"mode"})
        require(packet["mode"] in ("carry", "walk", "operate"), "wrong_mode")
    else:
        require(packet.get("frame") == "base_at_obs", "frame")
        common.add("frame")
        if kind == "motion":
            require(observation["mode"] == "operate", "wrong_mode")
            require(set(packet) == common | {"hand", "actions"})
            require(packet["hand"] == body["hand"], "frame")
            segments = packet["actions"]
            require(type(segments) is list and 1 <= len(segments) <= 4)
            for segment in segments:
                require(
                    type(segment) is dict
                    and set(segment) == {"xyz_m", "quat_wxyz", "duration_s", "grip"}
                )
                vector(segment["xyz_m"], 3)
                q = vector(segment["quat_wxyz"], 4)
                require(abs(math.hypot(*q) - 1) <= 0.001, "quaternion")
                require(type(segment["grip"]) is int and segment["grip"] in (0, 1))
                ticks = number(segment["duration_s"]) * 50
                require(10 <= round(ticks) <= 250 and abs(ticks - round(ticks)) < 1e-8, "duration")
            return
        if "posture" in body["actions"]:
            require(observation["mode"] in ("walk", "carry"), "wrong_mode")
        if kind == "turn":
            require(set(packet) == common | {"yaw_rad"})
            require(0 < abs(number(packet["yaw_rad"])) <= math.pi / 2, "turn_angle")
        elif kind == "adjust":
            require(set(packet) == common | {"dx_m", "dy_m"})
            require(
                0 < math.hypot(number(packet["dx_m"]), number(packet["dy_m"])) <= 0.15,
                "adjust_distance",
            )
        elif kind == "forward":
            require(set(packet) == common | {"distance_m"})
            require(0 < number(packet["distance_m"]) <= 0.5, "forward_distance")
        else:
            raise Rejected("unsupported")
