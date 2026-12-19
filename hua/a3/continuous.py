"""Short, optional walking plans for interactive simulation only."""

import json
import math

from ..action import _unique, canonical
from .protocol import FivePointRequest

GUIDE = """
For continuous walking, give one primary action and next_moves, a list of 0 to 2 extra
straight translation segments. Each segment is [forward_metres, left_metres] relative
to the END of the previous segment, length 0.10 to 2.5 m. Plan multiple segments when
the entire route is visible and clear. Use [] near obstacles, before a tight corner,
when uncertain, or for turns, reaches, gripping, finish or abort. Additional moves are
only for alternate support, unchanged heading, wrists carried with the body and open
left gripper. These moves run without another model observation. Stop short of objects
and inspect the next observation before manipulation. Never assume a move succeeded.
"""


class WalkingRequest(FivePointRequest):
    @property
    def response_schema(self):
        schema = super().response_schema
        schema["properties"]["next_moves"] = {
            "type": "array",
            "maxItems": 2,
            "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
        }
        schema["required"].append("next_moves")
        return schema


def walking_request(req):
    return WalkingRequest(req.system + GUIDE, req.payload, req.rgb)


def unpack(raw):
    """Preserve native validation of the primary action. Never run malformed extras."""
    try:
        if len(raw) > 16384:
            return raw, []
        data = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(data, dict) or "next_moves" not in data:
            return raw, []
        moves = data.pop("next_moves")
        primary = canonical(data)
        if (
            not isinstance(moves, list)
            or len(moves) > 2
            or any(
                not isinstance(delta, list)
                or len(delta) != 2
                or not all(type(x) in (float, int) and abs(x) <= 2.5 for x in delta)
                or not 0.1 <= math.hypot(*delta) <= 2.5
                for delta in moves
            )
        ):
            return primary, []
        return primary, moves
    except (ValueError, TypeError, RecursionError, OverflowError):
        return raw, []


def can_continue(primary, before):
    """Called only after the native gate accepts the first segment."""
    action = json.loads(primary)["action"]
    if action["support"] != "alternate" or action["grip"] or before["grip"]:
        return False
    dx, dy = action["pelvis"][:2]
    if math.hypot(dx, dy) < 0.1:
        return False
    for name, pose in before["reference"].items():
        goal = action[name]
        expected = [pose[0] + dx, pose[1] + dy, *pose[2:]]
        if any(
            abs(a - b) > tol
            for a, b, tol in zip(goal, expected, [0.01] * 3 + [0.5] * 3, strict=True)
        ):
            return False
    return True


def bounded_delta(delta, maximum):
    length = math.hypot(*delta)
    if length <= maximum:
        return delta
    return [d * maximum / length for d in delta]


def on_track(obs):
    # Measured poses are expressed relative to the latest reference ground frame.
    x, y, _, roll, pitch, yaw = obs["measured"]["pelvis"]
    return math.hypot(x, y) <= 0.15 and abs(yaw) <= 6 and max(abs(roll), abs(pitch)) <= 10


def segment(obs, delta):
    dx, dy = delta
    poses = {name: [p[0] + dx, p[1] + dy, *p[2:]] for name, p in obs["reference"].items()}
    action = dict(
        type="five_point",
        state_version=obs["state_version"],
        support="alternate",
        grip=0,
        duration_s=max(0.6, math.hypot(dx, dy) / 0.3),
        **poses,
    )
    return canonical(
        {
            "action": action,
            "evidence": "Planned from the preceding camera views.",
            "progress": f"Walking segment · X {dx:+.2f} m · Y {dy:+.2f} m",
        }
    )
