"""Operator input in cm and degrees, converted from one public A3 observation."""

import math
import re
from dataclasses import dataclass

from .profile import MIN_Z, STAND_Z

_DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_COUNTS = {"F": (1,), "T": (1,), "S": (1,), "A": (2,), "L": (3, 6), "R": (3, 6)}
_GRIP = {"C": 1, "O": 0}


@dataclass(frozen=True)
class Command:
    op: str
    args: tuple[float, ...]
    text: str
    grip: int | None = None
    reason: str = ""


def _parse(text: str) -> Command:
    if not text:
        raise ValueError("Empty command")
    head, *tail = text.split(maxsplit=1)
    if head.upper() == "ABORT":
        if not tail or len(tail[0]) > 512:
            raise ValueError("ABORT needs a reason of 1–512 characters")
        return Command("ABORT", (), text, reason=tail[0])
    if not text.isascii():
        raise ValueError("Use ASCII letters and decimal numbers")
    upper = text.upper()
    if upper == "END":
        return Command("END", (), text)
    if upper in ("LC", "LO", "RC", "RO"):
        return Command(upper, (), text, _GRIP[upper[1]])
    op, fields = upper[0], upper[1:].split()
    if op not in _COUNTS:
        raise ValueError("Unknown command")
    grip = None
    if op in ("L", "R") and fields and fields[-1] in _GRIP:
        grip = _GRIP[fields.pop()]
    if len(fields) not in _COUNTS[op]:
        count = " or ".join(map(str, _COUNTS[op]))
        raise ValueError(f"{op} expects {count} numeric arguments")
    if not all(_DECIMAL.fullmatch(field) for field in fields):
        raise ValueError("Expected signed decimal numbers")
    args = tuple(map(float, fields))
    if any(not math.isfinite(n) or abs(n) >= 1e10 for n in args):
        raise ValueError("Number out of range")
    return Command(op, args, text, grip)


def parse_line(text: str) -> list[Command]:
    """Validate every segment before the first may be executed."""
    if not isinstance(text, str) or len(text) > 2048 or not text.replace("\t", " ").isprintable():
        raise ValueError("Use one line of up to 2048 printable characters")
    parts = text.split("|")
    if len(parts) > 8:
        raise ValueError("At most 8 commands per line")
    commands = [_parse(part.strip()) for part in parts]
    if any(c.op in ("END", "ABORT") for c in commands[:-1]):
        raise ValueError("END or ABORT must be last")
    return commands


def jog(key: str, step: int, hand: str) -> str:
    """One keypress becomes ordinary command text, parsed by the same grammar."""
    if type(step) is not int or step not in (1, 2, 3):
        raise ValueError("Select step 1, 2 or 3")
    if hand not in ("L", "R") or not isinstance(key, str):
        raise ValueError("Invalid jog input")
    cm = (0.5, 2, 8)[step - 1]
    deg = (1, 5, 15)[step - 1]
    keys = {
        "W": f"A {cm} 0",
        "S": f"A -{cm} 0",
        "A": f"A 0 {cm}",
        "D": f"A 0 -{cm}",
        "Q": f"T{deg}",
        "E": f"T-{deg}",
        "I": f"{hand} {cm} 0 0",
        "K": f"{hand} -{cm} 0 0",
        "J": f"{hand} 0 {cm} 0",
        "L": f"{hand} 0 -{cm} 0",
        "U": f"{hand} 0 0 {cm}",
        "O": f"{hand} 0 0 -{cm}",
        "C": hand + "C",
        "V": hand + "O",
    }
    if not key.isascii() or key.upper() not in keys:
        raise ValueError("Unknown jog key")
    return keys[key.upper()]


def capabilities(controller: str, *, standing_z: float | None = None) -> dict:
    if controller != "sonic":
        raise ValueError("A3 requires SONIC")
    if standing_z is None:
        standing_z = STAND_Z
    return {
        "frame": "reference ground",
        "left_wrist": True,
        "left_grip": True,
        "right_wrist": True,
        "right_grip": False,
        "forward_cm": 250,
        "adjust_cm": 250,
        "turn_deg": 95,
        "squat_cm": round(100 * (standing_z - MIN_Z), 6),
    }


def check_limits(command, limits):
    """Check controller capabilities and static limits before any step starts."""
    op, args = command.op, command.args
    if op.startswith("R"):
        if not limits["right_wrist"]:
            raise ValueError("Right wrist unavailable on this controller")
        if command.grip is not None and not limits["right_grip"]:
            raise ValueError("Right gripper unavailable on this controller")
    if op == "F" and not 0 < args[0] <= limits["forward_cm"]:
        raise ValueError(f"Forward distance must be positive and at most {limits['forward_cm']} cm")
    if op == "A" and not 0 < math.hypot(*args) <= limits["adjust_cm"]:
        raise ValueError(f"Adjust length must be positive and at most {limits['adjust_cm']} cm")
    if op == "T" and not 0 < abs(args[0]) <= limits["turn_deg"]:
        raise ValueError(f"Turn must be nonzero and within ±{limits['turn_deg']}°")
    if op == "S" and not 0 <= args[0] <= limits["squat_cm"]:
        raise ValueError(f"Squat depth must be 0–{limits['squat_cm']} cm")


def _five_point(command, observation, standing_z):
    import numpy as np
    from scipy.spatial.transform import Rotation

    from .five_point import HZ, POINTS

    op, args = command.op, command.args
    # Copy only the five public reference links. Unchanged points stay exact.
    points = {key: list(observation["reference"][key]) for key in POINTS}
    support = "both"
    seconds = 0.6
    if op in ("F", "A", "T"):
        support = "alternate"
        if op == "T":
            turn = Rotation.from_euler("z", args[0], degrees=True)
            for p in points.values():
                p[:3] = turn.apply(p[:3]).tolist()
                r = turn * Rotation.from_euler("xyz", p[3:], degrees=True)
                p[3:] = r.as_euler("xyz", degrees=True).round(12).tolist()
            # Native interpolation extends the duration for safe steps.
        else:
            dx, dy = (args[0], 0) if op == "F" else args
            for p in points.values():
                p[0] += dx / 100
                p[1] += dy / 100
            seconds = max(seconds, math.hypot(dx, dy) / 30)
    elif op == "S":
        height = round(standing_z - args[0] / 100, 12)
        dz = height - points["pelvis"][2]
        points["pelvis"][2] = height
        for side in ("left_wrist", "right_wrist"):
            points[side][2] += dz
        seconds = max(seconds, abs(dz) / 0.1)
    elif op in ("L", "R"):
        key = "left_wrist" if op == "L" else "right_wrist"
        wrist = observation["measured"][key]
        start = Rotation.from_euler("xyz", wrist[3:], degrees=True)
        # The linkage moves the pad center as the jaws close.
        offset = observation["left_tcp_offset" if op == "L" else "right_tcp_offset"]
        tcp = observation["left_tcp_xyz"] if op == "L" else wrist[:3] + start.apply(offset)
        delta = Rotation.from_euler("xyz", args[3:] or (0, 0, 0), degrees=True)
        target = delta * start
        xyz = tcp + np.array(args[:3]) / 100 - target.apply(offset)
        points[key] = xyz.tolist() + target.as_euler("xyz", degrees=True).tolist()
        seconds = max(seconds, math.hypot(*args[:3]) / 20, delta.magnitude() / 0.9)
    return {
        "type": "five_point",
        "support": support,
        "duration_s": min(12, math.ceil(seconds * HZ - 1e-9) / HZ),
        "grip": observation["grip"] if command.grip is None else command.grip,
        **points,
    }


def build_action(
    command: Command,
    observation: dict,
    controller: str,
    *,
    standing_z: float | None = None,
    squat_m: float = 0.0,
) -> dict:
    """Build one native action. The original gate still checks reachability and execution."""
    version = observation.get("state_version")
    if type(version) is not int or version < 1:
        raise ValueError("Missing or invalid observation version")
    if standing_z is None and command.op == "S":
        standing_z = observation["reference"]["pelvis"][2] + squat_m
    check_limits(command, capabilities(controller, standing_z=standing_z))
    if command.op == "END":
        action = {"type": "finish"}
    elif command.op == "ABORT":
        action = {"type": "abort"}
    else:
        action = _five_point(command, observation, standing_z)
    return {"state_version": version, **action}
