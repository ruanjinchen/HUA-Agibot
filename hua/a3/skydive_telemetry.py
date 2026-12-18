"""Project only public A3 inputs and report achieved motion in the command's start frame."""

from math import cos, degrees, hypot, radians, sin

import numpy as np

from ..observation import _bit, _numeric
from .rgb import VIEWS


def public_observation(obs, controller):
    from .five_point import POINTS

    if [c["name"] for c in obs["cameras"]] != list(VIEWS):
        raise ValueError("Unexpected camera order")
    return {
        "state_version": _numeric(obs["state_version"]),
        "frame_in_start_xy_yaw_deg": _numeric(obs["frame_in_start_xy_yaw_deg"], 3),
        "left_tcp_xyz": _numeric(obs["left_tcp_xyz"], 3),
        "left_tcp_offset": _numeric(obs["left_tcp_offset"], 3),
        "right_tcp_offset": _numeric(obs["right_tcp_offset"], 3),
        "left_jaw_width": _numeric(obs["left_jaw_width"]),
        "grip": _bit(obs["grip"]),
        **{k: {p: _numeric(obs[k][p], 6) for p in POINTS} for k in ("reference", "measured")},
        "cameras": [
            {
                "name": c["name"],
                "K": _numeric(c["K"], 3, 3),
                "T_base_at_obs_camera": _numeric(c["T_base_at_obs_camera"], 4, 4),
            }
            for c in obs["cameras"]
        ],
    }


def _planar(angle):
    a = radians(angle)
    return np.array([[cos(a), -sin(a)], [sin(a), cos(a)]])


def _wrist(point, offset):
    from scipy.spatial.transform import Rotation

    orientation = Rotation.from_euler("xyz", point[3:], degrees=True)
    return point[:3] + orientation.apply(offset), orientation


def readings(obs, sim, standing_z):
    measured = obs["measured"]
    x, y, yaw = obs["frame_in_start_xy_yaw_deg"]
    pelvis = measured["pelvis"]
    xy = [x, y] + _planar(yaw) @ pelvis[:2]
    right, _ = _wrist(measured["right_wrist"], obs["right_tcp_offset"])
    return {
        "left": {
            "xyz": (100 * np.array(obs["left_tcp_xyz"])).tolist(),
            "rpy": measured["left_wrist"][3:],
            "grip": obs["grip"],
            "width_mm": 1000 * obs["left_jaw_width"],
        },
        "right": {
            "xyz": (100 * right).tolist(),
            "rpy": measured["right_wrist"][3:],
            "grip": None,
            "width_mm": None,
        },
        "frame": "reference ground",
        "reference_yaw": yaw,
        "base": [*(100 * xy), (yaw + pelvis[5] + 180) % 360 - 180],
        "squat_cm": 100 * (standing_z - pelvis[2]),
        "target_squat_cm": 100 * (standing_z - obs["reference"]["pelvis"][2]),
    }


def wrist_miss(requested_cm, actual_cm, error_mm, error_deg):
    """Operator feedback only. Never change native reach or task checks."""
    length = np.linalg.norm(requested_cm)
    if length:
        progress = np.dot(requested_cm, actual_cm)
        if progress < 0:
            return "Wrist moved opposite to request"
        if progress == 0:
            return "No wrist progress"
    # Allow small tracking noise, but cap tolerance even for a long reach.
    if error_mm > min(10.0, max(3.0, 0.25 * length * 10)) or error_deg > 3.0:
        return "Wrist off target"
    return ""


def feedback(cmd, action, before, after, obs):
    """Count the executed prefix, even when an accepted packet was clipped."""
    op = cmd.op
    reason = ""
    count = 1
    if op in ("T", "F", "A"):
        x, y, yaw = before["base"]
        a, b, angle = after["base"]
        dx, dy = _planar(-before.get("reference_yaw", yaw)) @ [a - x, b - y]
        turn = (angle - yaw + 180) % 360 - 180
        delta = f"{dx:+.2f} {dy:+.2f} cm · {turn:+.1f}°"
        if op == "T":
            miss = abs((turn - cmd.args[0] + 180) % 360 - 180)
            error = f"{miss:.1f}°"
            if turn * cmd.args[0] <= 0 or miss > min(3.0, max(0.5, 0.3 * abs(cmd.args[0]))):
                reason = "Turn off target"
        else:
            tx, ty = cmd.args if op == "A" else (cmd.args[0], 0)
            miss = hypot(dx - tx, dy - ty)
            error = f"{10 * miss:.1f} mm"
            if dx * tx + dy * ty < 0:
                reason = "Base moved opposite to request"
            elif dx * tx + dy * ty == 0:
                reason = "No base progress"
            elif miss > min(3.0, max(0.3, 0.35 * hypot(tx, ty))):
                reason = "Base off target"
    elif op == "S":
        depth = after["squat_cm"]
        delta = f"{depth - before['squat_cm']:+.2f} cm depth"
        error = f"{10 * abs(depth - cmd.args[0]):.1f} mm"
    else:
        side = "right" if op.startswith("R") else "left"
        # Both-support arm commands preserve the reference ground frame.
        key = side + "_wrist"
        offset = obs[side + "_tcp_offset"]
        target, target_r = _wrist(obs["reference"][key], offset)
        xyz, measured_r = _wrist(obs["measured"][key], offset)
        actual = 100 * xyz
        mm = 1000 * np.linalg.norm(xyz - target)
        deg = degrees((target_r.inv() * measured_r).magnitude())
        travel = actual - before[side]["xyz"]
        delta = " ".join(f"{n:+.2f}" for n in travel) + " cm"
        error = f"{mm:.1f} mm · {deg:.1f}°"
        if cmd.op in ("L", "R"):
            issue = wrist_miss(cmd.args[:3], travel, mm, deg)
            reason = " · ".join(filter(None, (reason, issue)))
        if cmd.grip is not None and not reason:
            width = after[side]["width_mm"]
            if after[side]["grip"] != cmd.grip:
                reason = "Grip target not applied"
            elif width < 0 or (cmd.grip == 0 and width < 1):
                reason = f"Check jaw · measured {width:.2f} mm"
    return count, reason, {"delta": delta, "error": error}
