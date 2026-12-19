"""Independent S1-A-T5 audit. Only the post-run verifier reads object state or forces."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .demo import TASK as DEMO_TASK
from .gripper import pad_state
from .model import LINKS, A3Plant, recorded_kitchen

TASK = (
    "Take the beverage can from the dining table and put it on the upper shelf of the pantry rack."
)
WARMUP = 1800
WINDOW = 500
EPS = 1e-6


def _changes(turns):
    """Read only the executed prefix of each accepted motion, in post-warmup ms."""
    changes = []
    grip = 0
    for row in turns:
        if row["result"] != "accepted":
            continue
        action = json.loads(row["reply"])["action"]
        if action["type"] == "five_point":
            if action["grip"] != grip:
                at = row["grip_at_ms"]
                if not row["at_ms"] <= at < row["end_ms"]:
                    raise ValueError("invalid five-point gripper timestamp")
                changes.append(at - WARMUP)
                grip = action["grip"]
            continue
    return changes


class _Trace:
    """Samples indexed in ms from the first observation, including the last endpoint."""

    def __init__(self, n):
        self.base = np.empty((n, 3))
        self.com = np.empty((n, 3))
        self.velocity = np.empty((n, 6))
        self.axis = np.empty((n, 3))
        self.yaw = np.empty(n)
        self.up = np.empty(n)
        self.wrist_z = np.empty(n)
        self.width = np.empty(n)
        self.opened = np.zeros(n, bool)
        self.opposed = np.zeros(n, bool)
        self.source = np.zeros(n)
        self.non_source = np.zeros(n)
        self.unexpected = np.zeros(n, bool)
        self.target = np.zeros(n)
        self.hand = np.zeros(n)
        self.other = np.zeros(n)
        self.external = np.zeros(n)
        self.gap = np.full(n, np.inf)
        self.margin = np.empty(n)
        self.clearance = np.empty(n)


def _measure(m, states, torques):
    """Integrate every motor torque from a cold reset. No pose is copied from the log."""
    n = len(torques)
    if (
        n < WARMUP
        or m.opt.timestep != 0.001
        or m.opt.integrator != mj.mjtIntegrator.mjINT_IMPLICITFAST
        or states.shape != (n + 1, m.nq)
        or torques.shape != (n, m.nu)
        or not np.isfinite(torques).all()
    ):
        raise ValueError("invalid kitchen physics recording")
    d = A3Plant(m).data
    if not np.array_equal(d.qpos, states[0]):
        raise ValueError("kitchen cold reset mismatch")
    base, can = m.body(LINKS[0]).id, m.body("prop_0").id
    cylinder = m.geom("prop_0_col_0").id
    table, upper = m.geom("source_top").id, m.geom("rack_2").id
    if m.geom_type[cylinder] != mj.mjtGeom.mjGEOM_CYLINDER or not np.array_equal(
        m.body_ipos[can], m.geom_pos[cylinder]
    ):
        raise ValueError("unexpected can geometry")
    weight = -m.body_mass[can] * m.opt.gravity[2]
    wrist = m.body(LINKS[1]).id
    pads = {m.geom(f"left_pad_{i}").id: i - 1 for i in (1, 2)}
    hand = {
        i
        for i, b in enumerate(m.geom_bodyid)
        if m.body(b).name.startswith("left_op3_") and (m.geom_contype[i] or m.geom_conaffinity[i])
    }
    props = {i for i in range(m.nbody) if m.body(i).name.startswith("prop_")}
    force = np.empty(6)
    t = _Trace(n - WARMUP + 1)
    # During implicitfast stepping, poses and forces still refer to the beginning
    # of the step. Forward once at the end to include the exact final endpoint.
    for i in range(n + 1):
        if i < n:
            d.ctrl[:] = torques[i]
            mj.mj_step(m, d)
            if not np.array_equal(d.qpos, states[i + 1]) or d.warning.number.any():
                raise ValueError(f"kitchen physics mismatch at {i + 1} ms")
        else:
            mj.mj_forward(m, d)
        if i < WARMUP:
            continue
        k = i - WARMUP
        t.base[k] = d.xpos[base]
        t.wrist_z[k] = d.xpos[wrist, 2]
        t.width[k] = pad_state(d, "left")[1]
        t.up[k] = d.xmat[base, 8]
        t.yaw[k] = np.arctan2(d.xmat[base, 3], d.xmat[base, 0])
        t.com[k] = d.xipos[can]
        t.axis[k] = d.geom_xmat[cylinder, 2::3]
        t.velocity[k] = d.cvel[can]
        if i >= n - WINDOW:
            t.gap[k] = min(mj.mj_geomDistance(m, d, cylinder, h, 10.0, None) for h in hand)
        normals = {}
        for j, c in enumerate(d.contact):
            a, b = c.geom1, c.geom2
            if a != cylinder and b != cylinder and a not in pads and b not in pads:
                continue
            mj.mj_contactForce(m, d, j, force)
            if force[0] <= EPS:
                continue
            if a in pads or b in pads:
                pad, g, sign = (a, b, 1) if a in pads else (b, a, -1)
                body = m.geom_bodyid[g]
                if body in props:
                    normals.setdefault(body, ([], []))[pads[pad]].append(sign * c.frame[:3])
            if a != cylinder and b != cylinder:
                continue
            g, sign = (b, -1) if a == cylinder else (a, 1)
            # Attribute world-vertical load (including friction) to the actual face.
            load = sign * (c.frame[2::3] @ force[:3]) / weight
            if g == table:
                t.source[k] += load
            else:
                t.non_source[k] += force[0]
            if g == upper:
                t.target[k] += load
            else:
                t.other[k] += force[0]
            if g in hand:
                t.hand[k] += force[0]
            else:
                t.external[k] += force[0]
                if g not in (table, upper):
                    t.unexpected[k] = True
        t.opposed[k] = [
            body
            for body, (left, right) in normals.items()
            if any(x @ y < 0 for x in left for y in right)
        ] == [can]

    t.opened[:] = t.width >= 0.105
    # Project the full tilted cylinder onto both local rack axes and the vertical.
    rotation = d.geom_xmat[upper].reshape(3, 3)
    u = np.abs(t.axis @ rotation)
    radius, half_height = m.geom_size[cylinder, :2]
    extent = half_height * u + radius * np.sqrt(np.maximum(0.0, 1 - u**2))
    local = (t.com - d.geom_xpos[upper]) @ rotation
    t.margin[:] = np.min(m.geom_size[upper, :2] - np.abs(local[:, :2]) - extent[:, :2], axis=1)
    t.clearance[:] = t.com[:, 2] - extent[:, 2] - (d.geom_xpos[table, 2] + m.geom_size[table, 2])
    return t, weight


def _intervals(mask):
    edges = np.diff(np.r_[0, mask, 0])
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)


def _transfer(t, held, changes, inside):
    """Match one continuous carry to its own commanded and measured release."""
    last_table = np.flatnonzero(t.source >= 0.8).max(initial=-1)
    wrong = (t.other - t.hand > EPS) & (t.target < 0.8)
    last_bad = np.flatnonzero(wrong | ~inside).max(initial=-1)
    best = (False, False, 0.0, 0)
    start = end = 0
    released = False
    for a, b in _intervals(held[:-1]):
        db, dc = t.base[b, :2] - t.base[a, :2], t.com[b, :2] - t.com[a, :2]
        distance = min(np.linalg.norm(db), np.linalg.norm(dc))
        sustained = (
            b - a >= WINDOW and distance >= 0.5 and db @ dc > 0 and (t.clearance[a:b] > 0).any()
        )
        origin = (
            0 <= last_table < a
            and not t.unexpected[last_table + 1 : a].any()
            and not (t.target[last_table + 1 : a] > 0).any()
        )
        release = opened = False
        for j in range(1, len(changes), 2):
            at = changes[j]
            until = changes[j + 1] if j + 1 < len(changes) else len(t.opened)
            if at < a or changes[j - 1] >= b or until < b or not inside[at]:
                continue
            if at > b and not (t.hand[b:at] > EPS).all():
                continue
            release, opened = True, t.opened[at:until].any()
            break
        reached = sustained and origin and b > last_bad and opened
        rank = (reached, sustained, distance, b - a)
        if rank > best:
            best, start, end, released = rank, a, b, release
    return start, end, best[1], best[0], released


def _score(t, changes, outcome, window, weight):
    held = t.opposed & (t.external <= EPS)
    inside = t.margin >= -1e-12
    a, b, carried, reached, released = _transfer(t, held, changes, inside)
    fall = (t.base[:, 2] < 0.65 * t.base[0, 2]) | (t.up < 0.5)
    tail = slice(-WINDOW - 1, None)
    tilt = np.degrees(np.arccos(np.clip(t.axis[tail, 2], -1.0, 1.0))).max()
    linear = np.linalg.norm(t.velocity[tail, 3:], axis=1).max()
    angular = np.linalg.norm(t.velocity[tail, :3], axis=1).max()
    initial = 0.8 <= t.source[0] <= 1.2 and t.non_source[0] <= EPS
    checks = {
        "window": window and len(t.base) > WINDOW,
        "standing": not any(y - x >= 100 for x, y in _intervals(fall[:-1])),
        "initial_table": initial,
        "initial_support": initial,
        "correct_grasp": t.opposed.any(),
        "lifted": (held & (t.clearance > 0)).any(),
        "sustained_transport": carried,
        "transport_to_target": reached,
        "commanded_release": released and len(changes) % 2 == 0,
        "hand_open": t.opened[tail].all(),
        "inside": inside[tail].all(),
        "supported": t.target[tail].min() >= 0.8,
        "stable": tilt <= 8 and linear < 0.02 and angular < 0.15,
    }
    quality = {
        "hand_clear": t.gap[tail].min() >= 0.02,
        "independent_support": t.other[tail].max() <= EPS,
    }
    physical = all(checks.values())
    success = outcome == "finish" and physical
    heading = np.unwrap(t.yaw[a : b + 1])
    return {
        "evaluated_goal": TASK,
        "placement_complete": success,
        "physical_goal": physical,
        "passed": success and all(quality.values()),
        "checks": {k: bool(v) for k, v in checks.items()},
        "quality": {k: bool(v) for k, v in quality.items()},
        "steps": len(t.base) - 1 + WARMUP,
        "held_ms": int(b - a),
        "travel_m": float(np.linalg.norm(t.base[b, :2] - t.base[a, :2])),
        "object_m": float(np.linalg.norm(t.com[b, :2] - t.com[a, :2])),
        "turn_deg": float(np.degrees(np.abs(heading - heading[0]).max())),
        "lift_m": float(t.clearance[a:b].max(initial=0.0)),
        "withdrawal_min_m": float(t.gap[tail].min()),
        "upper_min_N": float(weight * t.target[tail].min()),
        "support_N": float(weight * t.target[tail].mean()),
        "final_tilt_max_deg": float(tilt),
        "drift_mm": float(1000 * np.linalg.norm(t.com[tail] - t.com[-1], axis=1).max()),
    }


def audit(folder: Path, outcome, *, compare=False):
    """Rebuild the fixed kitchen and check the recorded motion independently."""
    spec = json.loads((folder / "scene.json").read_bytes())
    trace = folder / "public" / "trace.json"
    turns = json.loads(trace.read_bytes())["turns"] if trace.exists() else []
    with np.load(folder / "physics.npz", allow_pickle=False) as z:
        t, weight = _measure(recorded_kitchen(spec), z["qpos"], z["ctrl"])
    window = outcome != "finish" or bool(
        turns
        and turns[-1]["result"] == "finish"
        and turns[-1]["at_ms"] + WINDOW == len(t.base) - 1 + WARMUP
    )
    report = _score(t, _changes(turns), outcome, window, weight)
    if spec["task"] != TASK:
        report["diagnostics_only"] = True
        del report["physical_goal"], report["placement_complete"], report["passed"]
    if spec["task"] == DEMO_TASK:
        # Evaluate motion from the independently re-integrated state, including
        # the order of the two jaw transitions. No credit for a finish alone.
        forward = float(t.base[-1, 0] - t.base[0, 0])
        raised = float(t.wrist_z.max() - t.wrist_z[0])
        checks = {
            "standing": report["checks"]["standing"],
            "forward": 0.45 <= forward <= 0.75,
            "raise_wrist": raised >= 0.18,
            "close_while_raised": bool(
                ((t.width < 0.005) & (t.wrist_z > t.wrist_z[0] + 0.15)).any()
            ),
            "reopen": bool(t.opened[-WINDOW:].all()),
            "lower_wrist": abs(float(t.wrist_z[-1] - t.wrist_z[0])) < 0.06,
        }
        passed = outcome == "finish" and window and all(checks.values())
        report = {
            "evaluated_goal": DEMO_TASK,
            "steps": report["steps"],
            "passed": passed,
            "exercise_passed": passed,
            "exercise_checks": checks,
            "forward_m": forward,
            "wrist_raise_m": raised,
            "min_width_m": float(t.width.min()),
            "final_width_m": float(t.width[-1]),
        }
    samples, result = folder / "audit.npz", folder / "verification.json"
    text = json.dumps(report, indent=2, allow_nan=False)
    if compare:
        with np.load(samples, allow_pickle=False) as saved:
            if set(saved.files) != set(vars(t)) or any(
                not np.array_equal(saved[k], v) for k, v in vars(t).items()
            ):
                raise ValueError("independent kitchen contact replay differs")
        if result.read_text() != text:
            raise ValueError("independent kitchen score differs")
    else:
        np.savez(samples, **vars(t))
        result.write_text(text)
    return report
