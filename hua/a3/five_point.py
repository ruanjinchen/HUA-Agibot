"""A direct, metric five-link interface. No robot dynamics or scene input here."""

from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation as R

from .profile import FLOOR_Z, MAX_Z, MIN_Z, POINTS

HZ = 50


def rot(q):
    return R.from_quat(q[..., [4, 5, 6, 3]])


def quat(r):
    return r.as_quat()[..., [3, 0, 1, 2]]


def decode_pose(a):
    return np.c_[a[:, :3], quat(R.from_euler("xyz", a[:, 3:], degrees=True))]


def encode_pose(p):
    return np.c_[p[:, :3], rot(p).as_euler("xyz", degrees=True)]


@dataclass(frozen=True)
class Frame:
    """Floor below previous commanded pelvis, aligned with its heading."""

    origin: np.ndarray
    yaw: R

    @classmethod
    def at(cls, ref):
        x = rot(ref[0]).apply([1.0, 0.0, 0.0])
        return cls(np.r_[ref[0, :2], 0.0], R.from_euler("z", np.arctan2(x[1], x[0])))

    def local(self, p):
        r = self.yaw.inv()
        return np.c_[r.apply(p[:, :3] - self.origin), quat(r * rot(p))]

    def world(self, p):
        return np.c_[self.yaw.apply(p[:, :3]) + self.origin, quat(self.yaw * rot(p))]


def packet(p):
    return dict(zip(POINTS, encode_pose(p).round(5).tolist(), strict=True))


def _require(cond, message):
    if not cond:
        raise ValueError(message)


def _smooth(u):
    u = np.clip(u, 0.0, 1.0)
    return u * u * (3 - 2 * u)


def _blend(a, b, t):
    return a + t * (b - a)


def _rotation(a, b, t):
    return R.from_rotvec(t[:, None] * (b * a.inv()).as_rotvec()) * a


def _interpolate(a, b, count, steps, support):
    """Rigid heading interpolation + residuals. Each contact is held until lift-off."""
    t = np.linspace(0, 1, count + 1)
    u = t if steps > 1 else _smooth(t)
    yaw = Frame.at(b).yaw
    heading = R.from_rotvec(u[:, None] * yaw.as_rotvec())
    xyz = _blend(a[0, :3], b[0, :3], u[:, None])
    out = np.empty((len(t), 5, 7))
    local_b = Frame.at(b).local(b)
    for i in range(3):
        r = _rotation(rot(a[i]), rot(local_b[i]), _smooth(t))
        out[:, i, 3:] = quat(heading * r)
        offset = _blend(a[i, :3] - a[0, :3], local_b[i, :3] - local_b[0, :3], _smooth(t)[:, None])
        out[:, i, :3] = xyz + heading.apply(offset)
    out[:, 3:] = a[3:]
    if steps:
        # Step to the outside first when translating sideways or turning.
        first_left = b[0, 1] + 0.12 * yaw.as_rotvec()[2] >= 0 if steps > 1 else support == "right"
        for j in range(steps):
            idx = 3 if (j % 2 == 0) == first_left else 4
            start, end = round(j * count / steps), round((j + 1) * count / steps)
            v = np.linspace(0, 1, end - start + 1)
            s = _smooth((v - 0.06) / 0.88)
            progress = min(1.0, (j + 1) / max(1, steps - 1))
            h = R.from_rotvec(progress * yaw.as_rotvec())
            landing = progress * Frame.at(b).origin + h.apply(
                _blend(a[idx, :3], local_b[idx, :3], progress)
            )
            angle = h * _rotation(rot(a[idx]), rot(local_b[idx]), np.array([progress]))[0]
            if progress == 1.0:
                landing, angle = b[idx, :3], rot(b[idx])
            foot = out[start : end + 1, idx]
            lift = foot[0].copy()
            foot[:, :3] = _blend(lift[:3], landing, s[:, None])
            foot[:, 2] += 0.056 * np.sin(np.pi * v) ** 2
            foot[:, 3:] = quat(_rotation(rot(lift), angle, s))
            out[end:, idx] = foot[-1]
            sway = (0.030 if idx == 4 else -0.030) * np.sin(np.pi * v)
            side = heading[start : end + 1].apply([0.0, 1.0, 0.0])
            out[start : end + 1, :3, :3] += (sway[:, None] * side)[:, None, :]
    if steps > 1:
        # Leave knee flexion for the swing leg while keeping both endpoints exact.
        out[:, 0, 2] -= 0.03 * np.minimum(1, np.minimum(t, 1 - t) * 8)
    out[0], out[-1] = a, b
    return out


@dataclass(frozen=True)
class Path:
    poses: np.ndarray
    steps: int
    grip: int


def plan(action, version, reference):
    """Validate all 30 coordinates before any physics advances."""
    _require(
        type(action) is dict and action.get("type") == "five_point",
        "expected five_point",
    )
    _require(
        set(action) == {"type", "state_version", "support", "grip", "duration_s", *POINTS},
        "missing or unknown fields",
    )
    _require(
        type(action["state_version"]) is int and action["state_version"] == version,
        "stale state_version",
    )
    support, grip = action["support"], action["grip"]
    _require(support in ("both", "left", "right", "alternate"), "invalid support")
    _require(type(grip) is int and grip in (0, 1), "invalid grip")
    duration = action["duration_s"]
    _require(
        type(duration) in (float, int) and 0.3 <= duration <= 12.0,
        "duration_s must be 0.3..12",
    )
    for name in POINTS:
        values = action[name]
        _require(
            type(values) is list
            and len(values) == 6
            and all(type(x) in (float, int) and -360 <= x <= 360 for x in values),
            f"{name} needs six finite numbers",
        )
    coordinates = np.array([action[k] for k in POINTS], dtype=float)
    _require(np.max(np.abs(coordinates[:, 3:])) <= 180, "use degrees within +/-180")
    _require(
        MIN_Z <= coordinates[0, 2] <= MAX_Z and np.abs(coordinates[0, 3:5]).max() <= 15,
        "pelvis too high, low or tilted",
    )
    _require(abs(coordinates[0, 5]) <= 95, "turn at most 95 degrees per command")
    _require(
        np.max(np.abs(coordinates[3:, 2] - FLOOR_Z)) <= 0.006
        and np.abs(coordinates[3:, 3:5]).max() <= 3,
        f"ankles must land flat at z={FLOOR_Z}",
    )
    coordinates[3:, 2:5] = [FLOOR_Z, 0, 0]
    frame = Frame.at(reference)
    a, b = frame.local(reference), decode_pose(coordinates)
    for i, side in ((3, "left"), (4, "right")):
        if support in ("both", side):
            _require(
                np.linalg.norm(b[i, :3] - a[i, :3]) <= 0.008
                and (rot(a[i]).inv() * rot(b[i])).magnitude() < 0.06,
                f"copy reference {side}_ankle exactly for fixed support",
            )
            b[i] = a[i]
    body = Frame.at(b).local(b)
    _require(
        np.max(np.abs(body[3:, 0])) <= 0.18
        and 0.058 <= body[3, 1] <= 0.21
        and -0.21 <= body[4, 1] <= -0.058,
        "keep ankles under target pelvis at y=+/-0.129 in target heading",
    )
    _require(max(rot(body[3:]).magnitude()) <= 0.46, "align ankle yaw with pelvis")
    for i, sign in ((1, 1), (2, -1)):
        shoulder = [0.01, 0.21 * sign, b[0, 2] + 0.294]
        _require(
            np.linalg.norm(body[i, :3] - shoulder) < 0.56 and body[i, 2] > 0.43,
            "wrist outside reach of target shoulder",
        )
    distance = np.linalg.norm(b[0, :2])
    turn = abs(coordinates[0, 5])
    _require(distance <= 2.5, "move at most 2.5 m")
    steps = {"both": 0, "left": 1, "right": 1}.get(support)
    if steps is None:
        steps = 1 + ceil(max(1.0, distance / 0.155, abs(b[0, 1]) / 0.088, turn / 14))
    count = max(round(duration * HZ), 23 * steps)
    poses = _interpolate(a, b, count, steps, support)
    # Reject leg crossover even between valid endpoints.
    lateral = rot(poses[:, 0]).inv().apply(poses[:, 3, :3] - poses[:, 4, :3])[:, 1]
    _require(
        lateral.min() > 0.092 and lateral.max() < 0.41,
        "unsafe step width; split the movement",
    )
    block = np.c_[
        frame.yaw.apply(poses[:, :, :3].reshape(-1, 3)) + frame.origin,
        quat(frame.yaw * rot(poses.reshape(-1, 7))),
    ]
    world = block.reshape(-1, 5, 7)
    world[0] = reference
    return Path(world, steps, grip)
