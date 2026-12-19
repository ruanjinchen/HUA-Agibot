"""Shape the provider's own wrist goals using only body and tool kinematics."""

import numpy as np

from .five_point import HZ, _rotation, ease, quat, rot


def free_arms(a, body, obs, grip):
    """Only swing a low, otherwise uncommanded arm. The left tool may be busy."""
    arms = []
    for i in (1, 2):
        if i == 1 and (obs["grip"] or grip):
            continue
        if (
            a[i, 2] < 1.0
            and abs(a[i, 0]) < 0.24
            and np.linalg.norm(body[i, :3] - a[i, :3]) < 0.01
            and (rot(body[i]) * rot(a[i]).inv()).magnitude() < 0.035
        ):
            arms.append(i)
    return arms


def reach(poses, a, b, obs):
    """Interpolate the pinch center so tool rotation cannot sweep a long arc.

    Overlap elevation and extension, leading upward travel and trailing downward
    travel. Fade the arc away on precise adjustments and straight insertions.
    """
    t = np.linspace(0, 1, len(poses))
    u = ease(t)
    for i, side in enumerate(("left", "right"), 1):
        offset = np.asarray(obs[side + "_tcp_offset"])
        r0, r1 = rot(a[i]), rot(b[i])
        start = a[i, :3] + r0.apply(offset)
        delta = b[i, :3] + r1.apply(offset) - start
        horizontal = np.linalg.norm(delta[:2])
        scale = ease(horizontal / 0.18)
        lift = scale * ease(abs(delta[2]) / 0.16)
        # Front-load the vertical component when lifting, reverse on return.
        lead = 0.28 * lift
        early, late = ease(t / (1 - lead)), ease((t - lead) / (1 - lead))
        xy, z = (late, early) if delta[2] > 0 else (early, late)
        tcp = start + xy[:, None] * delta
        arch = 0.026 * scale * (1 - lift) * (4 * u * (1 - u)) ** 2
        tcp[:, 2] = start[2] + z * delta[2] + arch
        # Begin turning the tool before full extension and finish aligned.
        orientation = _rotation(r0, r1, ease(t / (1 - 0.12 * scale)))
        poses[:, i, :3] = tcp - orientation.apply(offset)
        poses[:, i, 3:] = quat(orientation)
        poses[0, i], poses[-1, i] = a[i], b[i]


def carry(poses, a, body, obs):
    """Time a requested change of carry pose inside a step sequence.

    Retract early, extend late. A stationary body-relative goal stays unchanged.
    Neither the destination nor the grasp orientation is chosen here.
    """
    offset = np.asarray(obs["left_tcp_offset"])
    start, end = a[1], body[1]
    r0, r1 = rot(start), rot(end)
    p = start[:3] + r0.apply(offset)
    q = end[:3] + r1.apply(offset)
    shortening = np.linalg.norm(p[:2]) - np.linalg.norm(q[:2])
    if abs(shortening) < 0.02:
        return
    t = np.linspace(0, 1, len(poses))
    seconds = (len(poses) - 1) / HZ
    angle = (r1 * r0.inv()).magnitude()
    duration = max(1.3, 2 * np.linalg.norm(p - q) / 0.35, 2 * angle / 1.2)
    fraction = min(1, duration / seconds)
    u = ease(t / fraction) if shortening > 0 else ease((t - 1 + fraction) / fraction)
    # Retain the base interpolation, including sway and landing correction.
    new_r = _rotation(r0, r1, u)
    new_xyz = p + u[:, None] * (q - p) - new_r.apply(offset)
    old_xyz = start[:3] + ease(t)[:, None] * (end[:3] - start[:3])
    heading = rot(poses[:, 1]) * _rotation(r0, r1, ease(t)).inv()
    poses[1:-1, 1, :3] += heading.apply(new_xyz - old_xyz)[1:-1]
    poses[1:-1, 1, 3:] = quat(heading * new_r)[1:-1]
