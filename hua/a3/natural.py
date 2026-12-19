"""Robot-only measurements and bounded IK preflight for the optional A3 planner."""

import mujoco as mj
import numpy as np

from .five_point import rot
from .model import BODY, LINKS, fixture
from .sonic.ik import ReferenceIK
from .sonic.policy import DEFAULT


def dimensions(plant):
    m, d = plant.model, plant.data
    root = m.body(LINKS[0]).id
    mj.mj_fwdPosition(m, d)

    def size(mask):
        vertices = []
        for i in np.flatnonzero(mask & (m.geom_type == mj.mjtGeom.mjGEOM_MESH)):
            mesh = m.geom_dataid[i]
            start = m.mesh_vertadr[mesh]
            vs = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
            vertices.append(vs @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i])
        return np.ptp(np.vstack(vertices), axis=0).round(4).tolist()

    specs = {
        "neutral_xyz_extent_m": size(m.body_rootid[m.geom_bodyid] == root),
        "mass_kg": round(float(m.body_subtreemass[root]), 3),
        "joint_limits_rad": {name: m.joint(name).range.round(4).tolist() for name in BODY},
    }
    for side, foot in zip(("left", "right"), LINKS[3:], strict=True):

        def joint(name, prefix=side):
            return d.joint(prefix + "_" + name + "_joint").xanchor

        def lengths(*names, anchor=joint):
            return (
                np.linalg.norm(np.diff([anchor(n) for n in names], axis=0), axis=1)
                .round(4)
                .tolist()
            )

        specs[side] = {
            "upper_arm_forearm_m": lengths("shoulder_roll", "elbow", "wrist_yaw"),
            "thigh_shin_m": lengths("hip_roll", "knee", "ankle_pitch"),
            "foot_xyz_m": size(m.geom_bodyid == m.body(foot).id),
        }
    specs["shoulder_width_m"] = round(
        float(
            np.linalg.norm(
                d.joint("left_shoulder_roll_joint").xanchor
                - d.joint("right_shoulder_roll_joint").xanchor
            )
        ),
        4,
    )
    return specs


def proprio(sim, f):
    d = sim.data

    def local(x):
        return f.yaw.inv().apply(x - sim.origin - f.origin).round(5).tolist()

    reach = {}
    for side in ("left", "right"):
        shoulder = d.joint(side + "_shoulder_roll_joint").xanchor
        radius = sum(sim.specs[side]["upper_arm_forearm_m"])
        reach[side] = {
            "shoulder_xyz": local(shoulder),
            "wrist_radius_est_m": round(radius, 4),
            "current_extension_m": round(
                float(np.linalg.norm(d.body(side + "_wrist_yaw_Link").xpos - shoulder)), 4
            ),
        }
        if sim.humanlike:
            reach[side]["elbow_xyz"] = local(d.joint(side + "_elbow_joint").xanchor)
    return {
        "a3": sim.specs,
        "reach": reach,
        "com_xyz": local(d.subtree_com[sim.plant.pelvis]),
        "joint_rad": {name: round(float(d.joint(name).qpos[0]), 5) for name in BODY},
    }


class Reach:
    def __init__(self, *, humanlike=False):
        self.humanlike = humanlike
        self.ik = ReferenceIK(fixture(tools=False).compile(), DEFAULT, humanlike=humanlike)
        self.lead = None
        self.lift_first = True
        self.original = None

    def check(self, poses, obs):
        ik = self.ik
        q = np.array([obs["joint_rad"][name] for name in BODY])
        for p in poses[np.linspace(0, len(poses) - 1, 9, dtype=int)]:
            for _ in range(2):
                q = ik.solve(p, seed=q)
            ik.data.qpos[ik.q] = q
            mj.mj_kinematics(ik.model, ik.data)
            frame = ik.rotation * rot(p[0]).inv()
            xyz = ik.origin + frame.apply(p[1:, :3] - p[0, :3])
            for i, side in enumerate(("left", "right")):
                err = xyz[i] - ik.data.xpos[ik.links[i]]
                angle = (
                    (frame * rot(p[i + 1])).inv()
                    * rot(np.r_[np.zeros(3), ik.data.xquat[ik.links[i]]])
                ).magnitude()
                if np.linalg.norm(err) > 0.05 or angle > 0.38:
                    advice = "step closer first"
                    if err[2] < -0.025:
                        advice = "lower pelvis within limits or lean toward the target"
                    elif angle > 0.38:
                        advice = "rotate wrist less or turn the body first"
                    raise ValueError(
                        f"{side} wrist IK gap {np.linalg.norm(err):.3f} m, {np.degrees(angle):.1f} deg; {advice}"
                    )
            if np.max(np.linalg.norm(xyz[2:] - ik.data.xpos[ik.links[2:]], axis=1)) > 0.06:
                raise ValueError("leg reach exceeded; lower pelvis or shorten step")


def gradual(path, original):
    """Remove the initial frame jump. Feet absorb translation only while swinging."""
    from .five_point import ease

    p = path.poses
    delta = p[0, 0, :3] - original[0, :3]
    n = len(p) - 1
    p[:, :3, :3] -= (1 - ease(np.linspace(0, 1, n + 1)))[:, None, None] * delta
    fraction = np.zeros((n + 1, 2))
    for j in range(path.steps):
        start, end = round(n * j / path.steps), round(n * (j + 1) / path.steps)
        foot = np.argmax(p[(start + end) // 2, 3:, 2])
        x = fraction[start, foot]
        y = min(1, (j + 1) / (path.steps - 1))
        fraction[start : end + 1, foot] = x + (y - x) * ease(np.linspace(0, 1, end - start + 1))
        fraction[end:, foot] = y
    p[:, 3:, :3] -= (1 - fraction[:, :, None]) * delta
    p[0] = original


def blend_velocity(frames, velocity, *, incoming):
    """Quintic Hermite correction with zero displacement and acceleration at both ends."""
    from .five_point import HZ

    n = min(22, (len(frames) - 1) // 3)
    t = np.linspace(0, 1, n + 1)
    h = t**3 * (-4 + 7 * t - 3 * t * t)
    correction = (n / HZ) * h[:, None, None] * velocity
    if incoming:
        frames[: n + 1, :3, :3] -= correction[::-1]
    else:
        frames[-n - 1 :, :3, :3] += correction


def join_velocity(frames, delta):
    from .five_point import HZ, Frame

    a = frames[-1, 0, :3] - frames[0, 0, :3]
    a[2] = 0
    b = Frame.at(frames[-1]).yaw.apply([*delta, 0])
    x, y = np.linalg.norm(a), np.linalg.norm(b)
    if min(x, y) < 0.32 or a @ b < 0.9 * x * y:
        return None
    return 0.5 * min(0.17, x * HZ / (len(frames) - 1), y / 2) * (a / x + b / y)
