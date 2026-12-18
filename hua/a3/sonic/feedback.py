"""Proprioceptive tracking for the joint motion encoder. No task or environment input."""

import mujoco as mj
import numpy as np

from ..five_point import HZ, rot
from .ik import ORIENTATION_SCALE


class StrideFeedback:
    """Trim step length from horizontal odometry, preserving the foot contact schedule.

    The encoder sees relative joint motion and orientation, so a global XY error
    is invisible to it. The signed phase is foot progress minus pelvis progress,
    in seconds. Multiplying by a velocity correction gives a local stride offset.
    """

    def __init__(self, path, *, leg_length=0.785):
        self.leg_length = leg_length
        n = len(path.poses) - 1
        progress = np.zeros((n + 1, 2))
        for step in range(path.steps):
            start = round(step * n / path.steps)
            end = round((step + 1) * n / path.steps)
            foot = int(np.argmax(path.poses[(start + end) // 2, 3:, 2]))
            t = np.clip((np.linspace(0, 1, end - start + 1) - 0.06) / 0.88, 0, 1)
            landing = min(1, (step + 1) / (path.steps - 1))
            x = progress[start, foot]
            progress[start : end + 1, foot] = x + (landing - x) * (t * t * (3 - 2 * t))
            progress[end:, foot] = progress[end, foot]
        self.phase = (progress - np.linspace(0, 1, n + 1)[:, None]) * n / HZ
        self.rate = np.gradient(self.phase, axis=0) * HZ
        self.rate[[0, -1]] = 0
        self.error = np.zeros(2)
        travel = path.poses[-1, 0, :2] - path.poses[0, 0, :2]
        # Compensate for the short stride observed with A3 rigid feet at 50 Hz.
        self.bias = 0.16 * travel / max(0.05, np.linalg.norm(travel))

    def apply(self, delta, ids, rotations, joints, velocities):
        self.error = 0.91 * self.error + 0.09 * delta
        speed = np.clip(2 * self.error + self.bias, -0.40, 0.40)
        # Small-angle correction about the hip with the opposite ankle rotation.
        local = (speed @ rotations[:, :2, :2]) / self.leg_length
        shift = np.zeros((len(ids), 6))
        shift[:, 0] = -local[:, 0]
        shift[:, 1] = local[:, 1]
        shift[:, 4:6] = -shift[:, :2]
        for side in range(2):
            leg = slice(6 * side, 6 * side + 6)
            joints[:, leg] += shift * self.phase[ids, side, None]
            velocities[:, leg] += shift * self.rate[ids, side, None]


def arm_error(ik, base, q, desired, measured):
    """Resolve absolute wrist pose error through the arm Jacobians, in the pelvis frame."""
    model, data = ik.model, ik.data
    data.qpos[ik.q] = q
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    dr = (rot(desired[1:3]) * rot(measured[1:3]).inv()).as_rotvec()
    delta = np.column_stack((desired[1:3, :3] - measured[1:3, :3], dr * ORIENTATION_SCALE))
    delta[:, :3] = delta[:, :3] @ base
    delta[:, 3:] = delta[:, 3:] @ base
    error = np.empty(14)
    for i in range(2):
        jac = ik.jac[i]
        mj.mj_jacBody(model, data, jac[:3], jac[3:], ik.links[i])
        arm = jac[:, ik.v[15 + 7 * i : 22 + 7 * i]]
        arm[3:] *= ORIENTATION_SCALE
        error[7 * i : 7 * i + 7] = arm.T @ np.linalg.solve(
            arm @ arm.T + np.eye(6) * 0.0005, delta[i]
        )
    return error
