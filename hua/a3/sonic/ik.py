"""Project a HUA-5P sample onto a joint reference for the SONIC motion encoder."""

import mujoco as mj
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from ..five_point import quat, rot
from ..model import BODY, LINKS

# A radian of orientation error contributes as much as 16 cm translation.
ORIENTATION_SCALE = 0.16


def _step(lhs, rhs):
    # The damped normal matrix is positive definite, as are its principal blocks.
    return cho_solve(cho_factor(lhs, check_finite=False), rhs, check_finite=False)


class ReferenceIK:
    """Damped whole-body IK in a private kinematic copy, in HUA joint order.

    The pelvis is prescribed. The four other links supply 24 constraints for
    29 joints. A posture cost resolves redundancy in the waist and arms.
    Only the reference is projected here. No access to live simulation data.
    """

    def __init__(self, model, initial_q, *, links=LINKS):
        self.model, self.data = model, mj.MjData(model)
        joints = [model.joint(name).id for name in BODY]
        self.q = model.jnt_qposadr[joints]
        self.v = model.jnt_dofadr[joints]
        self.lo, self.hi = model.jnt_range[joints].T.copy()
        # Keep the knees on their forward-bending branch and the waist near upright.
        self.lo[[3, 9]] = 0.06
        self.lo[12:15] = [-0.45, -0.23, -0.30]
        self.hi[12:15] = [0.45, 0.23, 0.35]
        self.rest = self._seed(initial_q)
        self.previous = self.rest.copy()
        self.prior = np.zeros(29)
        self.prior[12:15] = np.square([0.020, 0.035, 0.023])
        self.prior[15:] = 0.0018**2
        self.damping = np.diag(self.prior + 0.028**2)
        self.links = [model.body(name).id for name in links[1:]]
        self.jac = np.empty((4, 6, model.nv))
        self.error = np.empty((4, 6))
        mj.mj_kinematics(model, self.data)
        base = self.data.body(links[0])
        self.origin = base.xpos.copy()
        self.rotation = rot(np.r_[base.xpos, base.xquat])

    def _seed(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (29,) or not np.isfinite(q).all():
            raise ValueError("expected 29 finite joint angles")
        return np.clip(q, self.lo, self.hi)

    def solve(self, poses, *, seed=None):
        """Solve one (5, 7) XYZ/WXYZ frame. Explicit seeds leave history unchanged."""
        p = np.asarray(poses, dtype=float)
        if p.shape != (5, 7) or not np.isfinite(p).all():
            raise ValueError("expected five finite XYZ/WXYZ poses")
        if np.max(abs(np.linalg.norm(p[:, 3:], axis=1) - 1)) > 1e-4:
            raise ValueError("expected unit WXYZ quaternions")
        # Move the requested links to the scratch pelvis, without moving any
        # simulated body. This also handles fixed-base kinematic models.
        frame = self.rotation * rot(p[0]).inv()
        xyz = self.origin + frame.apply(p[1:, :3] - p[0, :3])
        target = np.ascontiguousarray(quat(frame * rot(p[1:])))
        q = self.previous.copy() if seed is None else self._seed(seed)
        m, d = self.model, self.data
        for _ in range(5):
            d.qpos[self.q] = q
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            self.error[:, :3] = xyz - d.xpos[self.links]
            for i, body in enumerate(self.links):
                # mju_subQuat gives local rotation error. The Jacobian uses world axes.
                dr = self.error[i, 3:]
                mj.mju_subQuat(dr, target[i], d.xquat[body])
                dr[:] = ORIENTATION_SCALE * (d.xmat[body].reshape(3, 3) @ dr)
            if np.max(abs(self.error)) < 0.00016:
                break
            for jac, body in zip(self.jac, self.links, strict=True):
                mj.mj_jacBody(m, d, jac[:3], jac[3:], body)
                jac[3:] *= ORIENTATION_SCALE
            jac = self.jac.reshape(24, m.nv)[:, self.v]
            lhs = jac.T @ jac + self.damping
            rhs = jac.T @ self.error.ravel() + self.prior * (self.rest - q)
            # If a wrist or ankle hits its limit, let the remaining joints
            # absorb the residual before applying the per-iteration bound.
            step = _step(lhs, rhs)
            bound = np.clip(q + step, self.lo, self.hi) - q
            active = abs(step - bound) > 1e-7
            if np.any(active):
                free = ~active
                rhs = rhs - lhs[:, active] @ bound[active]
                bound[free] = _step(lhs[free][:, free], rhs[free])
                step = bound
            q += np.clip(step, -0.12, 0.12)
            np.clip(q, self.lo, self.hi, out=q)
        if not np.isfinite(q).all():
            raise ValueError("nonfinite SONIC reference")
        if seed is None:
            self.previous = q.copy()
        return q
