"""Simulation-only A3 biped gait with independent upper-body inverse kinematics.

A preview of the planned support feet drives the horizontal COM trajectory.
At 250 Hz solve constrained inverse dynamics for the floating base and legs,
given the 50 Hz waist/arm IK reference. Only motor torques enter MuJoCo.
"""

import mujoco as mj
import numpy as np
from scipy.ndimage import convolve1d
from scipy.spatial.transform import Rotation as R

from . import gripper
from .five_point import HZ, ease, rot
from .model import LINKS
from .simulation import Simulation

SUBSTEPS = 5
DT = 1 / (HZ * SUBSTEPS)
GAINS = np.array([5] * 2 + [28] * 4 + [38] * 12)
# Waist and arms, in radians per 20 ms tick squared.
ACCEL = np.array([5.0] * 3 + [15.0] * 14) / HZ**2


def gait(poses, steps, settle):
    """Retain the requested landings. Use double support to start and brake."""
    count = len(poses) - 1
    t = np.arange((count + settle) * SUBSTEPS + 1) * DT
    feet = np.repeat(poses[None, 0, 3:, :3], len(t), axis=0)
    yaw = np.repeat(rot(poses[0, 3:]).as_euler("xyz")[None, :, 2], len(t), axis=0)
    load = np.full(len(t), 0.5)
    pelvis = poses[[0, -1], 0]
    heights = np.minimum(pelvis[:, 2], 1.069)
    h = heights[0] + (heights[1] - heights[0]) * ease(t * HZ / count)
    rpy = np.unwrap(rot(pelvis).as_euler("xyz"), axis=0)
    blend = ease(t * HZ / count)
    if steps:
        start, stop = 0.53, t[-1] - 0.52
        duration = (stop - start) / steps
        ds = min(0.075, duration * 0.08)
        h -= 0.035 * ease(t / start) * ease((t[-1] - t) / 0.50)
        blend = ease((t - start) / (stop - start))
        for j in range(steps):
            target = poses[round(count * (j + 1) / steps), 3:]
            k = np.argmax(poses[round(count * (j + 0.5) / steps), 3:, 2])
            s = start + duration * j
            # Left load goes to zero on left swing, one on right swing.
            load += (k - 0.5) * (
                ease((t - s + ds) / (2 * ds)) - ease((t - s - duration + ds) / (2 * ds))
            )
            u = np.clip((t - s - ds) / (duration - 2 * ds), 0, 1)
            feet[:, k] += ease(u)[:, None] * (target[k, :3] - feet[-1, k])
            feet[:, k, 2] += 0.025 * 64 * (u * (1 - u)) ** 3
            end = rot(target[k]).as_euler("xyz")[2]
            yaw[:, k] += ease(u) * np.diff(np.unwrap([yaw[-1, k], end]))[0]
    angles = rpy[0] + blend[:, None] * (rpy[1] - rpy[0])
    # Sole compression and centre of pressure relative to the ankle on A3 rigid feet.
    feet[:, :, 2] -= 0.00045
    zmp = feet[:, 1, :2] + (feet[:, 0, :2] - feet[:, 1, :2]) * load[:, None]
    zmp += 0.015 * np.stack([np.cos(angles[:, 2]), np.sin(angles[:, 2])], axis=1)
    # Bounded solution of x'' = (g/h) (x - zmp), extended at rest on each end.
    x = np.arange(-int(2 / DT), int(2 / DT) + 1) * DT
    kernel = np.exp(-abs(x) * np.sqrt(9.81 / 0.91))
    com = convolve1d(zmp, kernel / kernel.sum(), axis=0, mode="nearest")
    tasks = np.c_[com, h, angles, feet.reshape(len(t), 6), yaw]
    speed = np.gradient(tasks, DT, axis=0)
    return tasks, speed, np.gradient(speed, DT, axis=0), load


class Balance:
    def __init__(self, plant):
        self.plant = plant
        self.links = [plant.model.body(n).id for n in LINKS[3:]]
        self.dofs = np.r_[plant.root : plant.root + 6, plant.v[:29]]
        self.last = None
        self.mass = np.empty((plant.model.nv, plant.model.nv))

    def torque(self, pos, vel, acc, load, upper, rate):
        plant = self.plant
        m, d = plant.model, plant.data
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        ix = self.dofs
        # 18 tasks: COM XY, pelvis Z and orientation, two sole poses.
        jac = np.zeros((18, m.nv))
        mj.mj_jacSubtreeCom(m, d, jac[:3], plant.pelvis)
        jac[2] = 0
        jac[2, plant.root + 2] = 1
        base = d.xmat[plant.pelvis].reshape(3, 3)
        jac[3:6, ix[3:6]] = base
        for k, body in enumerate(self.links):
            mj.mj_jacBody(m, d, jac[6 + k * 3 : 9 + k * 3], jac[12 + k * 3 : 15 + k * 3], body)
        error = np.zeros(18)
        error[:2] = pos[:2] - d.subtree_com[plant.pelvis, :2]
        error[2] = pos[2] - d.xpos[plant.pelvis, 2]
        error[3:6] = (R.from_euler("xyz", pos[3:6]) * R.from_matrix(base).inv()).as_rotvec()
        feet = d.xpos[self.links]
        error[6:12] = pos[6:12] - feet.ravel()
        actual = R.from_matrix(d.xmat[self.links].reshape(-1, 3, 3))
        error[12:] = (R.from_euler("z", pos[12:, None]) * actual.inv()).as_rotvec().ravel()
        speed = jac @ d.qvel
        curvature = 0 if self.last is None else (jac - self.last) @ d.qvel / DT
        self.last = jac
        jac = jac[:, ix]
        v, a = np.zeros(18), np.zeros(18)
        v[:12], a[:12] = vel[:12], acc[:12]
        v[14::3], a[14::3] = vel[12:], acc[12:]
        desired = a + 2 * GAINS * (v - speed) + GAINS**2 * error - curvature
        qdd = np.zeros(35)
        qdd[18:] = 32**2 * (upper - d.qpos[plant.q[12:29]]) + 64 * (rate - d.qvel[ix[18:]])
        qdd[:18] = np.linalg.solve(jac[:, :18], desired - jac[:, 18:] @ qdd[18:])
        mj.mj_fullM(m, self.mass, d.qM)
        tau = self.mass[np.ix_(ix, ix)] @ qdd + d.qfrc_bias[ix]
        # Cancel the six unactuated root forces with a planned ground reaction.
        # Never apply the wrench to the robot. Only the resulting motor torques
        # and actual collisions can move the free base.
        weights = [load, 1 - load]
        forces = np.outer(weights, tau[:3])
        moment = base @ tau[3:6] - np.cross(feet - d.xpos[plant.pelvis], forces).sum(axis=0)
        wrench = np.r_[forces.ravel(), np.outer(weights, moment).ravel()]
        return tau[6:] - jac[6:, 6:].T @ wrench


class WalkIK(Simulation):
    """A3 preview gait. IK uses measured stance for reaches and body frame in transit."""

    @property
    def prompt_version(self):
        if self.humanlike:
            return 9
        return 8 if self.natural else 7

    def __init__(self, model, viewer=None, *, natural=False, humanlike=False):
        super().__init__(model, viewer, natural=natural, humanlike=humanlike)
        self.balance = Balance(self.plant)
        self.upper = self.plant.sensors()[3][12:29].copy()
        self.rate = np.zeros(17)
        self.walking = False
        self.closing = None
        self.schedule = None

    def _schedule(self, frames, steps, settle):
        world = frames.copy()
        world[:, :, :3] += self.origin
        self.schedule = iter(zip(*gait(world, steps, settle), strict=True))

    def hold(self, n, *, trim=True, grip=None):
        if self.schedule is None:
            self._schedule(np.stack([self.ref, self.ref]), 0, n - 1)
        if grip and not self.grip:
            self.closing = self.ticks
        super().hold(n, trim=trim, grip=grip)
        self.closing = self.schedule = None

    def execute(self, path, *, on_progress=None):
        frames = path.poses
        if not np.array_equal(frames[0], self.ref):
            raise ValueError("reference changed")
        self._schedule(frames, path.steps, path.settle)
        self.walking = path.steps > 0
        count = len(frames) - 1
        block = np.concatenate(([self.prev], frames, [frames[-1]] * 2))
        for i in range(count):
            self._tick(block[i : i + 5])
            if on_progress and path.steps > 1 and i + 1 == (count + 4) // 5:
                on_progress(frames[-1], i + 1, count)
        self.prev, self.ref = frames[-2], frames[-1]
        self.hold(path.settle)
        self.walking = False
        if path.grip != self.grip:
            at = self.ms
            self.hold(32, grip=path.grip)
            return at
        return None

    def _tick(self, window, settling=False):
        p, d = self.plant, self.data
        measured = self.read()
        if measured[0, 2] < 0.72 or rot(measured[0]).as_matrix()[2, 2] < 0.65:
            raise RuntimeError("lost balance")
        reference = window[1].copy()
        if not self.walking:
            reference[0] = measured[0]
        if self.closing is not None:
            # OP3 pads advance about 21 mm along local +X as the linkage
            # closes. Retract during closure and ease back after contact.
            t = (self.ticks - self.closing) / HZ
            retreat = 0.021 * ease(t / 0.22) * (1 - ease((t - 0.36) / 0.32))
            reference[1, :3] -= rot(reference[1]).apply([retreat, 0, 0])
        # Only take the waist and arm solution. No IK leg target is actuated.
        goal = self.ik.solve(reference)[12:]
        velocity = np.clip(0.18 * (goal - self.upper), -2.6 / HZ, 2.6 / HZ)
        previous = self.rate / HZ
        delta = previous + np.clip(velocity - previous, -ACCEL, ACCEL)
        target = np.clip(self.upper + delta, self.ik.lo[12:], self.ik.hi[12:])
        self.rate = (target - self.upper) * HZ
        jaws = np.array([self.left_slide, gripper.OPEN])
        for k in range(SUBSTEPS):
            point = next(self.schedule)
            if k == 0:
                self.logs.append((window[1], measured, point[0], point[3], target))
            upper = self.upper + self.rate * (k * DT)
            tau = self.balance.torque(*point, upper, self.rate)
            if not np.isfinite(tau).all() or np.max(abs(tau)) > 1500:
                raise RuntimeError("walk-ik lost support or reached a singular posture")
            for _ in range(4):
                tools = 14000 * (jaws - d.qpos[p.q[29:]]) - 160 * d.qvel[p.v[29:]]
                d.ctrl[p.act] = np.clip(np.r_[tau, tools], *p.limits)
                mj.mj_step(p.model, d)
                self.record(d.ctrl.copy(), d.qpos.copy(), d.qvel.copy())
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise RuntimeError("unstable walk-ik simulation")
        self.upper = target
        self.ticks += 1

    def save(self, folder):
        names = ("nominal", "measured", "gait", "left_load", "upper_targets")
        streams = dict(zip(names, zip(*self.logs, strict=True), strict=True)) if self.logs else {}
        self._save(folder, **streams)
