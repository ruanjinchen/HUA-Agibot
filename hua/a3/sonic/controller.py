"""AgiBot A3 whole-body HUA-5P tracker with a fused SONIC A3-fast policy."""

import mujoco as mj
import numpy as np

from .. import gripper
from ..five_point import HZ, Frame, packet, rot
from ..model import LINKS, A3Plant, fixture
from ..profile import FLOOR_Z
from .feedback import StrideFeedback, arm_error
from .ik import ReferenceIK
from .policy import Policy


class SonicPlant:
    offsets = np.arange(10)

    def __init__(self, model, viewer=None):
        self.controller = Policy()
        self.viewer = viewer
        self.plant = A3Plant(model)
        # Single linear drive per OP3. Gains are for simulation only.
        self.kp = np.r_[self.controller.kp, 14000, 14000]
        self.kd = np.r_[self.controller.kd, 160, 160]

        self.data = self.plant.data
        self.origin = np.r_[self.data.joint("floating_base").qpos[:2], 0.0]
        self.ref = self.read()
        self.ref[3:, 2:] = [FLOOR_Z, 1.0, 0.0, 0.0, 0.0]
        self.prev = self.ref.copy()
        self.before = None
        self.grip = 0
        self.left_slide = gripper.OPEN
        self.torques = []
        self.states = [self.data.qpos.copy()]
        self.velocities = [self.data.qvel.copy()]
        self.plant.record = self.record
        self.logs = []
        self.ticks = 0

        self.ik = ReferenceIK(
            fixture(tools=False).compile(), self.plant.sensors()[3][:29], links=LINKS
        )
        self.stride = None
        self.arm_trim = np.zeros(14)
        self.inputs = []
        self._prepare(self.ref[None])

    def record(self, ctrl, qpos, qvel):
        self.torques.append(ctrl)
        self.states.append(qpos)
        self.velocities.append(qvel)
        if self.viewer and len(self.torques) % 20 == 0:
            self.viewer.tick(len(self.torques), qpos)

    def read(self):
        self.plant.sensors()
        links = [self.data.body(name) for name in LINKS]
        return np.array([np.r_[link.xpos - self.origin, link.xquat] for link in links])

    def observe(self, cameras, version, *, reference=None):
        reference = self.ref if reference is None else reference
        f = Frame.at(reference)
        actual = f.local(self.read())
        ref = f.local(reference)
        photos, cal = cameras.frames(self.data, (f.origin + self.origin, f.yaw.as_matrix()))
        return {
            "state_version": version,
            "frame_in_start_xy_yaw_deg": [
                *f.origin[:2],
                np.rad2deg(f.yaw.as_rotvec()[2]),
            ],
            "reference": packet(ref),
            "measured": packet(actual),
            **self._tool_state(actual),
            "grip": self.grip,
            "cameras": cal,
        }, photos

    def _targets(self, joints):
        return np.r_[joints, self.left_slide, gripper.OPEN]

    def _tool_state(self, actual):
        mj.mj_fwdPosition(self.plant.model, self.data)
        result = {}
        for side, idx in (("left", 1), ("right", 2)):
            center, width = gripper.pad_state(self.data, side)
            wrist = self.data.body(LINKS[idx])
            offset = wrist.xmat.reshape(3, 3).T @ (center - wrist.xpos)
            if idx == 1:
                result["left_tcp_xyz"] = (
                    (actual[idx, :3] + rot(actual[idx]).apply(offset)).round(5).tolist()
                )
                result["left_jaw_width"] = round(float(width), 5)
            result[side + "_tcp_offset"] = offset.round(6).tolist()
        return result

    def _tick(self, window, settling=False, *, moving_arms=False):
        measured = self.read()
        base, _, omega, q, dq = self.plant.sensors()
        if measured[0, 2] < 0.72 or base[2, 2] < 0.65:
            raise RuntimeError("lost balance")
        desired = window[1]
        feed, joints, raw = self._track(
            window, measured, omega, q[:29], dq[:29], settling, moving_arms
        )
        now = (self._targets(joints), self.kp, self.kd)
        self.plant.transition(self.before or now, now)
        self.logs.append((desired, feed, measured, now[0], raw))
        self.before = now
        self.ticks += 1

    @property
    def ms(self):
        return self.ticks * 20

    def hold(self, n, *, trim=True, grip=None):
        if grip is not None:
            self.grip = grip
            # Zero endpoint speed and acceleration limit overshoot at full closure.
            # Use the previous command, so holding an object keeps the closing effort.
            start = self.left_slide
            goal = gripper.CLOSED if grip else gripper.OPEN
        for i in range(n):
            if grip is not None:
                t = min(1.0, (i + 1) / (HZ / 2))
                u = t**3 * (10 - 15 * t + 6 * t**2)
                self.left_slide = start + (goal - start) * u
            self._tick(np.stack([self.prev] + [self.ref] * 4), trim and i >= 9)
            self.prev = self.ref

    def _prepare(self, poses):
        # Project only the current accepted action. Lookahead never spans a decision.
        self.joints = np.array([self.ik.solve(frame) for frame in poses])
        self.velocity = np.zeros_like(self.joints)
        if len(poses) > 2:
            self.velocity[1:-1] = (self.joints[2:] - self.joints[:-2]) * (HZ / 2)
        self.rotation = rot(poses[:, 0]).as_matrix()
        self.index = 0

    def execute(self, path, *, on_progress=None):
        if not np.array_equal(path.poses[0], self.ref):
            raise ValueError("reference changed")
        self.stride = StrideFeedback(path) if path.steps > 1 else None
        self._prepare(path.poses)
        frames = path.poses
        block = np.concatenate(([self.prev], frames, [frames[-1]] * 2))
        # First policy tick at or after 20% of the walk, excluding settling.
        trigger = (len(frames) - 1 + 4) // 5
        for i in range(len(frames) - 1):
            self._tick(block[i : i + 5], moving_arms=path.steps == 0)
            if on_progress and path.steps > 1 and i + 1 == trigger:
                on_progress(frames[-1], i + 1, len(frames) - 1)
        self.prev = frames[-2]
        self.ref = frames[-1]
        self.hold(78 if path.steps == 0 else 46)
        if path.grip != self.grip:
            at = self.ms
            self.hold(32, grip=path.grip)
            return at
        return None

    def _track(self, window, measured, omega, q, dq, settling, moving_arms):
        ids = np.minimum(self.index + self.offsets, len(self.joints) - 1)
        base = rot(measured[0]).as_matrix()
        joints = self.joints[ids]
        velocities = self.velocity[ids]
        rotations = self.rotation[ids]
        walking = self.stride is not None and self.index < len(self.joints)
        if walking:
            self.stride.apply(
                window[1, 0, :2] - measured[0, :2], ids, rotations, joints, velocities
            )

        # Large arm excursions can suppress stepping in the motion encoder.
        # Temper the arm reference during walking, then restore the displacement
        # on the decoded targets. Keep the original reference for arm feedback.
        arm = joints[0, 15:].copy()
        offset = np.zeros(14)
        if walking:
            excursion = np.linalg.norm(self.joints[0, 15:] - self.ik.rest[15:])
            weight = 0.6 * np.clip((excursion - 0.1) / 0.5, 0, 1)
            offset = weight * (arm - self.ik.rest[15:])
            joints[:, 15:] += weight * (self.ik.rest[15:] - joints[:, 15:])
            velocities[:, 15:] *= 1 - weight
        targets, raw = self.controller.step(base, omega, q, dq, joints, velocities, rotations)
        self.index += 1
        # Body-relative arms while stepping, absolute wrist tracking at rest.
        if (
            not moving_arms
            and not settling
            and self.index <= len(self.joints)
            and len(self.joints) > 1
        ):
            error = arm - q[15:]
        else:
            error = arm_error(self.ik, base, q, window[1], measured)
        error = np.clip(error, -0.5, 0.5)
        self.arm_trim = np.clip(self.arm_trim + 3.0 / HZ * error, -0.95, 0.95)
        targets[15:] += offset
        targets[15:] += self.arm_trim + 0.6 * error
        self.inputs.append(self.controller.packet)
        return window, targets, raw

    def save(self, folder):
        names = ("nominal", "windows", "measured", "targets", "raw")
        streams = dict(zip(names, zip(*self.logs, strict=True), strict=True)) if self.logs else {}
        np.savez(
            folder / "physics.npz",
            qpos=self.states,
            ctrl=self.torques,
            qvel=self.velocities,
            **streams,
            sonic_obs=self.inputs[: self.ticks],
        )
