"""Shared A3 physical recording, five-point sensors and OP3 control."""

import mujoco as mj
import numpy as np

from . import gripper
from .five_point import HZ, Frame, packet, rot
from .model import LINKS, A3Plant, fixture
from .profile import FLOOR_Z
from .sonic.ik import ReferenceIK


class Simulation:
    """The only live state changes after reset are the integrated motor torques."""

    def __init__(self, model, viewer=None, *, natural=False, humanlike=False):
        self.viewer = viewer
        self.plant = A3Plant(model)
        self.humanlike = humanlike
        self.natural = natural or humanlike
        self.join = None
        if self.natural:
            from .natural import dimensions

            self.specs = dimensions(self.plant)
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
            fixture(tools=False).compile(),
            self.plant.sensors()[3][:29],
            links=LINKS,
            humanlike=humanlike,
        )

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
        extra = {}
        if self.natural:
            from .natural import proprio

            extra = proprio(self, f)
        if self.humanlike:
            for image, camera in zip(photos, cal, strict=True):
                camera.setdefault("size_px", [image.shape[1], image.shape[0]])
        return {
            **extra,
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

    def _save(self, folder, **streams):
        np.savez(
            folder / "physics.npz",
            qpos=self.states,
            ctrl=self.torques,
            qvel=self.velocities,
            **streams,
        )
