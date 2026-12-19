"""AgiBot A3 whole-body HUA-5P tracker with a fused SONIC A3-fast policy."""

import numpy as np

from ..five_point import HZ, rot
from ..simulation import Simulation
from .feedback import StrideFeedback, arm_error
from .policy import Policy


class SonicPlant(Simulation):
    @property
    def prompt_version(self):
        from ..profile import PROMPT_VERSION

        if self.humanlike:
            return 10
        return 4 if self.natural else PROMPT_VERSION

    offsets = np.arange(10)

    def __init__(self, model, viewer=None, *, natural=False, humanlike=False):
        self.controller = Policy()
        super().__init__(model, viewer, natural=natural, humanlike=humanlike)
        # Single linear drive per OP3. Gains are for simulation only.
        self.kp = np.r_[self.controller.kp, 14000, 14000]
        self.kd = np.r_[self.controller.kd, 160, 160]

        self.stride = None
        self.arm_trim = np.zeros(14)
        self.inputs = []
        self._prepare(self.ref[None])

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
        from ..natural import blend_velocity, join_velocity

        incoming = self.join
        self.join = None
        if incoming:
            blend_velocity(path.poses, incoming[0], incoming=True)
        self.stride = StrideFeedback(path) if path.steps > 1 else None
        self._prepare(path.poses)
        frames = path.poses
        ready = None
        cutoff = len(frames) - 1 - min(22, (len(frames) - 1) // 3) - 10
        block = np.concatenate(([self.prev], frames, [frames[-1]] * 2))
        # First policy tick at or after 20% of the walk, excluding settling.
        trigger = (len(frames) - 1 + 4) // 5
        for i in range(len(frames) - 1):
            if self.natural and ready and i == cutoff:
                delta = ready()
                velocity = join_velocity(frames, delta) if delta else None
                if (
                    velocity is not None
                    and np.linalg.norm(self.read()[0, :2] - frames[i, 0, :2]) < 0.18
                ):
                    # Update before the 10-tick encoder window sees the modified tail.
                    blend_velocity(frames, velocity, incoming=False)
                    block[1 : 1 + len(frames)] = frames
                    start = len(frames) - 1 - min(22, (len(frames) - 1) // 3)
                    self.ik.previous = self.joints[start - 1].copy()
                    self.joints[start:] = [self.ik.solve(p) for p in frames[start:]]
                    self.velocity[start:-1] = (
                        self.joints[start + 1 :] - self.joints[start - 1 : -2]
                    ) * (HZ / 2)
                    self.velocity[-1] = (self.joints[-1] - self.joints[-2]) * HZ
                    last = np.argmax(
                        frames[-1 - round((len(frames) - 1) / (2 * path.steps)), 3:, 2]
                    )
                    self.join = (velocity, bool(last == 1))
            self._tick(block[i : i + 5], moving_arms=path.steps == 0)
            if on_progress and path.steps > 1 and i + 1 == trigger:
                ready = on_progress(frames[-1], i + 1, len(frames) - 1)
        self.prev = frames[-2]
        self.ref = frames[-1]
        if self.join is None:
            self.hold(path.settle)
        if path.grip != self.grip:
            at = self.ms
            self.hold(32, grip=path.grip)
            return at
        return None

    def stop_join(self):
        if self.join is not None:
            self.join = None
            self.hold(22)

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
        self._save(folder, **streams, sonic_obs=self.inputs[: self.ticks])
