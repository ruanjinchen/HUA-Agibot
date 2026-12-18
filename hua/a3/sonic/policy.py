"""A3-fast 089 / 136k. AgiBot's a3_exp023 profile, in HUA named motor order.

The simulator indexes by joint name (legs, waist, arms). Only the network uses
Isaac Lab order. The A3 URDF itself starts with the waist and both arms.
"""

import numpy as np
import onnxruntime as ort

from ..assets import verified_policy

TO_LAB = np.array(
    [
        0,
        6,
        12,
        1,
        7,
        13,
        2,
        8,
        14,
        3,
        9,
        15,
        22,
        4,
        10,
        16,
        23,
        5,
        11,
        17,
        24,
        18,
        25,
        19,
        26,
        20,
        27,
        21,
        28,
    ]
)
TO_MOTOR = np.argsort(TO_LAB)
DEFAULT = np.array(
    [-0.1311, 0.0056, -0.0348, 0.2468, -0.1204, -0.0078]
    + [-0.1311, -0.0056, 0.0348, 0.2468, -0.1204, 0.0078]
    + [0, 0, 0]
    + [0.3, 0.12, 0, 0.8, 0, 0, 0]
    + [0.3, -0.12, 0, 0.8, 0, 0, 0]
)
KP = np.array([80, 120, 80, 250, 60, 60] * 2 + [85, 50, 50] + [40, 40, 30, 30, 30, 20, 20] * 2)
KD = np.array([3, 4, 3, 8, 1.2, 1.2] * 2 + [3, 2, 2] + [3, 3, 2, 2, 2, 2, 2] * 2)
EFFORT = np.array(
    [220, 220, 220, 300, 118.2, 54.75] * 2 + [200, 42, 105] + [60, 60, 24, 24, 24, 6, 6] * 2
)
SCALE = 0.25 * EFFORT / KP


def reference(base, joints, velocities, rotations):
    """Ten consecutive 50 Hz frames, with the first two columns of relative rotation."""
    return np.concatenate(
        (
            joints[:, TO_LAB].ravel(),
            velocities[:, TO_LAB].ravel(),
            (base.T @ rotations)[:, :, :2].ravel(),
        ),
        dtype=np.float32,
    )


class Policy:
    kp, kd = KP, KD

    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            verified_policy(), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.history = None
        self.action = np.zeros(29, dtype=np.float32)

    def step(self, base, omega, q, dq, joints, velocities, rotations):
        ref = reference(base, joints, velocities, rotations)
        relative = q.astype(np.float32) - DEFAULT.astype(np.float32)
        sample = np.concatenate(
            (omega, relative[TO_LAB], dq[TO_LAB], self.action, -base[2]), dtype=np.float32
        )
        if not np.isfinite(sample).all() or not np.isfinite(ref).all():
            raise ValueError("nonfinite A3-fast input")
        if self.history is None:
            self.history = np.tile(sample, (10, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = sample
        # Term-first history, oldest sample first within each field.
        fields = np.split(self.history, [3, 32, 61, 90], axis=1)
        self.packet = np.concatenate([ref, *(x.ravel() for x in fields)])
        raw = self.model.run(["action"], {"obs_dict": self.packet[None]})[0][0]
        if raw.shape != (29,) or not np.isfinite(raw).all():
            raise RuntimeError("invalid A3-fast output")
        self.action = np.clip(raw, -20, 20)
        return DEFAULT + SCALE * self.action[TO_MOTOR], raw
