"""Joint conventions shared by IK, control and proprioception."""

import mujoco as mj
import numpy as np

DT = 0.001
SEED = 1401
SIDES = ("left", "right")
ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
BODY = (
    tuple(f"{side}_{part}_joint" for side in SIDES for part in LEG)
    + (
        "waist_yaw_joint",
        "waist_roll_joint",
        "waist_pitch_joint",
    )
    + tuple(f"{side}_{part}_joint" for side in SIDES for part in ARM)
)


def _camera(body, name, pos, forward, fovy):
    forward = np.array(forward, dtype=float)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    axes = np.column_stack((right, np.cross(right, forward), -forward))
    q = np.empty(4)
    mj.mju_mat2Quat(q, axes.ravel())
    body.add_camera(name=name, pos=pos, quat=q, fovy=fovy)
