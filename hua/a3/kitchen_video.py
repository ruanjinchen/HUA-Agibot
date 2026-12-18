"""Spectator-only kitchen cinematography. Called after physics and decisions are saved."""

import mujoco as mj
import numpy as np


def _smooth(track, sigma):
    """Filter the camera only. Poses sent to MuJoCo are always the original samples."""
    radius = 3 * sigma
    weights = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel = weights / weights.sum()
    return np.column_stack(
        [np.convolve(np.pad(c, radius, mode="edge"), kernel, mode="valid") for c in track.T]
    )


def camera_path(model, poses, hand):
    """New rollouts have their own timing and route. Track the base or the gripper."""
    w, x, y, z = poses[:, 3:7].T
    heading = np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    yaw = _smooth(heading[:, None], 6 if hand else 10)[:, 0]
    if hand:
        data = mj.MjData(model)
        tcp = data.site("left_tcp")
        centers = np.empty((len(poses), 3))
        for q, xyz in zip(poses, centers, strict=True):
            data.qpos[:] = q
            mj.mj_fwdPosition(model, data)
            xyz[:] = tcp.xpos
        # Keep the spectator behind the lowered hand so the table edge cannot
        # block the approach. Orbit toward the fingertips as the gripper rises.
        height = _smooth(centers[:, 2:3], 9)[:, 0]
        raised = np.clip((height - 0.775) / 0.245, 0, 1)
        raised = raised**2 * (3 - 2 * raised)
        for center, angle, t in zip(_smooth(centers, 2), yaw, raised, strict=True):
            center[2] -= 0.025
            yield center, np.degrees(angle) - 55 - 70 * t, -16 - 15 * t, 0.51, 48
        return

    # Keep the larger robot centered in frame, looking from the front left.
    xy = _smooth(poses[:, :2], 6)
    for center, angle in zip(xy, yaw, strict=True):
        # Orbit to the rear-left before the stove wall would hide the subject.
        t = np.clip((center[0] - 0.1) / 1.7, 0, 1)
        t = t * t * (3 - 2 * t)
        azimuth = np.degrees(angle) - 126 + 66 * t
        center += 0.09 * np.array([np.cos(angle), np.sin(angle)])
        yield (*center, 0.93), azimuth, -13 - 12 * t, 2.65 - 0.28 * t, 44 + 4 * t
