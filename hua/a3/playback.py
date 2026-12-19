"""Inspect an A3 recording in the native MuJoCo viewer, without stepping physics."""

import json
import math
import time
from pathlib import Path
from queue import SimpleQueue

import mujoco as mj
import numpy as np

from .model import recorded_kitchen


def load_recording(folder, *, with_velocity=True):
    """Read an original log or a sampled visualization, keeping physics timing intact."""
    folder = Path(folder)
    if folder.name in ("physics.npz", "replay.npz"):
        path, folder = folder, folder.parent
    else:
        path = folder / "physics.npz"
        if not path.exists() and (folder / "replay.npz").is_file():
            path = folder / "replay.npz"
    scene = json.loads((folder / "scene.json").read_bytes())
    if scene.get("robot") != "a3" or scene.get("scene") != "kitchen":
        raise ValueError("Expected a saved A3 kitchen world")
    model = recorded_kitchen(scene)
    with np.load(path, allow_pickle=False) as stream:
        step_ms = 1
        if path.name == "replay.npz":
            step_ms = stream["step_ms"].tolist()
            if type(step_ms) is not int or not 1 <= step_ms <= 1000:
                raise ValueError("Invalid replay interval")
        poses = stream["qpos"]
        velocities = stream["qvel"] if with_velocity else None
    if (
        poses.ndim != 2
        or len(poses) < 2
        or poses.shape[1] != model.nq
        or not np.isfinite(poses).all()
        or (
            with_velocity
            and (velocities.shape != (len(poses), model.nv) or not np.isfinite(velocities).all())
        )
    ):
        raise ValueError("Empty or incompatible A3 recording")
    return model, poses, velocities, step_ms


def play(folder, *, start=0, speed=1, once=False):
    import mujoco.viewer as viewer

    model, poses, velocities, step_ms = load_recording(folder)
    dt = step_ms / 1000
    duration = (len(poses) - 1) * dt
    if not 0 <= start < duration or not math.isfinite(speed) or speed <= 0:
        raise ValueError(f"Choose --start within [0, {duration:.3f}) seconds and positive --speed")
    data = mj.MjData(model)
    keys = SimpleQueue()
    cursor, paused = start, False

    def show_pose(t):
        index = min(len(poses) - 1, round(t / dt))
        data.time = index * dt
        data.qpos[:] = poses[index]
        data.qvel[:] = velocities[index]
        mj.mj_fwdPosition(model, data)

    show_pose(cursor)
    print(
        f"MuJoCo · {folder} · {duration:.2f}s · Space pause · ←/→ seek 5s · Home restart",
        flush=True,
    )
    with viewer.launch_passive(
        model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    ) as window:
        with window.lock():
            window.opt.sitegroup[:] = 0
            window.opt.geomgroup[:] = [1, 1, 1, 0, 0, 1]
            window.cam.distance = 2.55
            window.cam.azimuth = -60
            window.cam.elevation = -25
            window.cam.lookat[:] = [*data.qpos[:2], 0.95]
        previous = data.qpos[:2].copy()
        last = time.monotonic()
        while window.is_running():
            now = time.monotonic()
            if not paused:
                cursor += speed * (now - last)
            last = now
            while not keys.empty():
                key = keys.get()
                if key == 32:
                    paused = not paused
                elif key in (262, 263):
                    cursor = max(0, min(duration, cursor + (5 if key == 262 else -5)))
                elif key == 268:
                    cursor = 0
            if cursor >= duration and not paused:
                if once:
                    break
                cursor = start
            with window.lock():
                show_pose(cursor)
                # Follow XY while retaining the user's rotation, pan and zoom.
                if window.cam.type == mj.mjtCamera.mjCAMERA_FREE:
                    window.cam.lookat[:2] += data.qpos[:2] - previous
                previous[:] = data.qpos[:2]
            window.sync()
            time.sleep(max(0, 1 / 60 - (time.monotonic() - now)))
