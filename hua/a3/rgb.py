"""Synchronized MuJoCo RGB observations and pinhole calibration in base_at_obs."""

import struct
import zlib

import mujoco
import numpy as np

WIDTH, HEIGHT = 640, 480
SIDE_SIZE = (1152, 864)
VIEWS = ("head", "left_wrist", "side")


def png(pixels: np.ndarray) -> bytes:
    """Encode a raw RGB frame without overlays or ancillary metadata."""
    # Receipt validation also re-encodes unpacked scanlines as (H, W*3).
    for width, height in ((WIDTH, HEIGHT), SIDE_SIZE):
        if pixels.dtype == np.uint8 and pixels.shape in ((height, width, 3), (height, width * 3)):
            break
    else:
        raise ValueError("Expected a supported camera size and uint8 RGB")

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    header = struct.pack(">2I5B", width, height, 8, 2, 0, 0, 0)
    rows = b"".join(b"\0" + row.tobytes() for row in pixels)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


class Cameras:
    """Use private FK so the simulated state stays frozen during every capture."""

    def __init__(self, model, camera_names=VIEWS, *, detailed_side=False):
        self.camera_names = tuple(camera_names)
        if not self.camera_names or len(set(self.camera_names)) != len(self.camera_names):
            raise ValueError("Expected a non-empty sequence of distinct camera names")
        for name in self.camera_names:
            model.camera(name)  # Validate mounts before allocating a GL context.
        self.model = model
        self._snapshot = mujoco.MjData(model)
        self._sizes = {
            name: SIDE_SIZE if detailed_side and name == "side" else (WIDTH, HEIGHT)
            for name in self.camera_names
        }
        self._renderers = {}
        try:
            for width, height in dict.fromkeys(self._sizes.values()):
                self._renderers[width, height] = mujoco.Renderer(model, height=height, width=width)
        except Exception:
            self.close()
            raise
        self._options = mujoco.MjvOption()
        self._options.geomgroup[3:] = 0  # Only surfaces. Ignore collision proxies.
        self._options.sitegroup[:] = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def _calibration(self, name, base):
        # OpenGL camera axes (right, up, back) to image (right, down, forward).
        origin, rotation = base
        camera = self._snapshot.camera(name)
        transform = np.eye(4)
        transform[:3, :3] = rotation.T @ camera.xmat.reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
        transform[:3, 3] = rotation.T @ (camera.xpos - origin)
        fovy = self.model.camera(name).fovy[0]
        width, height = self._sizes[name]
        f = round(float(height / (2 * np.tan(np.deg2rad(fovy) / 2))), 9)
        # Integer u,v index pixel centers, beginning at (0,0) in the top left.
        intrinsic = [
            [f, 0.0, (width - 1) / 2],
            [0.0, f, (height - 1) / 2],
            [0.0, 0.0, 1.0],
        ]
        return {
            "name": name,
            "K": intrinsic,
            "T_base_at_obs_camera": transform.tolist(),
        }

    def frames(self, data, base) -> tuple[list[np.ndarray], list[dict]]:
        """Return RGB arrays and calibration records in the same mount order.

        base is (origin, rotation) of the observed base frame in world coordinates.
        Only this rendering snapshot needs the scene state. No depth, object pose
        or segmentation channel is included in the returned observation.
        """
        frame = self._snapshot
        frame.time = data.time
        frame.qpos[:] = data.qpos
        if self.model.nmocap:
            frame.mocap_pos[:] = data.mocap_pos
            frame.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(self.model, frame)
        mujoco.mj_comPos(self.model, frame)
        mujoco.mj_camlight(self.model, frame)
        images, calibration = [], []
        for name in self.camera_names:
            renderer = self._renderers[self._sizes[name]]
            renderer.update_scene(frame, camera=name, scene_option=self._options)
            images.append(renderer.render())
            calibration.append(self._calibration(name, base))
            if SIDE_SIZE in self._sizes.values():
                calibration[-1]["size_px"] = list(self._sizes[name])
        return images, calibration
