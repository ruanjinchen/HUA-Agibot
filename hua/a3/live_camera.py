"""Real-time spectator views isolated from the robot's three observation cameras."""

import copy
import io

import mujoco as mj
import numpy as np
from PIL import Image


class LiveCamera:
    """Render one requested view from a snapshot, on the viewer thread."""

    def __init__(self, model, scene: str, *, width=960, height=540):
        # Both the lens and GL framebuffer belong to this private model. The
        # controller and the RGB recorder keep their own original calibration.
        self.model = m = copy.copy(model)
        self.kitchen = scene == "kitchen"
        self.data = mj.MjData(m)
        self.options = mj.MjvOption()
        self.options.sitegroup[:] = 0
        self.options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
        self.camera = mj.MjvCamera()
        self.camera.type = mj.mjtCamera.mjCAMERA_FREE
        m.vis.global_.offwidth, m.vis.global_.offheight = width, height
        m.vis.quality.offsamples = 2
        self.renderer = mj.Renderer(m, height=height, width=width, max_geom=4500)
        self.last_ms = None

    def _track(self, sim_ms):
        # Use elapsed simulation time, including pauses. Blend the heading
        # vector instead of yaw angles to cross +/- pi without a camera jump.
        base = self.data.body("pelvis_link")
        hand = self.data.site("left_tcp").xpos
        heading = base.xmat[[0, 3]]
        if self.last_ms is None or sim_ms < self.last_ms:
            self.start = base.xpos[:2].copy()
            self.xy = self.start.copy()
            self.heading = heading
            self.tcp = hand.copy()
        else:
            dt = sim_ms - self.last_ms
            self.xy += (base.xpos[:2] - self.xy) * (1 - np.exp(-dt / 130))
            self.heading += (heading - self.heading) * (1 - np.exp(-dt / 190))
            self.tcp += (hand - self.tcp) * (1 - np.exp(-dt / 35))
        self.last_ms = sim_ms

    @staticmethod
    def _room_distance(xy, azimuth, elevation, distance):
        # Shorten the camera boom near kitchen walls and compensate with the lens.
        a = np.radians(azimuth)
        direction = -np.array([np.cos(a), np.sin(a)]) * np.cos(np.radians(elevation))
        limits = ((3.54, 3.39) - np.sign(direction) * xy) / np.maximum(abs(direction), 1e-8)
        return np.clip(limits.min(), 0.74, distance)

    def _view(self, view):
        yaw = np.degrees(np.arctan2(self.heading[1], self.heading[0]))
        if view == "front":
            # MuJoCo azimuth points from the eye to the subject. Look back
            # from the forward-left diagonal to keep the working arm in view.
            azimuth = yaw - 125
            xy = self.xy + 0.12 * self.heading
            elevation = -21
            distance = self._room_distance(xy, azimuth, elevation, 2.48)
            fovy = 2 * np.degrees(np.arctan(1.10 / distance))
            return (*xy, 0.93), azimuth, elevation, distance, fovy
        if view == "hand":
            # Orbit towards the fingertips only after clearing the table edge.
            t = np.clip((self.tcp[2] - 0.775) / 0.245, 0, 1)
            t = t * t * (3 - 2 * t)
            return self.tcp - (0, 0, 0.025), yaw - 55 - 70 * t, -16 - 15 * t, 0.51, 48
        if view == "wide":
            if self.kitchen:
                return (-0.55, -0.68, 0.62), 54, -35, 4.0, 56
            return (0.2, -0.5, 0.64), 143, -38, 3, 46
        if view != "follow":
            raise ValueError(f"unknown spectator camera: {view}")

        # Open with the room in view, then follow the robot's left side.
        wide = np.clip(1 - np.linalg.norm(self.xy - self.start) / 2.7, 0, 1) if self.kitchen else 0
        wide = wide * wide * (3 - 2 * wide)
        xy = self.xy + (0.24 + 1.43 * wide) * self.heading
        azimuth = yaw - 69 - 26 * wide
        elevation = -26 - 2 * wide
        distance = 2.52 + 1.3 * wide
        if self.kitchen:
            distance = self._room_distance(xy, azimuth, elevation, distance)
        fovy = 2 * np.degrees(np.arctan((1.14 + 0.47 * wide) / distance))
        return (*xy, 0.93), azimuth, elevation, distance, fovy

    def frame(self, qpos, sim_ms: int, view: str) -> bytes:
        self.data.qpos[:] = qpos
        self.data.time = sim_ms / 1000
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        mj.mj_camlight(self.model, self.data)
        self._track(sim_ms)
        center, azimuth, elevation, distance, fovy = self._view(view)
        cam = self.camera
        cam.lookat[:] = center
        cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
        self.model.vis.global_.fovy = fovy
        self.renderer.update_scene(self.data, camera=cam, scene_option=self.options)
        buf = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(buf, "JPEG", quality=84)
        return buf.getvalue()

    def close(self):
        self.renderer.close()
