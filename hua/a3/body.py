"""One A3 policy and camera set per simulated world."""

from contextlib import contextmanager

from .assets import CHECKPOINT, FILES
from .geometry import SEED
from .kitchen_eval import WARMUP
from .model import kitchen
from .profile import PROMPT_VERSION
from .protocol import Decisions
from .recording import save
from .rgb import Cameras, png
from .sonic.controller import SonicPlant


class A3Body:
    def __init__(self, robot, cameras):
        self.sim = robot
        self.model = robot.plant.model
        self.initial_qpos = robot.states[0]
        self.cameras = cameras
        self.decisions = Decisions()
        self.observation = None
        self.pending = False
        self.grip_at_ms = None

    def warmup(self):
        if self.sim.ms:
            raise RuntimeError("already warmed up")
        self.sim.hold(WARMUP // 20, trim=False)

    def request(self, task, remaining, dialogue=None):
        if not self.sim.ms:
            raise RuntimeError("warm up before observing")
        if self.observation is None:
            self.observation, photos = self.sim.observe(self.cameras, self.decisions.version)
            self.images = tuple(png(im) for im in photos)
        self.pending = True
        return self.decisions.request(task, remaining, self.observation, self.images, dialogue)

    def apply(self, raw, number, *, on_progress=None, shift_xy=None):
        if not self.pending:
            raise RuntimeError("no pending decision")
        self.pending = False
        reference = self.sim.ref
        if shift_xy is not None:
            # Only translate the desired trajectory. The simulated state is untouched.
            from .five_point import Frame

            reference = reference.copy()
            reference[:, :3] += Frame.at(reference).yaw.apply([*shift_xy, 0.0])
        result, error, path = self.decisions.submit(raw, reference)
        self.grip_at_ms = None
        if path is not None:
            if shift_xy is not None:
                self.sim.ref = reference
                self.sim.prev = reference.copy()
            self.grip_at_ms = self.sim.execute(path, on_progress=on_progress)
            self.observation = None
        return result, error

    def save(self, folder):
        self.sim.save(folder)


@contextmanager
def open_body(viewer, folder, *, metadata=None):
    model = kitchen()
    sim = SonicPlant(model, viewer)
    with Cameras(model) as cameras:
        save(
            folder / "scene.json",
            {
                **(metadata or {}),
                "robot": "a3",
                "prompt_version": PROMPT_VERSION,
                "controller": "sonic",
                "checkpoint": CHECKPOINT,
                "sonic_files": FILES,
                "scene": "kitchen",
                "seed": SEED,
            },
        )
        body = A3Body(sim, cameras)
        try:
            yield body
        finally:
            body.save(folder)
