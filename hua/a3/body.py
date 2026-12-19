"""One A3 policy and camera set per simulated world."""

from contextlib import contextmanager

from . import gripper
from .assets import CHECKPOINT, FILES
from .geometry import SEED
from .kitchen_eval import WARMUP
from .model import kitchen
from .profile import SYSTEMS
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
        self.decisions = Decisions(system=SYSTEMS[robot.prompt_version])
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

    def apply(self, raw, number, *, on_progress=None, shift_xy=None, walk_limit=None):
        if not self.pending:
            raise RuntimeError("no pending decision")
        self.pending = False
        reference = self.sim.ref
        if shift_xy is not None:
            # Only translate the desired trajectory. The simulated state is untouched.
            from .five_point import Frame

            reference = reference.copy()
            reference[:, :3] += Frame.at(reference).yaw.apply([*shift_xy, 0.0])
        if self.sim.natural:
            self.decisions.planner.original = self.sim.ref if shift_xy is not None else None
            self.decisions.planner.lead = self.sim.join[1] if self.sim.join else None
        result, error, path = self.decisions.submit(raw, reference, walk_limit=walk_limit)
        self.grip_at_ms = None
        if path is not None:
            if shift_xy is not None and not self.sim.natural:
                self.sim.ref = reference
                self.sim.prev = reference.copy()
            self.grip_at_ms = self.sim.execute(path, on_progress=on_progress)
            self.observation = None
        return result, error

    def save(self, folder):
        self.sim.save(folder)


@contextmanager
def open_body(viewer, folder, *, metadata=None):
    motion = (metadata or {}).get("motion", getattr(viewer, "motion", "baseline"))
    backend = (metadata or {}).get("controller", getattr(viewer, "backend", "sonic"))
    if motion not in ("baseline", "natural", "humanlike"):
        raise ValueError(f"Unknown A3 motion {motion}")
    modes = {"natural": motion == "natural", "humanlike": motion == "humanlike"}
    pad_model = gripper.FIRM if backend == "walk-ik" else gripper.STANDARD
    model = kitchen(pad_model=pad_model)
    if backend == "walk-ik":
        from .walk_ik import WalkIK

        sim = WalkIK(model, viewer, **modes)
    elif backend == "sonic":
        sim = SonicPlant(model, viewer, **modes)
    else:
        raise ValueError(f"Unknown A3 backend {backend}")
    with Cameras(model, detailed_side=backend == "walk-ik") as cameras:
        save(
            folder / "scene.json",
            {
                **(metadata or {}),
                "robot": "a3",
                "motion": motion,
                "prompt_version": sim.prompt_version,
                "controller": backend,
                "pad_model": pad_model,
                **({"checkpoint": CHECKPOINT, "sonic_files": FILES} if backend == "sonic" else {}),
                "scene": "kitchen",
                "seed": SEED,
            },
        )
        body = A3Body(sim, cameras)
        try:
            yield body
        finally:
            body.save(folder)
