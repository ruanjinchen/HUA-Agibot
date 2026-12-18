"""Drive the existing native dialogue bodies on the rendering thread, one input at a time."""

import json
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..action import canonical
from ..replay import digest
from .body import open_body
from .kitchen_eval import WINDOW
from .live import _display_action
from .recording import Recording, save
from .rgb import png
from .skydive_commands import build_action
from .skydive_telemetry import feedback, public_observation, readings

# Native requests carry an integer decision budget. No provider, billing or background turns.
LIMIT = 1_000_000


def _metadata(folder, c):
    path = folder / "scene.json"
    here = Path(__file__).resolve().parent
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=here, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    sources = {
        str(p.relative_to(here.parent)): digest(p.read_bytes())
        for root in (here.parent, here, here / "sonic")
        for p in sorted(root.glob("*.py"))
    }
    sources["a3/skydive.html"] = digest(c.page)
    save(
        path,
        dict(
            json.loads(path.read_bytes()),
            provider="SkydiveConsole",
            controller=c.args.controller,
            task=c.args.task,
            session=c.data["session"],
            operator=c.args.operator,
            limit=LIMIT,
            git=revision,
            sources=sources,
            platform=platform.platform(),
            python=platform.python_version(),
            versions={k: version(k) for k in ("numpy", "mujoco", "onnxruntime", "scipy")},
            viewer_speed=c.args.viewer_speed,
            sequences=not c.args.no_sequences,
            spectator="front" if c.stage else None,
        ),
    )


class World:
    def __init__(self, console, folder):
        self.c = console
        self.folder = folder
        self.controller = console.args.controller
        self.task = console.args.task
        self.standing_z = self.started = self.first_submit = None
        self.outcome = "interrupted"
        self.segments = 0

    def tick(self, ms, qpos):
        # Rendering a camera snapshot never steps the plant or changes decision history.
        if self.started is None:
            return
        c = self.c
        elapsed = (ms - self.start_ms) / (1000 * c.args.viewer_speed)
        delay = self.started + elapsed - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        with c.cv:
            c.data["ms"] = ms
            c.cancelled()
        if c.stage:
            c.stage.submit(ms, qpos)
        if time.monotonic() >= self.next_frame:
            source = self.body
            data = source.sim.data
            images, _ = source.cameras.frames(data, (np.zeros(3), np.eye(3)))
            c.publish(ms, tuple(png(im) for im in images))
            self.next_frame = time.monotonic() + 0.10

    def observe(self, *, publish=True):
        self.request = self.body.request(self.task, LIMIT - len(self.turns), None)
        obs = public_observation(json.loads(self.request.payload)["observation"], self.controller)
        if self.standing_z is None:
            self.standing_z = obs["reference"]["pelvis"][2]
        self.obs = obs
        self.readings = readings(obs, self.body.sim, self.standing_z)
        if publish:
            self.c.publish(
                len(self.body.sim.torques),
                self.request.rgb,
                observation=obs,
                state_version=obs["state_version"],
                readings=self.readings,
                capabilities=self.c.limits(self.standing_z),
            )

    def respond(self, request):
        # Recording stores the same public request and actual operator packet as the native gate.
        return self.packet

    def submit(self, action, row, cmd):
        sim, c = self.body.sim, self.c
        packet = {
            "action": action,
            "evidence": f"{c.args.operator} {row['source']} input {row['id']}, step {row['step']}",
            "progress": cmd.text[:512],
        }
        self.packet = canonical(packet)
        raw = self.recorder.respond(self.request)
        if self.first_submit is None:
            self.first_submit = time.monotonic()
        self.start_ms = len(sim.torques)
        self.started = time.monotonic()
        self.next_frame = self.started + 0.12
        result, error = self.body.apply(raw, len(self.turns))
        self.started = None
        turn = self.recorder.turn
        if getattr(self.body, "grip_at_ms", None) is not None:
            turn["grip_at_ms"] = self.body.grip_at_ms
        self.recorder.receipt(result, error)
        if result in ("finish", "abort"):
            # Freeze the visible decision frame. The evaluator's hold is private.
            if result == "finish":
                sim.hold(WINDOW // 20)
            self.outcome = result
            return "FINISHED", "Completion declared" if result == "finish" else "Aborted", {}
        if result == "rejected":
            self.observe(publish=False)
            return "REJECTED", error, {}
        before = self.readings
        self.observe()
        count, reason, values = feedback(cmd, action, before, self.readings, self.obs)
        self.segments += count
        c.event(
            "executed",
            id=row["id"],
            step=row["step"],
            segments=count,
            feedback=self.obs.get("previous"),
            readings=self.readings,
        )
        if reason:
            return "PARTIAL", reason, values
        return "READY", "Executed", values

    def execute(self, row, commands):
        c = self.c
        for step, cmd in enumerate(commands, 1):
            with c.cv:
                if c.cancelled():
                    c.receipt(row, "PAUSED", f"{c.stop} · cancelled before {step}/{len(commands)}")
                    return
                row.update(step=step, delta="", error="")
                c.data.update(active=cmd.text, action=None, detail=f"Step {step}/{len(commands)}")
            start = time.monotonic()
            try:
                action = build_action(
                    cmd,
                    self.obs,
                    self.controller,
                    standing_z=self.standing_z,
                    squat_m=self.readings["target_squat_cm"] / 100,
                )
            except ValueError as exc:
                status, detail, values = "REJECTED", str(exc), {}
            else:
                with c.cv:
                    if c.cancelled():
                        c.receipt(
                            row, "PAUSED", f"{c.stop} · cancelled before {step}/{len(commands)}"
                        )
                        return
                    c.data.update(action=_display_action(action))
                    c.event("submit", id=row["id"], step=step, command=cmd.text, action=action)
                status, detail, values = self.submit(action, row, cmd)
            with c.cv:
                if len(commands) > 1:
                    detail = f"{step}/{len(commands)} · {detail}"
                if status == "READY" and step < len(commands):
                    if not c.continue_sequence():
                        detail += " · tail cancelled"
                    else:
                        status = "EXECUTING"
                c.receipt(row, status, detail, elapsed_s=time.monotonic() - start, **values)
            if status != "EXECUTING":
                return

    def drive(self, body):
        self.body = body
        c = self.c
        body.warmup()
        self.turns = []
        self.observe()
        # Stream previews through tick only. Never call spectator request/reply hooks.
        clock = SimpleNamespace(viewer=None, torques=body.sim.torques)
        self.recorder = Recording(
            self.folder, self, clock, self.task, LIMIT, system=self.request.system
        )
        self.turns = self.recorder.trace["turns"]
        save(self.recorder.root / "trace.json", self.recorder.trace)
        self.ready = time.monotonic()
        with c.cv:
            c.data.update(status="READY", detail="Waiting for input")
            c.event("ready", readings=self.readings)
            if c.stage:
                sim = body.sim
                data = sim.data
                c.stage.start_world(body.model, len(sim.torques), data.qpos)
        try:
            while self.outcome == "interrupted":
                with c.cv:
                    c.cv.wait_for(lambda: c.pending or c.closing)
                    if c.closing and not c.pending:
                        break
                    item = c.pending
                    c.pending = None
                try:
                    self.execute(*item)
                except Exception:
                    c.receipt(item[0], "ERROR", "Simulation stopped. Reset or end.")
                    raise
        finally:
            with c.cv:
                c.event(
                    "close",
                    outcome=self.outcome,
                    reason=c.closing,
                    physical_ms=len(body.sim.torques),
                )
                c.log = None
            media = []
            for frame in self.request.rgb:
                key = digest(frame)
                (self.recorder.root / "media" / (key + ".png")).write_bytes(frame)
                media.append(key)
            save(
                self.recorder.root / "last.json",
                {"observation": self.obs, "readings": self.readings, "rgb_sha256": media},
            )
            save(
                self.folder / "summary.json",
                {
                    "outcome": self.outcome,
                    "operator": c.args.operator,
                    "inputs": len(c.seen),
                    "submits": len(self.turns),
                    "segments": self.segments,
                    "model_calls": 0,
                    "skydive_client_calls": None,
                    "physics_ms": len(body.sim.torques),
                    "first_submit_s": self.first_submit - self.ready if self.first_submit else None,
                    "wall_s": time.monotonic() - self.ready,
                },
            )


def run_world(c, folder):
    world = World(c, folder)
    with (folder / "events.jsonl").open("w", encoding="utf-8") as log:
        try:
            with open_body(world, folder) as body:
                _metadata(folder, c)
                with c.cv:
                    c.log = log
                world.drive(body)
        finally:
            with c.cv:
                c.log = None
            (folder / "outcome.txt").write_text(world.outcome, encoding="utf-8")
