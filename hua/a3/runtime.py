"""Run a fresh A3 simulation with a provider or the offline exercise."""

import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ..astra import Codex
from ..replay import digest
from . import kitchen_eval
from .body import open_body
from .demo import TASK as DEMO_TASK
from .demo import A3Demo
from .geometry import SEED
from .recording import Recording, save
from .transfer import KitchenTransfer


def _digests(folder):
    with np.load(folder / "physics.npz", allow_pickle=False) as z:
        return {k: digest(z[k].tobytes()) for k in sorted(z.files)}


def demo(output, *, viewer=None, motion="baseline", scene="kitchen", backend="sonic"):
    return simulate(
        A3Demo(),
        output,
        task=DEMO_TASK,
        scene=scene,
        viewer=viewer,
        motion=motion,
        limit=len(A3Demo.steps),
        backend=backend,
    )


def simulate(
    provider,
    output,
    *,
    task=None,
    limit=40,
    seed=None,
    scene="kitchen",
    motion="baseline",
    backend="sonic",
    viewer=None,
):
    if scene != "kitchen" or (seed is not None and (type(seed) is not int or seed != SEED)):
        raise ValueError(f"HUA-5P supports the A3 kitchen (seed {SEED})")
    task = kitchen_eval.TASK if task is None else task
    if not isinstance(task, str) or not task.strip() or type(limit) is not int or limit < 1:
        raise ValueError("expected an instruction and a positive decision budget")
    output = Path(output)
    exercise = isinstance(provider, A3Demo)
    transfer = isinstance(provider, KitchenTransfer)
    if transfer and (task != kitchen_eval.TASK or motion != "natural"):
        raise ValueError("KitchenTransfer requires the default task and natural motion")
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "controller": backend,
        "motion": motion,
        "provider": type(provider).__name__,
        "task": task,
        "limit": limit,
        "python": platform.python_version(),
        "versions": {k: version(k) for k in ("numpy", "mujoco", "scipy")},
    }
    if isinstance(getattr(provider, "model", None), str):
        metadata["decision_model"] = provider.model
    if isinstance(provider, Codex):
        metadata.update(reasoning_effort=provider.effort, fast=provider.fast)
    if backend == "sonic":
        metadata["versions"]["onnxruntime"] = version("onnxruntime")
    with open_body(viewer, output, metadata=metadata) as body:
        sim = body.sim
        if viewer:
            viewer.start(
                body.model,
                body.initial_qpos,
                scene=scene,
                task=task,
                limit=limit,
                recorded=exercise,
            )
        recorder = Recording(output, provider, sim, task, limit, system=body.decisions.system)
        outcome = "interrupted"
        try:
            body.warmup()
            for i in range(limit):
                request = body.request(task, limit - i)
                result, error = body.apply(recorder.respond(request), i + 1)
                if body.grip_at_ms is not None:
                    recorder.turn["grip_at_ms"] = body.grip_at_ms
                recorder.receipt(result, error)
                if result in ("finish", "abort"):
                    if result == "finish":
                        sim.hold(kitchen_eval.WINDOW // 20)
                    outcome = result
                    break
            else:
                outcome = "request_limit"
        finally:
            if viewer and outcome != "interrupted":
                viewer.verifying()
            (output / "outcome.txt").write_text(outcome, encoding="utf-8")
            turns = recorder.trace["turns"]
            summary = {
                "controller": backend,
                "motion": motion,
                "robot": "a3",
                "outcome": outcome,
                "requests": len(turns),
                "model_calls": 0 if exercise or transfer else len(turns),
                "rejected": sum(t["result"] == "rejected" for t in turns),
                "provider_seconds": sum(t.get("wait_s", 0) for t in turns),
                "simulation_seconds": sim.ms / 1000,
            }
            save(output / "summary.json", summary)
    report = kitchen_eval.audit(output, outcome)
    if task == kitchen_eval.TASK:
        summary.update(
            placement_complete=report["placement_complete"],
            strict=report["passed"],
            checks_passed=sum(report["checks"].values()),
        )
    if exercise:
        summary["exercise_passed"] = report["exercise_passed"]
    save(output / "summary.json", {**summary, "physics_sha256": _digests(output)})
    return summary


def verify_episode(folder):
    import json

    from .verify import verify_five_point

    folder = Path(folder)
    scene = json.loads((folder / "scene.json").read_bytes())
    outcome = (folder / "outcome.txt").read_text().strip()
    if outcome == "interrupted":
        raise ValueError("interrupted episode cannot be verified as complete")
    return verify_five_point(folder, scene, outcome)
