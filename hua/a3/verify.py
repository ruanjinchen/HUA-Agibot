"""Check the public decision stream against the saved 50 Hz reference and 1 kHz physics."""

import json
import re

import numpy as np

from ..action import canonical
from ..replay import digest
from . import gripper, kitchen_eval
from .assets import CHECKPOINT, FILES
from .demo import TASK as DEMO_TASK
from .demo import A3Demo
from .five_point import Frame, packet
from .geometry import SEED
from .profile import SYSTEMS
from .protocol import Decisions
from .runtime import _digests
from .transfer import KitchenTransfer


def _check(condition, message):
    if not condition:
        raise ValueError(f"HUA-5P verification failed: {message}")


def _check_media(public, keys):
    _check(len(keys) == 3, "expected three images")
    for key in keys:
        _check(re.fullmatch("[0-9a-f]{64}", key), "invalid image name")
        _check(
            digest((public / "media" / (key + ".png")).read_bytes()) == key, "RGB digest mismatch"
        )


def _verify_turns(public, log, recorded, nominal, outcome, system):
    turns = log["turns"]
    budget = log["limit"]
    _check(bool(turns) and len(turns) <= budget, "empty or over budget")
    decisions = Decisions(system=system)
    ref = nominal[0]
    grip = 0
    at = kitchen_eval.WARMUP
    last_rejection = None
    terminal = None
    for i, row in enumerate(turns):
        _check(terminal is None and row["at_ms"] == at, "unexpected round or start time")
        keys = row["rgb_sha256"]
        _check_media(public, keys)
        obs = row["input"]["observation"]
        _check(
            obs["state_version"] == decisions.version and obs["grip"] == grip,
            "observation version or grip",
        )
        _check(obs["reference"] == packet(Frame.at(ref).local(ref)), "reference pose")
        if last_rejection is not None:
            _check(last_rejection == (obs, keys), "observation changed after rejection")
        images = (
            tuple((public / "media" / (key + ".png")).read_bytes() for key in keys)
            if isinstance(recorded, KitchenTransfer)
            else ()
        )
        req = decisions.request(log["task"], budget - i, obs, images)
        _check(canonical({**row["input"], "task": log["task"]}) == req.payload, "history or budget")
        reply = row["reply"]
        for name, text in (("prompt", req.prompt), ("reply", reply)):
            raw = (public / f"{i + 1:03}" / (name + ".txt")).read_bytes()
            _check(
                raw == text.encode() and digest(raw) == row[name + "_sha256"],
                f"round {i + 1} {name}",
            )
        if recorded:
            _check(reply == recorded.respond(req), "changed offline decision")
        result, error, path = decisions.submit(reply, ref)
        _check((row["result"], row["error"]) == (result, error), "receipt")
        last_rejection = (obs, keys) if result == "rejected" else None
        gripped = None
        if path is not None:
            count = len(path.poses) - 1
            _check(
                np.array_equal(nominal[at // 20 : at // 20 + count], path.poses[:-1]), "trajectory"
            )
            end = at + 20 * (count + path.settle)
            if path.grip != grip:
                gripped = end
                end += 32 * 20
            ref = path.poses[-1]
            grip = path.grip
            _check(np.all(nominal[at // 20 + count : end // 20] == ref), "settling reference")
            at = end
        elif result in ("abort", "finish"):
            terminal = result
        _check(row["end_ms"] == at and row.get("grip_at_ms") == gripped, "execution time")
    if terminal is None:
        _check(len(turns) == budget, "premature stop")
    _check((terminal or "request_limit") == outcome, "outcome")
    if isinstance(recorded, KitchenTransfer) and terminal == "finish":
        _check(len(turns) == recorded.budget, "incomplete transfer")
    if isinstance(recorded, A3Demo):
        _check(len(recorded.steps) == len(turns), "truncated demonstration")
    return at + (kitchen_eval.WINDOW if terminal == "finish" else 0)


def verify_five_point(folder, scene, outcome):
    public = folder / "public"
    log = json.loads((public / "trace.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    _check(scene["robot"] == summary["robot"] == "a3", "robot")
    backend = scene["controller"]
    _check(backend == summary["controller"] and backend in ("sonic", "walk-ik"), "controller")
    if backend == "sonic":
        _check(scene["checkpoint"] == CHECKPOINT and scene["sonic_files"] == FILES, "checkpoint")
    else:
        _check("checkpoint" not in scene and "sonic_files" not in scene, "unexpected checkpoint")
    _check(
        scene["scene"] == "kitchen" and scene["seed"] == SEED,
        "checkpoint or scene",
    )
    _check(
        log["body"] == "a3" and all(log[k] == scene[k] for k in ("limit", "task")), "configuration"
    )
    revision = scene.get("prompt_version", 1)
    _check((revision in (5, 6, 7, 8, 9)) == (backend == "walk-ik"), "controller prompt")
    _check(type(revision) is int and revision in SYSTEMS, "prompt version")
    expected_pad = gripper.FIRM if revision in (7, 8, 9) else gripper.STANDARD
    _check(scene.get("pad_model", gripper.STANDARD) == expected_pad, "pad model")
    expected_motion = "natural" if revision in (3, 4, 6, 8) else "baseline"
    if revision in (9, 10):
        expected_motion = "humanlike"
    _check(
        scene.get("motion", "baseline") == summary.get("motion", "baseline") == expected_motion,
        "motion",
    )
    system = SYSTEMS[revision]
    _check((public / "system.txt").read_text() == system, "system prompt")
    _check(_digests(folder) == summary["physics_sha256"], "physical streams")
    recorded = None
    if scene["provider"] == A3Demo.__name__:
        recorded = A3Demo()
        _check(
            log["task"] == DEMO_TASK and log["limit"] == len(recorded.steps), "demo task or budget"
        )
    if scene["provider"] == KitchenTransfer.__name__:
        _check(log["task"] == kitchen_eval.TASK and revision in (4, 6, 8), "transfer configuration")
        recorded = KitchenTransfer()
    _check(summary["model_calls"] == (0 if recorded else len(log["turns"])), "model calls")
    with np.load(folder / "physics.npz", allow_pickle=False) as data:
        nominal = data["nominal"]
        steps = _verify_turns(public, log, recorded, nominal, outcome, system)
        _check(steps == len(nominal) * 20 == len(data["ctrl"]), "physics duration")
    _check(
        summary["requests"] == len(log["turns"])
        and summary["rejected"] == sum(t["result"] == "rejected" for t in log["turns"])
        and summary["outcome"] == outcome
        and summary["simulation_seconds"] == steps / 1000,
        "summary",
    )
    report = kitchen_eval.audit(folder, outcome, compare=True)
    if isinstance(recorded, A3Demo):
        _check(report["exercise_passed"] == summary["exercise_passed"], "exercise result")
    if log["task"] == kitchen_eval.TASK:
        _check(
            summary["placement_complete"] == report["placement_complete"]
            and summary["strict"] == report["passed"]
            and summary["checks_passed"] == sum(report["checks"].values()),
            "placement result",
        )
    return report
