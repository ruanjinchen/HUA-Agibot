"""Overlap one future walking decision with the current MuJoCo movement."""

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

from ..action import _unique, canonical
from . import continuous
from .protocol import FivePointRequest

GUIDE = """
You are observing AgiBot A3 about 20% through a walking segment. The remainder is
already committed. Images and measured poses are current, but the reference frame
and all camera calibrations are expressed relative to the PLANNED LANDING. The
planned landing is at (0,0), facing +X. Do not repeat the remaining distance.
Plan only the NEXT unobstructed translation from that landing in metres (+X forward,
+Y left). Return dx, dy with total length 0.1 to 2.5 metres and concise evidence
and progress. Use dx=dy=0 to request a stationary observation when close to the goal,
uncertain, nearing an obstacle, or needing a turn, grasp, or completion check.
Never infer success before arrival. Use the user's language for evidence and progress.
"""


class RouteRequest(FivePointRequest):
    @property
    def response_schema(self):
        fields = {
            "dx": {"type": "number"},
            "dy": {"type": "number"},
            "evidence": {"type": "string"},
            "progress": {"type": "string"},
        }
        return {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }


def decode(raw):
    try:
        if len(raw) > 16384:
            return None
        value = json.loads(raw, object_pairs_hook=_unique)
        if not isinstance(value, dict) or set(value) != {"dx", "dy", "evidence", "progress"}:
            return None
        if any(
            not isinstance(value[k], str) or len(value[k]) > 2048 for k in ("progress", "evidence")
        ):
            return None
        delta = [value["dx"], value["dy"]]
        if not all(type(x) in (int, float) and abs(x) <= 2.5 for x in delta):
            return None
        if math.hypot(*delta) != 0 and not 0.1 <= math.hypot(*delta) <= 2.5:
            return None
        return value
    except (ValueError, RecursionError, OverflowError):
        return None


def compensate(obs, delta):
    """Rebase walking XY on the measured pelvis, keeping the planned world target."""
    x, y, _, roll, pitch, yaw = obs["measured"]["pelvis"]
    miss = math.hypot(x, y)
    if not all(math.isfinite(v) for v in (miss, roll, pitch, yaw, *delta)):
        return None, "invalid landing measurement"
    if abs(yaw) > 6 or max(abs(roll), abs(pitch)) > 10:
        return None, "landing orientation off target"
    if miss > 0.55:
        return None, "landing error exceeds 55 cm"
    # Both vectors use the same planned heading. A second yaw transform here
    # would rotate the correction twice. Leave small noise to stride feedback.
    if miss <= 0.04:
        return (None, delta), None
    dx, dy = delta[0] - x, delta[1] - y
    length = math.hypot(dx, dy)
    if length < 0.10 or dx * delta[0] + dy * delta[1] < 0.8 * length * math.hypot(*delta):
        return None, "correction requires a new view"
    scale = min(1.0, 2.4999 / length)
    return ([x, y], [dx * scale, dy * scale]), None


def _infer(provider, req):
    start = time.monotonic()
    try:
        raw = provider.respond(req)
        if not isinstance(raw, str):
            raise TypeError
        raw.encode()
        return raw, None, time.monotonic() - start
    except Exception as exc:
        return "", type(exc).__name__, time.monotonic() - start


def execute(viewer, body, provider, revision, request, raw, folder, turns, save):
    """Only the simulation thread captures pictures, validates actions and moves."""
    from .rgb import png

    row = turns[-1]
    task = viewer.task
    dialogue = json.loads(request.payload).get("dialogue")
    pending = None
    limit = viewer.rtc_distance

    def cancel_join():
        # A changed goal or failed landing check can invalidate a prepared seam.
        if body.sim.join is not None:
            body.sim.stop_join()
            body.observation = None
            turns[-2]["joined"] = False
            row["end_ms"] = body.sim.ms

    def allowed():
        return (
            viewer.revision == revision
            and viewer.round < viewer.limit
            and not viewer.single
            and not viewer.paused
            and time.monotonic() - viewer.last_seen <= 15
        )

    def prefetch(landing, tick, total):
        nonlocal pending
        with viewer.cv:
            if not allowed():
                return
        if not continuous.can_continue(raw, json.loads(request.payload)["observation"]):
            return
        obs, images = body.sim.observe(body.cameras, body.decisions.version, reference=landing)
        rgb = tuple(png(image) for image in images)
        with viewer.cv:
            if not allowed():
                return
            req = body.decisions.request(task, viewer.limit - viewer.round, obs, rgb, dialogue)
            req = RouteRequest(GUIDE.replace("0.1 to 2.5", f"0.1 to {limit:g}"), req.payload, rgb)
            viewer.round += 1
            viewer.rgb = rgb
            viewer.phase = "planning"
            viewer.wait_start = time.monotonic()
            number = viewer.round
        path = folder / f"{number:03d}"
        path.mkdir()
        (path / "prompt.txt").write_text(req.prompt, encoding="utf-8")
        (path / "input.json").write_text(req.payload, encoding="utf-8")
        for i, image in enumerate(rgb):
            (path / f"{i}.png").write_bytes(image)
        info = {
            "request": number,
            "revision": revision,
            "task": task,
            "at_ms": body.sim.ms,
            "result": "interrupted",
            "rtc": True,
            "trigger_tick": tick,
            "walk_ticks": total,
        }
        turns.append(info)
        save(folder / "trace.json", {"turns": turns})
        pending = (pool.submit(_infer, provider, req), info, path)

        def ready():
            with viewer.cv:
                if (
                    viewer.revision != revision
                    or viewer.single
                    or viewer.paused
                    or time.monotonic() - viewer.last_seen > 15
                    or not pending[0].done()
                ):
                    return None
            reply, error, _ = pending[0].result()
            plan = None if error else decode(reply)
            if plan:
                return continuous.bounded_delta([plan["dx"], plan["dy"]], limit)

        return ready

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hua-route") as pool:
        shift = None
        while True:
            result, error = body.apply(
                raw,
                row["request"],
                on_progress=prefetch,
                shift_xy=shift,
                walk_limit=None if row.get("rtc") else limit,
            )
            if result == "accepted" and limit < 2.5:
                row["executed_action"] = body.decisions.history[-1]["action"]
            if body.sim.natural:
                if result != "accepted":
                    cancel_join()
                row["joined"] = body.sim.join is not None
            row.update(result=result, error=error, end_ms=body.sim.ms)
            if pending is None:
                viewer.complete(revision, result, error)
                return
            future, next_row, path = pending
            pending = None
            with viewer.cv:
                viewer.history.append(
                    {
                        "round": row["request"],
                        "ms": body.sim.ms,
                        "type": "five_point",
                        "result": result,
                        "error": error,
                    }
                )
                viewer.phase = "waiting"
            row = next_row
            row["landing_ms"] = body.sim.ms
            wait = time.monotonic()
            reply, exception, seconds = future.result()
            row.update(wait_s=seconds, blocked_s=time.monotonic() - wait, end_ms=body.sim.ms)
            if exception:
                row["exception"] = exception
            else:
                (path / "reply.txt").write_text(reply, encoding="utf-8")
            with viewer.cv:
                viewer.wait_start = None
                viewer.wait_s = seconds
                viewer.decision = {"action": {"type": "plan"}}
                if (
                    viewer.revision != revision
                    or viewer.single
                    or time.monotonic() - viewer.last_seen > 15
                ):
                    cancel_join()
                    row["result"] = "superseded"
                    viewer.complete(revision, "superseded")
                    return
            if exception:
                row["result"] = "provider_error"
                viewer.complete(revision, "provider_error")
                return
            proposal = decode(reply)
            request = body.request(task, viewer.limit - viewer.round, dialogue)
            actual = json.loads(request.payload)["observation"]
            reason = None
            if proposal is None:
                reason = "invalid walking plan"
            elif proposal["dx"] == proposal["dy"] == 0:
                reason = "stationary observation requested"
            else:
                delta = continuous.bounded_delta([proposal["dx"], proposal["dy"]], limit)
                row.update(planned_xy=delta, landing_pose=actual["measured"]["pelvis"])
                adjustment, reason = compensate(actual, delta)
            if reason:
                cancel_join()
                row.update(result="discarded", error=reason)
                viewer.complete(revision, "discarded", reason)
                return
            shift, corrected = adjustment
            row.update(reference_shift_xy=shift, corrected_xy=corrected)
            packet = json.loads(continuous.segment(actual, corrected))
            packet.update(evidence=proposal["evidence"], progress=proposal["progress"])
            raw = canonical(packet)
            row.update(action=packet["action"], start_ms=body.sim.ms)
            with viewer.cv:
                viewer.cv.wait_for(lambda: not viewer.paused)
                if (
                    viewer.revision != revision
                    or viewer.single
                    or time.monotonic() - viewer.last_seen > 15
                ):
                    cancel_join()
                    row["result"] = "superseded"
                    viewer.complete(revision, "superseded")
                    return
                if shift is not None:
                    packet["correction_cm"] = round(100 * math.hypot(*shift), 1)
                viewer.decision = packet
                viewer.deadline = None
                viewer.phase = "acting"
