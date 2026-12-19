"""An operator can replace a goal, never an action, in a live AgiBot A3 world."""

import json
import sys
import time
from pathlib import Path

from ..chat import ProviderError
from . import continuous, rtc
from .live import LiveViewer, _display_action


def _save(file, data):
    temp = file.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
    )
    temp.replace(file)


class ChatViewer(LiveViewer):
    """One simulation thread. HTTP clients only change intent under the viewer lock."""

    chat_enabled = True

    def __init__(self, args):
        super().__init__(args)
        self.last_seen = time.monotonic()
        self.revision = self.episode = 0
        self.messages = []
        self.pending = self.active = self.boundary = None
        self.phase = "resetting"
        self.provider = ""
        self.continuous = getattr(args, "continuous", False)
        self.motion = getattr(args, "motion", "baseline")
        self.backend = getattr(args, "backend", "sonic")
        self.rtc_distance = getattr(args, "rtc_distance", None) or (
            1.2 if self.motion in ("natural", "humanlike") else 2.5
        )
        self.rtc = getattr(args, "rtc", False)
        self.scene, self.task, self.limit, self.recorded = "kitchen", "", 0, False

    def begin(self, body):
        with self.cv:
            self.episode += 1
            self.messages, self.history = [], []
            self.task = ""
            self.wait_s = self.ms = 0
            self.active = self.pending = self.boundary = None
            self.decision = self.rgb = self.deadline = self.wait_start = None
            self.qpos = body.initial_qpos.copy()
            self.single, self.paused, self.phase = False, True, "idle"
            self.cv.notify_all()
        # Each reset has the identical kitchen model. The viewer owns a private
        # copy, so a new set of initial positions suffices to reset its view.
        if self.episode == 1:
            self.start(
                body.model,
                body.initial_qpos,
                scene=self.scene,
                task="",
                limit=self.limit,
                recorded=self.recorded,
            )

    def state(self):
        with self.cv:
            self.last_seen = time.monotonic()
            data = super().state()
            data["rgb_round"] = self.round if self.rgb else 0
            data["chat"] = {
                "episode": self.episode,
                "revision": self.revision,
                "provider": self.provider,
                "continuous": self.continuous,
                "rtc": self.rtc,
                "motion": self.motion,
                "pending": self.pending is not None,
                "messages": [m.copy() for m in self.messages[-60:]],
            }
            return data

    def control(self, command):
        with self.cv:
            if command in ("step", "pause", "play") and (
                not self.active or self.pending or self.boundary or self.phase == "failed"
            ):
                return False
            self.last_seen = time.monotonic()
            return super().control(command)

    def post(self, command, packet):
        if not isinstance(packet, dict) or type(packet.get("revision")) is not int:
            return 400
        if command == "message":
            text, step = packet.get("text"), packet.get("step", False)
            if (
                packet.keys() - {"revision", "step", "text"}
                or type(step) is not bool
                or not isinstance(text, str)
                or not text.strip()
                or len(text) > 2000
                or "\0" in text
            ):
                return 400
            try:
                text.encode("utf-8")
            except UnicodeError:
                return 400
        elif command not in ("reset", "end") or set(packet) != {"revision"}:
            return 400

        with self.cv:
            if (
                self.closed
                or self.boundary
                or self.phase in ("finished", "error", "resetting", "closing")
                or packet["revision"] != self.revision
            ):
                return 409
            if command != "end" and self.round >= self.limit:
                return 409
            if command == "message" and self.phase == "failed":
                return 409
            self.last_seen = time.monotonic()
            self.revision += 1
            if self.pending is not None:
                self.pending[0]["status"] = "superseded" if command == "message" else "stopped"
            if self.active:
                self.active["status"] = "superseded" if command == "message" else "stopped"
            if command == "message":
                message = {"role": "user", "text": text, "status": "pending"}
                self.messages.append(message)
                self.pending = message, step
            else:
                self.pending = None
                self.boundary = command
                self.phase = "closing" if command == "end" else "resetting"
            # A paused action can reach its next boundary. Never run an old,
            # still uncommitted proposal just because a new goal was submitted.
            self.paused = self.single = False
            self.deadline = None
            self.cv.notify_all()
            return 204

    def next_goal(self):
        with self.cv:
            self.cv.wait_for(
                lambda: self.boundary or self.pending or (self.active and not self.paused)
            )
            if self.boundary:
                return None
            if self.pending:
                self.active, self.single = self.pending
                self.pending = None
                self.task = self.active["text"]
                self.active["status"] = "active"
                self.decision = None
                self.phase = "observing"
            dialogue = [
                {"task": m["text"], "status": m["status"]}
                for m in self.messages
                if m["role"] == "user" and m is not self.active
            ][-6:]
            return self.revision, self.task, dialogue

    def debit(self, revision, request):
        with self.cv:
            # A disconnected operator should not spend the rest of the cap.
            # An action in progress may finish. Resume requires a button press.
            if revision == self.revision and time.monotonic() - self.last_seen > 15:
                self.paused = True
            self.cv.wait_for(lambda: not self.paused)
            if revision != self.revision or self.round >= self.limit:
                return False
            super().request(request.rgb)
            return True

    def commit(self, revision, raw):
        """The moment after which an action is allowed to move the body."""
        with self.cv:
            super().reply(raw)
            return revision == self.revision

    def complete(self, revision, result, error=None):
        with self.cv:
            super().receipt(result, error)
            if self.boundary:
                self.phase = "closing" if self.boundary == "end" else "resetting"
            elif self.revision == revision:
                terminal = result in ("finish", "abort", "provider_error")
                if terminal or self.round == self.limit:
                    status = result if terminal else "limit"
                    self.active["status"] = status
                    if terminal:
                        text = (
                            self.decision["action"].get("reason")
                            or self.decision.get("progress")
                            or self.decision.get("evidence", "")
                        )
                        # For observation questions the answer can be in evidence,
                        # while progress just says "done". Preserve it across turns.
                        evidence = self.decision.get("evidence", "")
                        if (
                            result == "finish"
                            and not self.recorded
                            and evidence
                            and evidence != text
                        ):
                            text = f"{evidence}\n{text}"
                        self.messages.append(
                            {
                                "role": "assistant" if text else "system",
                                "text": text,
                                "status": status,
                            }
                        )
                    self.active = None
                    self.paused = True
                    self.phase = "exhausted" if self.round == self.limit else "idle"
            self.cv.notify_all()

    def fail(self):
        """A body fault requires a new world. Never apply another action here."""
        with self.cv:
            if self.pending:
                self.pending[0]["status"] = "stopped"
                self.pending = None
            if self.active:
                self.active["status"] = "failed"
                self.active = None
            self.phase, self.paused = "failed", True
            self.cv.wait_for(lambda: self.boundary is not None)


def _extend(viewer, body, revision, request, raw, moves, row):
    before = json.loads(request.payload)["observation"]
    if not continuous.can_continue(raw, before):
        return "accepted", None
    row["segments"] = []
    for delta in moves:
        with viewer.cv:
            if (
                revision != viewer.revision
                or viewer.paused
                or viewer.single
                or time.monotonic() - viewer.last_seen > 15
            ):
                row["stop_reason"] = "operator"
                break
        # Request a fresh observation for the local gate without spending a model call.
        state = body.request(viewer.task, viewer.limit - viewer.round)
        obs = json.loads(state.payload)["observation"]
        if not continuous.on_track(obs):
            row["stop_reason"] = "tracking"
            break
        proposal = continuous.segment(obs, delta)
        packet = json.loads(proposal)
        with viewer.cv:
            if revision != viewer.revision or viewer.paused or viewer.single:
                row["stop_reason"] = "operator"
                break
            viewer.decision = {**packet, "action": _display_action(packet["action"])}
        entry = {"at_ms": viewer.ms, "action": packet["action"], "measured": obs["measured"]}
        row["segments"].append(entry)
        result, error = body.apply(proposal, viewer.round)
        entry.update(end_ms=viewer.ms, result=result, error=error)
        if result != "accepted":
            return result, error
    return "accepted", None


def _decide(viewer, provider, body, folder, turns, revision, request):
    multi = viewer.continuous and not viewer.single
    if multi:
        request = continuous.walking_request(request)
    if not viewer.debit(revision, request):
        return
    number = viewer.round
    path = folder / f"{number:03d}"
    path.mkdir()
    (path / "prompt.txt").write_text(request.prompt, encoding="utf-8")
    (path / "input.json").write_text(request.payload, encoding="utf-8")
    for index, image in enumerate(request.rgb):
        (path / f"{index}.png").write_bytes(image)
    row = {
        "request": number,
        "revision": revision,
        "task": viewer.task,
        "at_ms": viewer.ms,
        "result": "interrupted",
    }
    turns.append(row)
    _save(folder / "trace.json", {"turns": turns})
    start = time.monotonic()
    try:
        try:
            raw = provider.respond(request)
            if not isinstance(raw, str):
                raise TypeError("expected a JSON string")
            encoded = raw.encode()
        except Exception as exc:  # noqa: BLE001 - Isolate third-party errors from the UI.
            if isinstance(exc, ProviderError):
                print(exc, file=sys.stderr)
            row["exception"] = type(exc).__name__
            raw = ""
        else:
            (path / "reply.txt").write_bytes(encoded)
        row["wait_s"] = time.monotonic() - start
        moves = []
        if multi:
            raw, moves = continuous.unpack(raw)
        if not viewer.commit(revision, raw):
            result, error = "superseded", None
        elif "exception" in row:
            result, error = "provider_error", None
        elif viewer.rtc and not viewer.single:
            rtc.execute(viewer, body, provider, revision, request, raw, folder, turns, _save)
            return
        else:
            result, error = body.apply(raw, number)
            if result == "accepted" and moves:
                row["primary_end_ms"] = viewer.ms
                result, error = _extend(viewer, body, revision, request, raw, moves, row)
        row.update(result=result, error=error)
        viewer.complete(revision, result, error)
    finally:
        row.setdefault("end_ms", viewer.ms)
        _save(folder / "trace.json", {"turns": turns})


def _drive(viewer, provider, body, folder, summary):
    turns = []
    public = folder / "public"
    public.mkdir()
    warm = False
    while (goal := viewer.next_goal()) is not None:
        revision, task, dialogue = goal
        if not warm:
            with viewer.cv:
                viewer.phase = "warmup"
            body.warmup()
            warm = True
        if revision != viewer.revision:
            continue
        request = body.request(task, viewer.limit - viewer.round, dialogue)
        _decide(viewer, provider, body, public, turns, revision, request)
        if viewer.phase in ("idle", "exhausted") and hasattr(body, "save"):
            body.save(folder)
        with viewer.cv:
            archive = {"episode": viewer.episode, "messages": [m.copy() for m in viewer.messages]}
        _save(folder / "messages.json", archive)
        _save(
            folder.parent / "summary.json",
            {**summary, "outcome": "running", "requests": viewer.round},
        )


def converse(viewer, provider, folder, *, limit, open_body):
    """Keep a world across instructions, and a single request cap across worlds."""
    if type(limit) is not int or limit < 1:
        raise ValueError("expected a positive request cap")
    root = Path(folder)
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    viewer.limit = limit
    viewer.recorded = getattr(type(provider), "recorded", False) is True
    label = getattr(provider, "display_name", None)
    viewer.provider = label if isinstance(label, str) else type(provider).__name__
    summary = {
        "outcome": "interrupted",
        "limit": limit,
        "provider": viewer.provider,
        "continuous": viewer.continuous,
        "rtc": viewer.rtc,
        "rtc_distance": viewer.rtc_distance if viewer.rtc else None,
        "initial_speed": viewer.speed,
        "motion": viewer.motion,
        "controller": getattr(viewer, "backend", "sonic"),
        "episodes": [],
    }
    _save(root / "summary.json", {**summary, "outcome": "running", "requests": 0})
    try:
        while True:
            directory = root / f"world-{viewer.episode + 1:03d}"
            directory.mkdir()
            start = viewer.round
            with open_body(viewer, directory) as body:
                viewer.begin(body)
                try:
                    _drive(viewer, provider, body, directory, summary)
                except (RuntimeError, ArithmeticError, ValueError) as exc:
                    _save(directory / "failure.json", {"exception": type(exc).__name__})
                    viewer.fail()
                finally:
                    _save(
                        directory / "messages.json",
                        {"episode": viewer.episode, "messages": viewer.messages},
                    )
                    summary["episodes"].append(
                        {
                            "world": viewer.episode,
                            "requests": viewer.round - start,
                            "simulation_seconds": viewer.ms / 1000,
                            "outcome": viewer.boundary or "interrupted",
                        }
                    )
            if viewer.boundary == "end":
                summary["outcome"] = "end"
                break
    finally:
        summary["requests"] = viewer.round
        _save(root / "summary.json", summary)
    viewer.finish(summary)
    return summary
