"""Persist public decisions and their RGB inputs for independent review."""

import json
import time

from ..action import canonical
from ..agent import Request
from ..replay import digest
from .profile import SYSTEM


def save(path, value):
    path.write_text(canonical(value) + "\n", encoding="utf-8")


class Recording:
    """The provider receives only Request. Write evidence before awaiting its next response."""

    def __init__(self, folder, provider, sim, task, limit, *, system=SYSTEM):
        self.root = folder / "public"
        self.root.mkdir()
        (self.root / "media").mkdir()
        (self.root / "system.txt").write_text(system, encoding="utf-8")
        self.sim, self.provider = sim, provider
        self.trace = {"body": "a3", "limit": limit, "task": task, "turns": []}
        self.turn = None

    def respond(self, request: Request) -> str:
        # A paused step must not count a future request if the operator stops here.
        if self.sim.viewer:
            self.sim.viewer.request(request.rgb)
        directory = self.root / f"{len(self.trace['turns']) + 1:03d}"
        directory.mkdir()
        (directory / "prompt.txt").write_text(request.prompt, encoding="utf-8")
        payload = json.loads(request.payload)
        payload.pop("task")
        payload.pop("body", None)
        keys = []
        for frame in request.rgb:
            key = digest(frame)
            keys.append(key)
            dst = self.root / "media" / (key + ".png")
            if not dst.exists():
                dst.write_bytes(frame)
        self.turn = {
            "at_ms": len(self.sim.torques),
            "input": payload,
            "rgb_sha256": keys,
            "prompt_sha256": digest(request.prompt.encode()),
            "result": "interrupted",
        }
        self.trace["turns"].append(self.turn)
        save(self.root / "trace.json", self.trace)
        start = time.monotonic()
        try:
            raw = self.provider.respond(request)
            if not isinstance(raw, str):
                raise TypeError("provider must return a JSON string")
            encoded = raw.encode()
            (directory / "reply.txt").write_bytes(encoded)
            self.turn.update(reply=raw, reply_sha256=digest(encoded))
        finally:
            self.turn["wait_s"] = time.monotonic() - start
            save(self.root / "trace.json", self.trace)
        if self.sim.viewer:
            self.sim.viewer.reply(raw)
        return raw

    def receipt(self, result, error):
        self.turn.update(result=result, error=error, end_ms=len(self.sim.torques))
        if self.sim.viewer:
            self.sim.viewer.receipt(result, error)
        save(self.root / "trace.json", self.trace)
