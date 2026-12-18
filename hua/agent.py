"""Shared public profiles, provider protocol and the R2V2 episode driver."""

import json
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .action import PUBLIC_ERRORS, Rejected, canonical, decode, validate
from .memory import Memory
from .observation import observe
from .prompt import SUFFIX, SYSTEM


def profile(name: str) -> dict:
    """Return a fresh copy of the body-specific public description."""
    if name not in ("a3", "r2v2"):
        raise ValueError("expected a3 or r2v2")
    return json.loads((Path(__file__).parent / "profiles" / (name + ".json")).read_bytes())


@dataclass(frozen=True)
class Request:
    system: str
    payload: str
    rgb: tuple[bytes, bytes, bytes]

    @property
    def response_schema(self) -> dict:
        from .action import schema

        return schema(json.loads(self.payload)["body"])

    @property
    def prompt(self) -> str:
        return self.system + SUFFIX + self.payload


class Provider(Protocol):
    def respond(self, request: Request) -> str: ...


class Backend(Protocol):
    def observe(self) -> tuple[dict, tuple[bytes, bytes, bytes]]: ...

    def execute(self, action: dict) -> None:
        """Raise Rejected only before motion. Other exceptions stop the episode."""
        ...


class Agent:
    """Count each decision, and advance the observation only after execution."""

    def __init__(self, body: str, task: str, limit: int):
        if not isinstance(task, str) or not task.strip() or type(limit) is not int or limit <= 0:
            raise ValueError("expected an instruction and a positive decision budget")
        self.task = task
        if body == "a3":
            raise ValueError("Use hua.a3.runtime.simulate for the HUA-5P provider interface")
        self.body = profile(body)
        self.remaining = limit
        self.version = 1
        self.memory = Memory()
        self.observation = None
        self.error = None
        self.outcome = None

    def capture(self, state: dict):
        if self.outcome is not None or self.observation is not None:
            raise RuntimeError("unexpected capture")
        observation = observe(state, self.body)
        if observation["state_version"] != self.version:
            raise ValueError("observation version mismatch")
        if self.version > 1:
            self.memory.advance(observation["T_current_previous"], self.version)
            self.memory.feedback(observation)
        self.observation = observation

    def payload(self) -> str:
        if self.observation is None or self.outcome is not None:
            raise RuntimeError("expected a pending observation")
        return canonical(
            {
                "task": self.task,
                "body": self.body,
                "observation": self.observation,
                "memory": self.memory.public(),
                "error": self.error,
                "remaining": self.remaining,
            }
        )

    def submit(self, raw: str, execute) -> str:
        if self.outcome is not None or self.observation is None:
            raise RuntimeError("no open decision")
        self.remaining -= 1
        packet = None
        try:
            proposal = decode(raw)
            packet = proposal["action"]
            validate(packet, self.body, self.observation)
            if packet["type"] in ("finish", "abort"):
                self.outcome = packet["type"]
                return self.outcome
            # The low-level adapter only receives the numerical action.
            # Fail closed if it stops midway, even if the caller catches its error.
            self.outcome = "interrupted"
            execute(deepcopy(packet))
        except Rejected as exc:
            self.outcome = None
            self.error = str(exc) if str(exc) in PUBLIC_ERRORS else "format"
            self.memory.reject(packet, self.error)
            result = "rejected"
        else:
            self.memory.accept(proposal, self.version)
            self.version += 1
            self.observation = None
            self.error = None
            self.outcome = None
            result = "accepted"
        if self.remaining == 0:
            self.outcome = "request_limit"
        return result


def run(
    backend: Backend, provider: Provider, *, body: str, task: str, limit: int, on_decision=None
) -> str:
    """Drive an injected adapter. The result is an exit reason, never a physical score."""
    agent = Agent(body, task, limit)
    while agent.outcome is None:
        if agent.observation is None:
            state, images = backend.observe()
            images = tuple(images)
            if len(images) != 3 or any(type(x) is not bytes or not x for x in images):
                raise ValueError("expected three RGB images as encoded bytes")
            agent.capture(state)
        request = Request(SYSTEM, agent.payload(), images)
        result = agent.submit(provider.respond(request), backend.execute)
        if on_decision is not None:
            on_decision(result, agent.error)
    return agent.outcome
