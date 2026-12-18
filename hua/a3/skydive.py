"""Loopback operator console. HTTP threads can reserve one input, never touch the plant."""

import json
import re
import secrets
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path

from .live import _Handler
from .skydive_commands import capabilities, check_limits, jog, parse_line

IDLE = ("READY", "REJECTED", "PARTIAL")
HEARTBEAT_S = 2.0


class Console:
    def __init__(self, args):
        self.args = args
        self.stage = None
        self.cv = threading.Condition()
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.page = Path(__file__).with_suffix(".html").read_bytes()
        self.serial = 0
        self.frames = {}
        self.begin()

    def begin(self):
        with self.cv:
            self.frames.clear()
            self.seen = {}
            self.pending = self.closing = self.log = None
            self.stop = ""
            self.client = None
            self.last_seen = 0
            self.data = {
                "session": secrets.token_hex(12),
                "controller": self.args.controller,
                "operator": self.args.operator,
                "task": self.args.task,
                "status": "LOADING",
                "state_version": 0,
                "frame_id": 0,
                "frame_ms": 0,
                "ms": 0,
                "history": [],
                "active": "",
                "detail": "Warming up",
                "action": None,
                "readings": None,
                "observation": None,
                "capabilities": self.limits(),
            }

    def limits(self, standing_z=None):
        return dict(
            capabilities(self.args.controller, standing_z=standing_z),
            sequences=not self.args.no_sequences,
        )

    def state(self, client=None):
        with self.cv:
            if client and client == self.client and self.data["status"] == "EXECUTING":
                self.cancelled()  # A late reconnect cannot revive a cancelled suffix.
                self.last_seen = time.monotonic()
                self.cv.notify_all()
            return json.dumps(self.data, allow_nan=False).encode()

    def continue_sequence(self):
        """Require the submitting tab to poll again after the previous step."""
        with self.cv:
            boundary = time.monotonic()
            self.cv.wait_for(
                lambda: self.cancelled() or self.last_seen > boundary, timeout=HEARTBEAT_S
            )
            return not self.cancelled()

    def publish(self, ms, rgb, **fields):
        with self.cv:
            self.serial += 1
            self.frames[str(self.serial)] = rgb
            if len(self.frames) > 4:
                self.frames.pop(next(iter(self.frames)))
            self.data.update(ms=ms, frame_ms=ms, frame_id=self.serial, **fields)

    def cancelled(self):
        with self.cv:
            if time.monotonic() - self.last_seen > HEARTBEAT_S:
                self.stop = self.stop or "Connection lost"
            return bool(self.stop or self.closing)

    def event(self, kind, **fields):
        with self.cv:
            if self.log:
                line = {
                    "kind": kind,
                    "time": time.time(),
                    "ms": self.data["ms"],
                    "state_version": self.data["state_version"],
                    **fields,
                }
                print(json.dumps(line, allow_nan=False), file=self.log, flush=True)

    def receipt(self, row, status, detail, **values):
        with self.cv:
            row.update(status=status, detail=detail, ms=self.data["ms"], **values)
            self.event("receipt", **row)
            self.data.update(detail=detail)
            if status != "EXECUTING":
                self.data.update(status=status, active="")
                if self.stop and status in IDLE:
                    self.data.update(status="PAUSED", detail=f"{self.stop} · {detail}")

    def post(self, route, payload, client=None):
        with self.cv:
            if not isinstance(payload, dict) or payload.get("session") != self.data["session"]:
                return 409, "Session changed. Check the new observations."
            if self.closing:
                return 409, "Session closing"
            if route == "command":
                return self._reserve(payload, client)
            if set(payload) != {"session"}:
                return 400, "Unexpected control fields"
            status = self.data["status"]
            if route in ("control/reset", "control/end"):
                self.closing = route.split("/")[1]
                self.stop = "Ending session"
                self.data.update(detail="Closing at the next action boundary")
            elif route == "control/stop" and status in (*IDLE, "EXECUTING", "PAUSED"):
                self.stop = "Stopped"
                if status == "EXECUTING":
                    self.data["detail"] = "Stopping after the active action. Tail cancelled."
                else:
                    self.data.update(status="PAUSED", detail="Stopped")
            elif route == "control/resume" and status == "PAUSED":
                self.stop = ""
                self.data.update(status="READY", detail="Resumed. Waiting for input.")
            else:
                return 409, "Control unavailable"
            self.event("control", control=route)
            self.cv.notify_all()
            return 200, self.data["detail"]

    def _reserve(self, payload, client):
        key = payload.get("id")
        version = payload.get("state_version")
        source = payload.get("source")
        text = payload.get("text", "")
        fields = {"session", "id", "state_version", "source", "text"}
        if source in ("button", "jog"):
            fields.update(("key", "step", "hand"))
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[a-zA-Z0-9_.:-]{1,100}", key)
            or type(version) is not int
            or source not in ("command", "button", "jog")
            or not isinstance(text, str)
            or payload.keys() != fields
        ):
            return 400, "Invalid command envelope"
        if key in self.seen:
            if payload != self.seen[key]:
                return 409, "Command ID already used"
            return 409, "Duplicate ignored"
        data = self.data
        if data["status"] not in IDLE or version != data["state_version"]:
            self.event("refused", input=payload, reason="busy or stale")
            return 409, "Busy or stale. Check the fresh frame."
        self.seen[key] = payload
        self.event("input", input=payload)
        row = {
            "id": key,
            "text": text[:2048],
            "source": source,
            "step": 1,
            "total": 1,
            "status": "EXECUTING",
            "detail": "",
            "delta": "",
            "error": "",
            "ms": data["ms"],
        }
        data["history"] = (data["history"] + [row])[-30:]
        data["action"] = None
        try:
            if source != "command":
                text = jog(payload.get("key"), payload.get("step"), payload.get("hand"))
                row.update(text=text)
            commands = parse_line(text)
            if self.args.no_sequences and len(commands) > 1:
                raise ValueError("Sequences disabled")
            for command in commands:
                check_limits(command, data["capabilities"])
        except ValueError as exc:
            self.receipt(row, "REJECTED", str(exc))
            return 422, str(exc)
        self.client = client
        self.last_seen = time.monotonic()
        row.update(total=len(commands))
        self.pending = row, commands
        data.update(status="EXECUTING", active=commands[0].text, detail="Validating", action=None)
        self.cv.notify_all()
        return 202, "Submitted"


class Handler(_Handler):
    def do_GET(self):
        c = self.server.console
        path, _, query = self.path.partition("?")
        if path == c.prefix:
            return self._send(c.page, "text/html; charset=utf-8")
        if path == c.prefix + "state":
            return self._send(c.state(self.headers.get("X-HUA-Client")), "application/json")
        if path in (c.prefix + "rgb/0", c.prefix + "rgb/1", c.prefix + "rgb/2"):
            with c.cv:
                rgb = c.frames.get(query)
            if rgb:
                return self._send(rgb[int(path[-1])], "image/png")
        self._send(status=404)

    def do_POST(self):
        c = self.server.console
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (
            not self.path.startswith(c.prefix)
            or self.headers.get("X-HUA") != "skydive"
            or self.headers.get("Origin", origin) != origin
        ):
            return self._send(status=403)
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if (
                "Transfer-Encoding" in self.headers
                or not 0 < length <= 16384
                or self.headers.get_content_type() != "application/json"
            ):
                raise ValueError
            obj = json.loads(self.rfile.read(length).decode())
            json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        except (ValueError, RecursionError, OverflowError):
            return self._send(status=400)
        code, detail = c.post(self.path[len(c.prefix) :], obj, self.headers.get("X-HUA-Client"))
        self._send(
            json.dumps({"ok": code < 300, "detail": detail}).encode(), "application/json", code
        )


def _review(folder):
    with (folder / "review.log").open("w") as log:
        result = subprocess.run(
            [sys.executable, "-m", "hua.a3.skydive_review", str(folder)],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        if result.returncode:
            print(f"Post-run review failed. See {log.name}", file=sys.stderr, flush=True)
        return result.returncode


def serve(args):
    from .kitchen_eval import TASK
    from .skydive_session import run_world
    from .spectator import spectator

    if args.task is None:
        args.task = TASK
    if not args.task.strip() or len(args.task) > 1000 or not args.task.isprintable():
        raise ValueError("Use a one-line instruction of 1–1000 characters")
    if args.output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.output = Path("runs") / f"{stamp}-skydive-{secrets.token_hex(3)}"
    args.output.mkdir(mode=0o700, parents=True)
    c = Console(args)
    reviews = []
    with (
        ThreadPoolExecutor(max_workers=1) as pool,
        ThreadingHTTPServer(("127.0.0.1", args.viewer_port), Handler) as server,
        spectator(c),
    ):
        server.console = c
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}{c.prefix}"
        print(f"Session directory: {args.output}\nConsole: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            while True:
                folder = args.output / c.data["session"]
                folder.mkdir()
                try:
                    run_world(c, folder)
                except Exception:
                    traceback.print_exc()
                    with c.cv:
                        c.data.update(
                            status="ERROR", active="", detail="Simulation stopped. Reset or end."
                        )
                finally:
                    if (folder / "physics.npz").exists():
                        reviews.append(pool.submit(_review, folder))
                with c.cv:
                    c.cv.wait_for(lambda: c.closing)
                    if c.closing == "end":
                        c.data.update(status="CLOSED", detail="Session ended")
                        break
                    c.begin()
            time.sleep(0.45)
        finally:
            server.shutdown()
            thread.join()
    if any(f.result() for f in reviews):
        raise ValueError("One or more post-run reviews failed")
    print(f"Saved {len(reviews)} session(s) in {args.output}", flush=True)
