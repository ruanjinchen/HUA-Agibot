"""Loopback-only A3 spectator. No browser input is an agent action."""

import json
import os
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

VIEWS = ("follow", "hand", "wide")
SPEEDS = (0.5, 1.0, 2.0, 4.0)


def configure_renderer(args):
    """Choose EGL before importing MuJoCo on a headless Linux host."""
    if (
        getattr(args, "viewer", False)
        and sys.platform.startswith("linux")
        and not os.getenv("DISPLAY")
    ):
        os.environ.setdefault("MUJOCO_GL", "egl")


def _display_action(action):
    """Only display protocol fields, even for proposals rejected by the body."""
    keys = {"type", "state_version"}
    if not isinstance(action, dict) or action.get("type") not in (
        "five_point",
        "finish",
        "abort",
    ):
        return {"type": "invalid"}
    clean = {k: v for k, v in action.items() if k in keys and type(v) in (int, float, str)}
    if action["type"] == "five_point":
        for key in ("support", "grip", "duration_s"):
            if type(action.get(key)) in (int, float, str):
                clean[key] = action[key]
        for key in ("pelvis", "left_wrist", "right_wrist", "left_ankle", "right_ankle"):
            v = action.get(key)
            if (
                isinstance(v, list)
                and len(v) == 6
                and all(type(x) in (int, float) and abs(x) <= 360 for x in v)
            ):
                clean[key] = v
    json.dumps(clean, allow_nan=False)
    return clean


def add_viewer_options(parser, *, default_port=18765, always_on=False):
    if always_on:
        parser.set_defaults(viewer=True)
    else:
        parser.add_argument("--viewer", action="store_true", help="open the live browser window")
    parser.add_argument(
        "--viewer-port",
        type=int,
        default=default_port,
        help="loopback port (default %(default)s, 0 for automatic)",
    )
    parser.add_argument("--viewer-speed", type=float, choices=SPEEDS, default=1.0)
    parser.add_argument("--no-browser", action="store_true", help="only print the viewer link")


class _Handler(BaseHTTPRequestHandler):
    """Serve a fixed set of resources for this session, never the working directory."""

    def log_message(self, *_):
        pass  # Keep the session URL out of access logs.

    def _send(self, data=b"", mime="text/plain", status=200, frame_id=None, sim_ms=None):
        try:
            self.send_response(status)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            if frame_id is not None:
                self.send_header("X-Frame", str(frame_id))
            if sim_ms is not None:
                self.send_header("X-Sim-Ms", str(sim_ms))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        v = self.server.viewer
        path, _, query = self.path.partition("?")
        if path == v.prefix:
            return self._send(v.page, "text/html; charset=utf-8")
        if path == v.prefix + "state":
            data = v.state()
            self._send(json.dumps(data, allow_nan=False).encode(), "application/json")
            if data["phase"] in ("finished", "error"):
                v.seen.set()
            return
        if path == v.prefix + "frame":
            with v.cv:
                v.cv.wait_for(lambda: str(v.frame_id) != query or v.closed, timeout=1)
                frame, seq = v.frame, v.frame_id
            if frame and str(seq) != query:
                return self._send(frame, "image/jpeg", frame_id=seq)
            return self._send(status=204)
        if path in (v.prefix + "rgb/0", v.prefix + "rgb/1", v.prefix + "rgb/2"):
            with v.cv:
                if v.rgb and query == str(v.round):
                    image = v.rgb[int(path[-1])]
                else:
                    image = None
            if image:
                return self._send(image, "image/png")
        self._send(status=404)

    def do_POST(self):
        v = self.server.viewer
        origin = self.headers.get("Origin")
        if not self.path.startswith(v.prefix + "control/") or self.headers.get("X-HUA") != "viewer":
            return self._send(status=403)
        if origin and urlsplit(origin).netloc != self.headers.get("Host"):
            return self._send(status=403)
        command = self.path.removeprefix(v.prefix + "control/")
        if command in ("message", "reset", "end") and v.chat_enabled:
            if (
                self.headers.get_content_type() != "application/json"
                or "Transfer-Encoding" in self.headers
            ):
                return self._send(status=400)
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 24576:
                    return self._send(status=400)
                self.connection.settimeout(5)
                payload = json.loads(self.rfile.read(size).decode("utf-8"))
            except (OSError, ValueError, RecursionError):
                return self._send(status=400)
            return self._send(status=v.post(command, payload))
        self._send(status=204 if v.control(command) else 400)


class LiveViewer:
    """Pace the simulation clock. A separate GL thread consumes the latest pose only."""

    chat_enabled = False

    def __init__(self, args):
        self.args = args
        self.cv = threading.Condition()
        self.seen = threading.Event()
        self.prefix = "/" + secrets.token_urlsafe(18) + "/"
        self.server = None
        self.worker = None
        self.closed = False
        self.frame = self.rgb = None
        self.frame_id = self.round = self.ms = 0
        self.view = "follow"
        self.speed = args.viewer_speed
        self.phase = "ready"
        self.paused = True
        self.single = False
        self.deadline = None
        self.wait_start = None
        self.wait_s = 0
        self.history = []
        self.decision = self.summary = None
        self.camera_error = None

    def __enter__(self):
        if not self.args.viewer:
            return None
        if not 0 <= self.args.viewer_port <= 65535:
            raise ValueError("--viewer-port must be in 0..65535")
        self.page = Path(__file__).with_name("live.html").read_bytes()
        try:
            self.server = ThreadingHTTPServer(("127.0.0.1", self.args.viewer_port), _Handler)
        except OSError as exc:
            raise OSError(f"{exc}. Try --viewer-port 0 for a free port.") from exc
        self.server.viewer = self
        self.url = f"http://127.0.0.1:{self.server.server_port}{self.prefix}"
        self.http = threading.Thread(target=self.server.serve_forever, args=(0.1,), daemon=True)
        self.http.start()
        return self

    def start(self, model, initial_qpos, *, scene, task, limit, recorded):
        with self.cv:
            self.scene, self.task, self.limit, self.recorded = scene, task, limit, recorded
            self.qpos = initial_qpos.copy()
            self.worker = threading.Thread(target=self._render, args=(model,), daemon=True)
            self.worker.start()
            self.cv.wait_for(lambda: self.frame is not None or self.camera_error is not None)
            if self.camera_error:
                raise RuntimeError("Cannot initialize spectator camera") from self.camera_error
        hint = "enter a task" if self.chat_enabled else "press Start"
        print(f"Live viewer · {hint} in your browser\n{self.url}", flush=True)
        desktop = (
            os.getenv("DISPLAY")
            or os.getenv("WAYLAND_DISPLAY")
            or sys.platform in ("win32", "darwin")
        )
        if not self.args.no_browser and desktop:
            threading.Thread(target=webbrowser.open, args=(self.url,), daemon=True).start()
        if self.chat_enabled:
            return
        with self.cv:
            self.cv.wait_for(lambda: not self.paused)
            self.phase = "warmup"
            self.deadline = time.monotonic()

    def _render(self, model):
        try:
            from .live_camera import LiveCamera

            camera = LiveCamera(model, self.scene)
            try:
                last = None
                while True:
                    with self.cv:
                        self.cv.wait_for(
                            lambda last=last: self.closed or last != (self.ms, self.view)
                        )
                        if self.closed:
                            return
                        last = self.ms, self.view
                        pose = self.qpos
                    frame = camera.frame(pose, *last)
                    with self.cv:
                        self.frame, self.frame_id = frame, self.frame_id + 1
                        self.cv.notify_all()
                    # Drop stale frames at higher simulation speeds.
                    time.sleep(0.018)
            finally:
                camera.close()
        except Exception as exc:  # noqa: BLE001 - Wake the waiting simulation on any GL failure.
            with self.cv:
                self.camera_error = exc
                self.cv.notify_all()
            print(f"Spectator camera stopped: {exc}", file=sys.stderr)

    def state(self):
        with self.cv:
            wait = (
                time.monotonic() - self.wait_start if self.wait_start is not None else self.wait_s
            )
            return {
                "task": self.task,
                "scene": self.scene,
                "controller": getattr(self.args, "backend", "sonic"),
                "recorded": self.recorded,
                "transfer": getattr(self.args, "mode", None) == "transfer",
                "motion": getattr(self.args, "motion", "baseline"),
                "phase": self.phase,
                "paused": self.paused,
                "speed": self.speed,
                "view": self.view,
                "ms": self.ms,
                "round": self.round,
                "limit": self.limit,
                "wait_s": round(wait, 2),
                "decision": self.decision,
                "history": self.history[-6:],
                "summary": self.summary,
                "camera_error": self.camera_error is not None,
            }

    def control(self, command):
        with self.cv:
            if self.closed or self.phase in ("finished", "error"):
                return False
            if command in VIEWS:
                self.view = command
            elif self.phase == "verifying":
                return False
            elif command in ("play", "pause", "step"):
                self.paused, self.single = command == "pause", command == "step"
                self.deadline = None
            elif command in {f"speed-{s:g}" for s in SPEEDS}:
                self.speed = float(command[6:])
                self.deadline = None
            else:
                return False
            self.cv.notify_all()
            return True

    def tick(self, sim_ms, qpos):
        """Called on the physics thread at policy boundaries. Never write to the plant."""
        with self.cv:
            dt = (sim_ms - self.ms) / 1000
            self.ms, self.qpos = sim_ms, qpos.copy()
            self.cv.notify_all()
            while True:
                if self.paused:
                    self.cv.wait()
                    continue
                now = time.monotonic()
                if self.deadline is None:
                    self.deadline = now
                delay = self.deadline + dt / self.speed - now
                if delay <= 0:
                    self.deadline = max(now - 0.05, self.deadline + dt / self.speed)
                    return
                self.cv.wait(timeout=delay)

    def request(self, rgb):
        with self.cv:
            self.cv.wait_for(lambda: not self.paused)
            self.round += 1
            self.rgb = tuple(rgb)
            self.decision = None
            self.phase = "waiting"
            self.wait_start = time.monotonic()

    def reply(self, raw):
        with self.cv:
            self.wait_s = time.monotonic() - self.wait_start
            self.wait_start = self.deadline = None
            # Never expose a raw service response, credential, or internal prompt.
            try:
                if len(raw) > 16384:
                    raise ValueError
                packet = json.loads(raw)
                self.decision = {"action": _display_action(packet["action"])}
                for key in ("evidence", "progress"):
                    if isinstance(packet.get(key), str):
                        self.decision[key] = packet[key][:512]
            except (KeyError, ValueError, TypeError, RecursionError):
                self.decision = {"action": {"type": "invalid"}}
            self.cv.wait_for(lambda: not self.paused)
            self.phase = "acting"

    def receipt(self, result, error=None):
        with self.cv:
            self.history.append(
                {
                    "round": self.round,
                    "ms": self.ms,
                    "type": self.decision["action"]["type"],
                    "result": result,
                    "error": error,
                }
            )
            self.phase = "holding" if result == "finish" else "observing"
            if self.single and result in ("accepted", "rejected") and self.round < self.limit:
                self.paused, self.single = True, False
                self.deadline = None

    def verifying(self):
        with self.cv:
            self.phase = "verifying"
            self.paused = False

    def finish(self, summary):
        keys = ("outcome", "placement_complete", "strict", "exercise_passed")
        with self.cv:
            self.phase = "finished"
            self.summary = {k: summary[k] for k in keys if k in summary}
        self.seen.wait(timeout=1.5)

    def __exit__(self, exc_type, *_):
        if not self.server:
            return
        if exc_type and self.worker and self.frame:
            with self.cv:
                self.phase = "error"
                self.summary = {"outcome": exc_type.__name__}
            self.seen.wait(timeout=0.8)
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        if self.worker:
            self.worker.join(timeout=5)
        self.server.shutdown()
        self.server.server_close()
        self.http.join(timeout=2)
