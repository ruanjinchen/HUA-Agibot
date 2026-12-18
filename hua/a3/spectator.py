"""Read-only, opt-in third-person display for the AgiBot A3 keyboard console."""

import json
import secrets
import subprocess
import sys
import threading
import webbrowser
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

from .live import _Handler


class StageHandler(_Handler):
    """This origin accepts no operation, even with a valid operator token."""

    def do_POST(self):
        self._send(status=405)

    def do_GET(self):
        stage = self.server.stage
        path, _, query = self.path.partition("?")
        if path == stage.prefix:
            return self._send(stage.page, "text/html; charset=utf-8")
        if path == stage.prefix + "state":
            return self._send(json.dumps(stage.state()).encode(), "application/json")
        if path == stage.prefix + "frame":
            with stage.cv:
                stage.cv.wait_for(
                    lambda: stage.closed or (stage.frame and query != str(stage.frame_id)),
                    timeout=1,
                )
                image, seq, ms = stage.frame, stage.frame_id, stage.frame_ms
            if image and query != str(seq):
                return self._send(image, "image/jpeg", frame_id=seq, sim_ms=ms)
            return self._send(status=204)
        self._send(status=404)


class Stage:
    def __init__(self, console):
        self.console = console
        self.cv = threading.Condition()
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.page = Path(__file__).with_suffix(".html").read_bytes()
        self.closed = self.failed = False
        self.worker = self.frame = self.pending = None
        self.frame_id = self.frame_ms = self.generation = 0
        self.window = None

    def state(self):
        # Do not call console.state(). A spectator cannot supply the operator heartbeat.
        with self.console.cv:
            data = self.console.data
            state = {k: data[k] for k in ("controller", "ms", "status", "active")}
        if self.failed and state["status"] != "CLOSED":
            state.update(status="CAMERA_ERROR")
        return state

    def start_world(self, model, ms, qpos):
        with self.cv:
            self.generation += 1
            self.frame = None
            self.submit(ms, qpos)
            if self.worker is None:
                self.worker = threading.Thread(target=self._render, args=(model,), daemon=True)
                self.worker.start()

    def submit(self, ms, qpos):
        # A single replaceable snapshot. Rendering must never pace or advance the body.
        with self.cv:
            self.pending = self.generation, ms, qpos.copy()
            self.cv.notify_all()

    def _render(self, model):
        try:
            from .live_camera import LiveCamera

            camera = LiveCamera(model, "kitchen", width=1280, height=720)
            camera.options.geomgroup[5] = 1
            generation = 0
            try:
                while True:
                    with self.cv:
                        self.cv.wait_for(lambda: self.closed or self.pending is not None)
                        if self.closed:
                            return
                        world, ms, pose = self.pending
                        self.pending = None
                    if generation != world:
                        camera.last_ms = None
                        generation = world
                    frame = camera.frame(pose, ms, "front")
                    with self.cv:
                        if world == self.generation:
                            self.frame, self.frame_ms = frame, ms
                            self.frame_id += 1
                            self.cv.notify_all()
            finally:
                camera.close()
        except Exception as exc:
            self.failed = True
            print(f"Spectator camera stopped: {exc}", file=sys.stderr, flush=True)

    def open_window(self, url, screen):
        if sys.platform == "darwin" and Path("/usr/bin/swift").is_file():
            helper = Path(__file__).with_name("spectator_mac.swift")
            try:
                self.window = subprocess.Popen(["/usr/bin/swift", str(helper), url, str(screen)])
            except OSError as exc:
                print(f"Spectator window unavailable: {exc}", file=sys.stderr)
            else:

                def fallback():
                    if self.window.wait() and not self.closed:
                        webbrowser.open_new(url)

                threading.Thread(target=fallback, daemon=True).start()
                return
        webbrowser.open_new(url)

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        if self.worker:
            self.worker.join()
        if self.window and self.window.poll() is None:
            self.window.terminate()


@contextmanager
def spectator(console):
    screen = console.args.spectator
    if screen is None:
        yield
        return
    stage = console.stage = Stage(console)
    with ThreadingHTTPServer(("127.0.0.1", 0), StageHandler) as server:
        server.stage = stage
        thread = threading.Thread(target=server.serve_forever, args=(0.1,), daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}{stage.prefix}"
        print(f"Spectator: {url}", flush=True)
        try:
            if not console.args.no_browser:
                stage.open_window(url, screen)
            yield
        finally:
            stage.close()
            server.shutdown()
            thread.join()
