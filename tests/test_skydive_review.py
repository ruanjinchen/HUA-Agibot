"""Private post-session evidence for the A3 operator console."""

import json
import os
import subprocess
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from hua.a3.skydive_review import review


@unittest.skipUnless(find_spec("mujoco") and find_spec("numpy"), "install the a3 extra")
class ReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "scene.json").write_text('{"scene":"kitchen"}')
        (self.folder / "outcome.txt").write_text("interrupted")

    def test_system_ffmpeg_then_bundled_binary(self):
        from hua.a3.video import _ffmpeg

        with patch("shutil.which", return_value="/bin/ffmpeg"):
            self.assertEqual(_ffmpeg(), "/bin/ffmpeg")
        with (
            patch("shutil.which", return_value=None),
            patch("imageio_ffmpeg.get_ffmpeg_exe", return_value="/bundled/ffmpeg"),
        ):
            self.assertEqual(_ffmpeg(), "/bundled/ffmpeg")

    def test_audit_failure_keeps_movie_and_encoder_failure_preserves_it(self):
        def render(folder, path):
            self.assertEqual(folder, self.folder)
            path.write_bytes(b"movie")

        with (
            patch("hua.a3.kitchen_eval.audit", side_effect=ValueError("invalid recording")),
            patch("hua.a3.video.render", side_effect=render),
            self.assertRaisesRegex(ValueError, "invalid recording"),
        ):
            review(self.folder)
        replay = self.folder / "replay.mp4"
        self.assertEqual(replay.read_bytes(), b"movie")
        with (
            patch("hua.a3.kitchen_eval.audit"),
            patch("hua.a3.video.render", side_effect=RuntimeError("encoder failure")),
            self.assertRaisesRegex(RuntimeError, "encoder failure"),
        ):
            review(self.folder)
        self.assertEqual(replay.read_bytes(), b"movie")
        self.assertFalse((self.folder / "review_sha256.json").exists())

    def _early_exit(self, open_body, task, outcome):
        from hua.a3.kitchen_eval import WARMUP
        from hua.a3.video import FPS, _ffmpeg

        folder = self.folder
        with open_body(None, folder) as body:
            body.warmup()
        scene = json.loads((folder / "scene.json").read_bytes())
        scene.update(task=task, provider="Skydive")
        (folder / "scene.json").write_text(json.dumps(scene))
        (folder / "outcome.txt").write_text(outcome)
        events = folder / "events.jsonl"
        events.write_text(json.dumps({"event": outcome}) + "\n")
        (folder / "summary.json").write_text(json.dumps({"outcome": outcome}))
        public = folder / "public"
        public.mkdir()
        (public / "trace.json").write_text(json.dumps({"turns": [], "task": task}))
        report = review(folder)
        manifest = json.loads((folder / "review_sha256.json").read_bytes())
        self.assertIn("summary.json", manifest)
        self.assertIn("public/trace.json", manifest)
        self.assertEqual(report["steps"], WARMUP)
        self.assertEqual(report, json.loads((folder / "verification.json").read_bytes()))
        self.assertEqual(report, review(folder, check=True))
        self.assertEqual(list(public.iterdir()), [public / "trace.json"])
        movie = folder / "replay.mp4"
        frames = subprocess.check_output(
            [_ffmpeg(), "-v", "error", "-nostdin", "-i", movie, "-f", "framehash", "-"]
        ).splitlines()
        self.assertEqual(sum(line.startswith(b"0,") for line in frames), WARMUP * FPS // 1000)
        events.write_text("")
        with self.assertRaisesRegex(ValueError, "evidence differs"):
            review(folder, check=True)
        return report

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "set HUA_TEST_A3=1 for MuJoCo")
    def test_reset_without_a_decision(self):
        from hua.a3.body import open_body
        from hua.a3.kitchen_eval import TASK

        report = self._early_exit(open_body, TASK, "reset")
        self.assertFalse(report["passed"])
        self.assertFalse(report["placement_complete"])

    @unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "set HUA_TEST_A3=1 for A3")
    def test_a3_custom_goal_is_diagnostic_only(self):
        from hua.a3.body import open_body

        report = self._early_exit(open_body, "Stay here.", "abort")
        self.assertTrue(report["diagnostics_only"])
        self.assertTrue({"physical_goal", "placement_complete", "passed"}.isdisjoint(report))
