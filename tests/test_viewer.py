import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hua.viewer import render, render_simulation

ROOT = Path(__file__).resolve().parents[1] / "examples" / "S6-D-T6"


class ViewerTest(unittest.TestCase):
    def test_sonic_report_uses_verified_episode(self):
        runtime = Mock()
        runtime.verify_episode.return_value = {"exercise_passed": True}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"hua.a3.runtime": runtime}),
        ):
            root = Path(tmp)
            import numpy as np

            (root / "scene.json").write_text(
                '{"controller":"sonic", "robot":"a3","provider":"A3Demo"}'
            )
            (root / "summary.json").write_text('{"outcome":"finish","requests":6}')
            np.savez(root / "audit.npz", base=[[1, 2, 1], [4, 6, 1]])
            with patch("hua.viewer._page") as page:
                render_simulation(root)
                runtime.verify_episode.assert_called_once_with(root)
                self.assertEqual(set(page.call_args.args[0]), {"a3"})
                self.assertTrue(page.call_args.kwargs["score"]["exercise_passed"])
                self.assertEqual(page.call_args.kwargs["run_info"]["displacement_m"], 5.0)

    def test_json_only_viewer(self):
        page = render(ROOT)
        content = page.split('id="records">', 1)[1].split("</script>", 1)[0]
        bundle = json.loads(content)
        self.assertEqual(bundle["images"], {})
        self.assertEqual(bundle["videos"], {})
        self.assertEqual(set(bundle["traces"]), {"r2v2"})
        for item in bundle["traces"].values():
            self.assertIn(item["task"], item["turns"][0]["prompt"])

    def test_untrusted_text_does_not_close_script(self):
        with tempfile.TemporaryDirectory() as dest:
            for p in ROOT.glob("*.json"):
                d = json.loads(p.read_bytes())
                d["annotation"] = "</script><script>throw 42</script>"
                (Path(dest) / p.name).write_text(json.dumps(d), encoding="utf-8")
            self.assertNotIn("</script><script>throw", render(Path(dest)))

    def test_missing_media_is_not_silently_ignored(self):
        with tempfile.TemporaryDirectory() as dest, self.assertRaises(FileNotFoundError):
            render(ROOT, Path(dest))
