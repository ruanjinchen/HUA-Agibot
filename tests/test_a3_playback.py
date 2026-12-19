"""Check replay timing independently of model services and the display."""

import json
import os
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.getenv("HUA_TEST_A3") == "1", "requires A3")
class ReplayTests(unittest.TestCase):
    def test_sampled_replay_matches_original_movie_frames(self):
        import numpy as np

        from hua.a3.geometry import SEED
        from hua.a3.model import recorded_kitchen
        from hua.a3.playback import load_recording
        from hua.a3.video import FPS

        scene = {"robot": "a3", "scene": "kitchen", "seed": SEED}
        model = recorded_kitchen(scene)
        q = np.arange(81 * model.nq).reshape(81, model.nq)
        v = np.arange(81 * model.nv).reshape(81, model.nv)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "scene.json").write_text(json.dumps(scene))
            clip = folder / "replay.npz"
            np.savez(clip, qpos=q[::10], qvel=v[::10], step_ms=10)
            _, poses, velocities, dt = load_recording(folder)
            self.assertEqual((len(poses) - 1) * dt, 80)
            np.testing.assert_array_equal(velocities, v[::10])
            frame_ms = 1000 // FPS
            np.testing.assert_array_equal(poses[: -1 : frame_ms // dt], q[:-1:frame_ms])
            np.savez(folder / "physics.npz", qpos=q, qvel=v)
            self.assertEqual(load_recording(folder)[-1], 1)
            self.assertEqual(load_recording(clip, with_velocity=False)[-2:], (None, 10))
            np.savez(clip, qpos=q, qvel=v, step_ms=0)
            with self.assertRaisesRegex(ValueError, "interval"):
                load_recording(clip)
