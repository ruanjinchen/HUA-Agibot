"""Offline A3 spectator cameras. Only recorded joint and base poses are rendered."""

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj

from .kitchen_video import camera_path
from .playback import load_recording

FPS = 25


def _ffmpeg():
    executable = shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
    except ImportError as exc:
        raise RuntimeError("Video export requires FFmpeg or the imageio-ffmpeg package") from exc
    return get_ffmpeg_exe()


def render(folder: Path, output: Path, *, view: str = "follow") -> None:
    """Encode a 1× MP4 from a full log or sampled replay without stepping the simulator."""
    folder, output = Path(folder), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if view not in ("follow", "hand"):
        raise ValueError("expected follow or hand")
    if output.suffix.lower() != ".mp4":
        raise ValueError("expected an .mp4 destination")
    model, qpos, _, step_ms = load_recording(folder, with_velocity=False)
    stride, remainder = divmod(1000, FPS * step_ms)
    if remainder:
        raise ValueError(f"Recording interval must divide {1000 // FPS} ms for {FPS} fps")
    # The last row marks the end of the final interval.
    poses = qpos[:-1:stride]
    hand = view == "hand"
    data = mj.MjData(model)
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    width, height = 1280, 720
    model.vis.quality.offsamples = 4
    model.vis.quality.shadowsize = 2048
    options.geomgroup[:] = [1, 1, 1, 0, 0, 1]
    path = camera_path(model, poses, hand)
    model.vis.global_.offwidth, model.vis.global_.offheight = width, height

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp)
        overlay = "eq=saturation=1.06:contrast=1.018"
        command = [
            _ffmpeg(),
            "-nostdin",
            "-loglevel",
            "error",
            "-filter_threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-framerate",
            str(FPS),
            "-i",
            "pipe:0",
            "-vf",
            overlay,
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "21",
            "-g",
            "50",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "movie.mp4",
        ]
        with (
            mj.Renderer(model, height=height, width=width, max_geom=4500) as renderer,
            subprocess.Popen(command, stdin=subprocess.PIPE, cwd=directory) as writer,
            writer.stdin as stream,
        ):
            for i, (pose, position) in enumerate(zip(poses, path, strict=True)):
                data.time, data.qpos[:] = i / FPS, pose
                mj.mj_fwdPosition(model, data)
                center, azimuth, elevation, distance, fovy = position
                camera.lookat[:] = center
                camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
                model.vis.global_.fovy = fovy
                renderer.update_scene(data, camera=camera, scene_option=options)
                pixels = renderer.render()
                stream.write(pixels.tobytes())
        if writer.returncode:
            raise RuntimeError(f"ffmpeg failed with exit code {writer.returncode}")
        (directory / "movie.mp4").replace(output)
