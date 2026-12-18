"""Build one self-contained HTML file from the verified simulation or archived example."""

import argparse
import base64
import json
from pathlib import Path

from .action import canonical
from .agent import profile
from .prompt import SUFFIX, SYSTEM
from .replay import verify


def _uri(path, mime):
    return "data:" + mime + ";base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def render(directory: Path, media: Path | None = None) -> str:
    """Audit before rendering. Do not include files unreferenced by the record."""
    inputs = {name: directory / (name + ".json") for name in ("r2v2",)}
    return _page(inputs, media)


def render_simulation(folder: Path) -> str:
    """Use the episode's two rendered videos and the independently replayed score."""
    import numpy as np

    from .a3.runtime import verify_episode

    score = verify_episode(folder)
    scene = json.loads((folder / "scene.json").read_bytes())
    if scene["robot"] != "a3":
        raise ValueError("Expected AgiBot A3")
    summary = json.loads((folder / "summary.json").read_bytes())
    with np.load(folder / "audit.npz", allow_pickle=False) as samples:
        base = samples["base"]
        displacement = float(np.linalg.norm(base[-1, :2] - base[0, :2]))
    return _page(
        {"a3": folder / "public/trace.json"},
        folder / "public/media",
        movie_paths={"video": folder / "replay.mp4", "hand": folder / "hand.mp4"},
        score=score,
        run_info={
            "provider": scene.get("decision_model", scene["provider"]),
            "outcome": summary["outcome"],
            "requests": summary["requests"],
            "displacement_m": displacement,
        },
        verified_prompts=folder / "public",
    )


def _page(
    inputs,
    media,
    *,
    movie_paths=None,
    score=None,
    run_info=None,
    verified_prompts=None,
):
    traces = {}
    images = {}
    videos = {}
    for name, path in inputs.items():
        data = json.loads(path.read_bytes())
        if data["body"] != name:
            raise ValueError("body mismatch")
        if verified_prompts is None:
            verify(data, media)
            body = profile(name)
        for i, t in enumerate(data["turns"], 1):
            t["prompt"] = (
                (verified_prompts / f"{i:03d}" / "prompt.txt").read_text()
                if verified_prompts
                else (
                    SYSTEM + SUFFIX + canonical({**t["input"], "body": body, "task": data["task"]})
                )
            )
            if media:
                for digest in t["rgb_sha256"]:
                    if digest not in images:
                        images[digest] = _uri(media / (digest + ".png"), "image/png")
        if media:
            videos[name] = {
                view: _uri(
                    movie_paths[view] if movie_paths else media / f"{name}-{view}.mp4", "video/mp4"
                )
                for view in ("video", "hand")
            }
        traces[name] = {
            "task": data["task"],
            "turns": [
                {
                    k: row[k]
                    for k in (
                        "at_ms",
                        "prompt",
                        "prompt_sha256",
                        "reply",
                        "reply_sha256",
                        "result",
                        "error",
                        "rgb_sha256",
                    )
                }
                for row in data["turns"]
            ],
        }
    if len({d["task"] for d in traces.values()}) != 1:
        raise ValueError("paired traces must share an instruction")
    bundle = json.dumps(
        {
            "traces": traces,
            "images": images,
            "videos": videos,
            "score": score,
            "run": run_info,
        },
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", r"\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    return template.replace("__TRACE_DATA__", bundle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="directory containing r2v2.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media", type=Path, help="local PNG and MP4 bundle")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".html":
        parser.error("output must be an .html file")
    page = render(args.directory, args.media)
    args.output.write_text(page, encoding="utf-8")
    print(f"Saved {args.output} ({len(page.encode()):,} bytes)")


if __name__ == "__main__":
    main()
