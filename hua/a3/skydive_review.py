"""Private, offline evidence for one closed Skydive world."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _evidence(folder):
    files = [
        "scene.json",
        "outcome.txt",
        "physics.npz",
        "audit.npz",
        "verification.json",
        "replay.mp4",
    ]
    for name in ("events.jsonl", "summary.json"):
        if (folder / name).is_file():
            files.append(name)
    files.extend(
        str(path.relative_to(folder))
        for path in (folder / "public").rglob("*")
        if path.is_file() and not path.name.startswith(".")
    )
    return {name: _sha256(folder / name) for name in sorted(files)}


def review(folder: Path, *, check: bool = False) -> dict:
    """Replay recorded torques and export a 1× follow movie, or check prior results read-only."""
    from .kitchen_eval import audit
    from .video import render

    folder = Path(folder)
    if json.loads((folder / "scene.json").read_bytes())["scene"] != "kitchen":
        raise ValueError("expected an AgiBot A3 kitchen recording")
    outcome = (folder / "outcome.txt").read_text().strip()
    manifest = folder / "review_sha256.json"
    if check:
        saved = json.loads(manifest.read_bytes())
        current = _evidence(folder)
        for name in sorted(current.keys() | saved.keys()):
            if saved.get(name) != current.get(name):
                raise ValueError(f"Skydive evidence differs from the saved review: {name}")
        return audit(folder, outcome, compare=True)

    try:
        report = audit(folder, outcome)
    finally:
        # Keep the spectator evidence even for a fault that prevents scoring.
        # Stage rerenders so a broken encoder cannot truncate an existing movie.
        with TemporaryDirectory(dir=folder) as tmp:
            movie = Path(tmp) / "replay.mp4"
            render(folder, movie)
            movie.replace(folder / "replay.mp4")
    manifest.write_text(json.dumps(_evidence(folder), indent=2) + "\n", encoding="utf-8")
    return report


def main():
    from .live import configure_renderer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="closed world directory")
    parser.add_argument("--check", action="store_true", help="check saved evidence without writing")
    args = parser.parse_args()
    args.viewer = not args.check
    configure_renderer(args)
    review(args.folder, check=args.check)
    if args.check:
        print("Saved evidence and independent physics replay agree.")


if __name__ == "__main__":
    main()
