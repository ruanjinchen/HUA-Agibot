"""Offline entry point for a source checkout or an installed package."""

import argparse
import json
import sys
from pathlib import Path

from .action import schema
from .agent import profile
from .replay import verify


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in {"schema", "replay", "-h", "--help"}:
        from .a3.__main__ import main as simulate

        return simulate()
    parser = argparse.ArgumentParser(
        prog="python -m hua",
        epilog="AgiBot A3 simulation: python -m hua.a3 --help (check, demo, run, chat, skydive, verify, video, report)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("schema", help="print the recorded structured response contract")
    show.add_argument("body", choices=["a3", "r2v2"])
    check = sub.add_parser("replay", help="audit one or more recorded traces offline")
    check.add_argument("files", type=Path, nargs="+")
    check.add_argument("--media", type=Path, help="also check PNGs by digest in this directory")
    check.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.command == "schema":
        print(json.dumps(schema(profile(args.body)), indent=2))
        return
    for path in args.files:
        try:
            data = json.loads(path.read_bytes())
            rows = verify(data, args.media)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            parser.error(f"{path}: {exc}")
        if args.verbose:
            for s in rows:
                print(
                    f"{s['round']:02}  {s['at_ms'] / 1000:6.2f}s  v{s['state_version']:02}  "
                    f"{s['action']:9}  {s['status']} {s['error'] or ''}".rstrip()
                )
        rejected = sum(s["status"] == "rejected" for s in rows)
        rgb = "PNG bytes verified" if args.media else "RGB digests only"
        print(
            f"{data['body']} | {len(rows)} decisions | {rejected} rejected | "
            f"last {rows[-1]['status']} | {rgb} | protocol verified"
        )


if __name__ == "__main__":
    main()
