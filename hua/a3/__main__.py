"""Reproduce the kitchen demo or connect a model to the same A3 simulation."""

import argparse
import importlib
import json
import os
from datetime import datetime
from pathlib import Path
from secrets import token_hex

from ..astra import DEFAULT_MODEL, EFFORTS, Codex
from .live import LiveViewer, add_viewer_options, configure_renderer


def factory(path):
    module, sep, name = path.partition(":")
    if not sep or not module or not name:
        raise ValueError("provider must have the form module:factory")
    provider = getattr(importlib.import_module(module), name)()
    if not callable(getattr(provider, "respond", None)):
        raise TypeError("provider requires respond(request)")
    return provider


CODEX_PROVIDERS = ("hua.astra:Codex", "hua.astra:Astra")


def decision_provider(args):
    if args.provider in CODEX_PROVIDERS:
        return Codex(
            model=args.model if args.model is not None else DEFAULT_MODEL,
            effort=args.effort or "high",
            fast=args.fast is not False,
        )
    return factory(args.provider or "hua.chat:Chat")


def main():
    parser = argparse.ArgumentParser(prog="python -m hua.a3")
    sub = parser.add_subparsers(dest="mode", required=True)
    assets = sub.add_parser("check", help="check the A3 assets, checkpoint and kitchen")
    demo = sub.add_parser("demo", help="run the offline walking, wrist and gripper exercise")
    transfer = sub.add_parser("transfer", help="run S1-A-T5 with the offline A3 visual policy")
    transfer.set_defaults(motion="natural")
    live = sub.add_parser("run", help="run a user-selected provider in the same room")
    chat = sub.add_parser("chat", help="give A3 successive tasks from the live browser")
    console = sub.add_parser(
        "skydive", help="control A3 directly from the browser, without a provider"
    )
    add_viewer_options(console, always_on=True, default_port=0)
    console.add_argument(
        "--operator",
        choices=("human", "automation", "skydive"),
        default="human",
        help="record who operates the keyboard (metadata only)",
    )
    console.add_argument("--task", help="display and log a custom English instruction")
    console.add_argument("--output", type=Path, help="new session directory")
    console.add_argument("--no-sequences", action="store_true", help="only allow single commands")
    console.add_argument(
        "--spectator",
        nargs="?",
        type=int,
        const=2,
        metavar="SCREEN",
        help="open a read-only front follow view (Mac display number, default 2)",
    )
    for command in (demo, live, chat):
        command.add_argument(
            "--motion", choices=("baseline", "natural", "humanlike"), default="baseline"
        )
    for command in (assets, demo, transfer, live, chat, console):
        command.add_argument(
            "--controller",
            type=str.lower,
            choices=("hua-5p",),
            default="hua-5p",
            help="HUA-5P pelvis, wrists and ankles",
        )
        command.add_argument(
            "--backend",
            type=str.lower,
            choices=("sonic",) if command is console else ("sonic", "walk-ik"),
            default="sonic",
            help="A3 motion backend (default: sonic)",
        )
    add_viewer_options(chat)
    chat.set_defaults(viewer=True)
    for command in (live, chat):
        source = command.add_mutually_exclusive_group()
        source.add_argument(
            "--provider",
            default="hua.chat:Chat" if command is chat else None,
            help="Python module:factory (viewer default: hua.chat:Chat)",
        )
        source.add_argument(
            "--codex",
            "--astra",
            action="store_const",
            const="hua.astra:Codex",
            dest="provider",
            help="use Codex CLI (online, requires --limit)",
        )
        command.add_argument(
            "--model", "--astra-model", help=f"Codex vision model ID (default {DEFAULT_MODEL})"
        )
        command.add_argument(
            "--effort", choices=EFFORTS, help="Codex reasoning effort (default high)"
        )
        command.add_argument(
            "--fast",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="request Codex Fast mode (default on, increased usage)",
        )
        if command is chat:
            source.add_argument(
                "--replay",
                action="store_true",
                help="offline exercise, send Demo once per reset",
            )
    chat.add_argument(
        "--limit", type=int, help="total requests across tasks and scene resets (default 40)"
    )
    walking = chat.add_mutually_exclusive_group()
    walking.add_argument(
        "--rtc", action="store_true", help="plan the next walk at 20%% of the current one"
    )
    walking.add_argument(
        "--continuous",
        action="store_true",
        help="allow up to three walking segments per model request",
    )
    chat.add_argument(
        "--rtc-distance",
        type=float,
        help="RTC translation cap in metres (natural and humanlike 1.2, baseline 2.5)",
    )
    chat.add_argument("--output", type=Path, help="new session directory")
    for cmd in (demo, transfer, live):
        cmd.add_argument(
            "--scene",
            choices=("kitchen",),
            default="kitchen",
            help="A3 kitchen, seed 1401",
        )
        add_viewer_options(cmd)
        cmd.add_argument("--output", type=Path, help="new directory (default: unique under runs/)")
        cmd.add_argument("--video", action="store_true", help="also render replay.mp4")
    for cmd in (chat, live):
        cmd.set_defaults(viewer_speed=0.5)
    live.add_argument("--limit", type=int, help="maximum provider requests (viewer default: 40)")
    live.add_argument("--task", help="override the original English instruction")
    live.add_argument("--seed", type=int, help="scene seed (kitchen is fixed at 1401)")
    check = sub.add_parser("verify", help="repeat protocol and torque checks for a saved run")
    check.add_argument("folder", type=Path)
    replay = sub.add_parser(
        "replay", help="inspect a saved simulation in MuJoCo (Mac: use mjpython)"
    )
    replay.add_argument(
        "folder", type=Path, help="recording directory containing physics.npz or replay.npz"
    )
    replay.add_argument(
        "--start", type=float, default=0, help="start at this simulation time in seconds"
    )
    replay.add_argument("--speed", type=float, default=1, help="playback speed multiplier")
    replay.add_argument("--once", action="store_true", help="close at the end instead of looping")
    film = sub.add_parser("video", help="render a saved run with FFmpeg")
    film.add_argument("folder", type=Path)
    film.add_argument("--view", choices=["follow", "hand"], default="follow")
    film.add_argument("--output", type=Path, required=True)
    report = sub.add_parser("report", help="build a standalone two-angle HTML replay")
    report.add_argument("folder", type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "chat" and args.rtc_distance is not None:
        if not args.rtc or not 0.32 <= args.rtc_distance <= 2.5:
            parser.error("--rtc-distance requires --rtc and a distance from 0.32 to 2.5 m")
    if hasattr(args, "controller"):
        args.controller = args.backend
    if args.mode == "skydive" and args.spectator is not None and args.spectator < 1:
        parser.error("--spectator requires a positive display number")
    if args.mode in ("chat", "run"):
        if (
            args.fast is not None or args.effort or args.model is not None
        ) and args.provider not in CODEX_PROVIDERS:
            parser.error("--fast, --effort and --model require --codex")
        if args.provider in CODEX_PROVIDERS and args.limit is None:
            parser.error("Codex requires --limit with the authorized request count")
        if args.limit is not None and args.limit < 1:
            parser.error("--limit must be positive")
    if args.mode == "chat" and (args.continuous or args.rtc) and args.replay:
        parser.error("--continuous and --rtc require a live provider")
    configure_renderer(args)
    if args.mode in ("demo", "transfer", "skydive") or getattr(args, "replay", False):
        # Keep CPU replay deterministic unless the user selected a thread count.
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from .assets import verify_assets

    try:
        verify_assets(policy=getattr(args, "backend", None) == "sonic")
        if args.mode == "check":
            from .sonic import check

            check(backend=args.backend)
            label = (
                "SONIC A3-fast 089 / 136k · 50 Hz"
                if args.backend == "sonic"
                else "Walk + arm IK · 250 Hz"
            )
            print(f"AgiBot A3 · OmniPicker 3 · HUA-5P · {label} CPU ready")
            return
        if args.mode == "replay":
            from .playback import play

            play(args.folder, start=args.start, speed=args.speed, once=args.once)
            return
        if args.mode == "video":
            from .video import render

            render(args.folder, args.output, view=args.view)
            return
        if args.mode == "report":
            from ..viewer import render_simulation

            if args.output.suffix.lower() != ".html" or args.output.exists():
                parser.error("choose a new .html file")
            page = render_simulation(args.folder)
            args.output.write_text(page, encoding="utf-8")
            print(f"Saved {args.output}")
            return
        if args.mode == "verify":
            from .runtime import verify_episode

            print(json.dumps(verify_episode(args.folder), indent=2))
            return
        if args.mode == "skydive":
            from .skydive import serve

            serve(args)
            return
        if args.output is None:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            args.output = Path("runs") / f"{stamp}-{args.mode}-{token_hex(3)}"
        if args.mode == "chat":
            from .body import open_body
            from .dialogue import ChatViewer, converse

            limit = 40 if args.limit is None else args.limit
            if args.replay:
                from .demo import OfflineChat

                provider = OfflineChat()
            else:
                provider = decision_provider(args)
            print(f"Session directory: {args.output}", flush=True)
            with ChatViewer(args) as viewer:
                result = converse(viewer, provider, args.output, limit=limit, open_body=open_body)
            print(json.dumps(result, indent=2))
            return
        from .runtime import demo as replay_demo
        from .runtime import simulate

        if args.mode == "run":
            if not args.viewer and (args.provider is None or args.limit is None):
                parser.error("run requires --codex or --provider plus --limit without --viewer")
            provider = decision_provider(args)
        print(f"Episode directory: {args.output}", flush=True)
        with LiveViewer(args) as viewer:
            if args.mode == "demo":
                result = replay_demo(
                    args.output,
                    motion=args.motion,
                    scene=args.scene,
                    viewer=viewer,
                    backend=args.backend,
                )
            elif args.mode == "transfer":
                from .transfer import KitchenTransfer

                result = simulate(
                    KitchenTransfer(),
                    args.output,
                    limit=KitchenTransfer.budget,
                    motion=args.motion,
                    backend=args.backend,
                    scene=args.scene,
                    viewer=viewer,
                )
            else:
                result = simulate(
                    provider,
                    args.output,
                    scene=args.scene,
                    task=args.task,
                    limit=40 if args.limit is None else args.limit,
                    seed=args.seed,
                    motion=args.motion,
                    backend=args.backend,
                    viewer=viewer,
                )
            if viewer:
                viewer.finish(result)
        print(json.dumps(result, indent=2), flush=True)
        if args.video:
            from .video import render

            render(args.output, args.output / "replay.mp4")
            print(f"Saved {args.output / 'replay.mp4'}")
    except (OSError, ValueError, ModuleNotFoundError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        parser.exit(130, "Stopped.\n")


if __name__ == "__main__":
    main()
