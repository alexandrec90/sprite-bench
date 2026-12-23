"""Command line: `sprite-bench guide | run | check`."""

import argparse
import sys
import time
from pathlib import Path

from sprite_bench.bench import CORRECTIONS, Options, make_views, run_bench, write_guides
from sprite_bench.comfy import Comfy, ComfyError, Settings, missing_files
from sprite_bench.painters import PAINTERS, Brief
from sprite_bench.templates import TEMPLATES

DEFAULT_SUBJECT = (
    "demon creature with brown leathery hide, bone spikes on its shoulders, "
    "red eyes, long claws and a ragged loincloth"
)


def _listing(known: dict, text: str) -> tuple[str, ...]:
    names = tuple(known) if text == "all" else tuple(text.split(","))
    unknown = [n for n in names if n not in known]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown: {', '.join(unknown)}; choose from {', '.join(known)}"
        )
    return names


def painter_list(text: str) -> tuple[str, ...]:
    return _listing(PAINTERS, text)


def correction_list(text: str) -> tuple[str, ...]:
    return _listing(CORRECTIONS, text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sprite-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="say whether ComfyUI and its models are in place")
    guide = commands.add_parser("guide", help="write the guide sheet and a prompt for a chat model")
    run = commands.add_parser("run", help="paint, correct, finish and compare")
    for sub in (guide, run):
        sub.add_argument("--template", choices=sorted(TEMPLATES), default="humanoid")
        sub.add_argument("--pose", default="stand")
        sub.add_argument("--subject", default=DEFAULT_SUBJECT, help="what to paint, in words")
        sub.add_argument("--out", type=Path, help="output folder; default runs/<time>")
    run.add_argument(
        "--painters", type=painter_list, default=tuple(PAINTERS), help="comma list or all"
    )
    run.add_argument(
        "--corrections", type=correction_list, default=tuple(CORRECTIONS), help="comma list or all"
    )
    run.add_argument("--reference", type=Path, help="concept image for the -ref painters")
    run.add_argument("--import", dest="imports", type=Path, nargs="+", default=[], metavar="FILE")
    run.add_argument("--seed", type=int, default=1)
    run.add_argument("--steps", type=int, default=28)
    run.add_argument("--control-strength", type=float, default=0.6, help="how hard the guide pulls")
    run.add_argument("--control-end", type=float, default=0.6, help="when the guide lets go, 0-1")
    run.add_argument("--reference-weight", type=float, default=0.7)
    run.add_argument(
        "--refine", type=float, default=0.45, help="how much import-refined changes, 0-1"
    )
    run.add_argument("--height", type=int, default=64, help="sprite height in pixels")
    run.add_argument("--colors", type=int, default=32)
    return parser


def _check(settings: Settings) -> int:
    missing = missing_files(settings.comfyui_dir)
    for path in missing:
        print(f"missing: {settings.comfyui_dir / path}")
    if not missing:
        print(f"ComfyUI is ready in {settings.comfyui_dir}")
    return 1 if missing else 0


def _run(args: argparse.Namespace, folder: Path) -> int:
    for path in [*args.imports, *([args.reference] if args.reference else [])]:
        if not path.is_file():
            raise ValueError(f"no such image: {path}")
    options = Options(
        template=args.template,
        pose=args.pose,
        painters=args.painters,
        corrections=args.corrections,
        height=args.height,
        colors=args.colors,
    )
    brief = Brief(
        subject=args.subject,
        seed=args.seed,
        steps=args.steps,
        control_strength=args.control_strength,
        control_end=args.control_end,
        reference=args.reference,
        reference_weight=args.reference_weight,
        imports=tuple(args.imports),
        refine=args.refine,
    )
    results = run_bench(options, brief, folder, Comfy(Settings()))
    for r in results:
        detail = r.note or f"mismatch {r.disagreement}, {r.seconds} s"
        print(f"{r.status:8}{r.painter:16}{r.correction:17}{detail}")
    print(f"open {(folder / 'index.html').resolve()}")
    return 1 if any(r.status == "failed" for r in results) else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        return _check(Settings())
    folder = args.out or Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    try:
        if args.command == "guide":
            write_guides(make_views(args.template, args.pose), args.subject, folder)
            print(f"wrote {folder.resolve()}")
            return 0
        return _run(args, folder)
    except (ComfyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
