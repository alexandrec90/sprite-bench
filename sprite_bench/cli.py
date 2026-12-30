"""Command line: `sprite-bench <command>`.

guide | run | animate | hands | motion | painterly | look | check | dashboard
"""

import argparse
import sys
import time
from pathlib import Path

from sprite_bench.animate import WOUNDS, Plan, run_animate
from sprite_bench.bench import CORRECTIONS, Options, make_views, run_bench, write_guides
from sprite_bench.choreographer import MODEL, compose
from sprite_bench.comfy import Comfy, ComfyError, Settings, missing_files
from sprite_bench.dashboard import serve
from sprite_bench.gestures import check_name, save_gesture
from sprite_bench.gore import parse_color
from sprite_bench.handscli import add_hands, hands_command, view_motion
from sprite_bench.library import read_record, write_record
from sprite_bench.look import draw_body
from sprite_bench.motion import NAMES
from sprite_bench.movefiles import HOLDING
from sprite_bench.painterly import FLATS, LOOK, WALL, Trial, run_painterly
from sprite_bench.painters import DEFAULT_SUBJECT, PAINTERS, Brief
from sprite_bench.templates import TEMPLATES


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


def animation_list(text: str) -> tuple[str, ...]:
    """Which names exist depends on the body, so `run_animate` is what checks them."""
    return NAMES if text == "all" else tuple(dict.fromkeys(text.split(",")))


# What an animated result's record says of its painting, taken over with the painting.
PAINTING = (
    "subject",
    "template",
    "painter",
    "seed",
    "steps",
    "control_strength",
    "control_end",
    "wounds",
    "wound_strength",
    "checkpoint",
)


def _add_painting(sub: argparse.ArgumentParser) -> None:
    """Options every command that paints shares."""
    sub.add_argument("--reference", type=Path, help="concept image for the -ref painters")
    sub.add_argument("--import", dest="imports", type=Path, nargs="+", default=[], metavar="FILE")
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--steps", type=int, default=28)
    sub.add_argument("--control-strength", type=float, default=0.6, help="how hard the guide pulls")
    sub.add_argument("--control-end", type=float, default=0.6, help="when the guide lets go, 0-1")
    sub.add_argument("--reference-weight", type=float, default=0.7)
    sub.add_argument(
        "--refine", type=float, default=0.45, help="how much import-refined changes, 0-1"
    )
    sub.add_argument("--height", type=int, default=64, help="standing height in pixels")


def _add_animate(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--painter", choices=sorted(PAINTERS), default="sdxl-sheet")
    sub.add_argument(
        "--animations",
        type=animation_list,
        default=NAMES,
        help=f"comma list of movements; all means {', '.join(NAMES)}",
    )
    sub.add_argument(
        "--source", type=Path, metavar="FOLDER", help="use the painting of this earlier result"
    )
    sub.add_argument("--colors", type=int, default=48)
    sub.add_argument("--name", default="MONS", help="start of every sprite file name")
    sub.add_argument("--wounds", default=WOUNDS, help="how it looks once hurt, in words")
    sub.add_argument(
        "--wound-strength", type=float, default=0.55, help="how much the wounds change it, 0-1"
    )
    sub.add_argument("--blood", default="960808", help="blood colour, such as 960808 or 2faa20")


def angle_list(text: str) -> tuple[int, ...]:
    try:
        return tuple(dict.fromkeys(int(part) for part in text.split(",")))
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a comma list of degrees: {text}") from None


def _add_painterly(sub: argparse.ArgumentParser) -> None:
    sub.set_defaults(height=500)
    sub.add_argument("--painter", choices=sorted(PAINTERS), default="sdxl-sheet")
    sub.add_argument("--animation", default="attack", help="the one movement to try")
    sub.add_argument("--angles", type=angle_list, default=(45, 135), help="comma list, 0 to 180")
    sub.add_argument("--tweens", type=int, default=2, help="frames between two key poses")
    sub.add_argument(
        "--change", type=float, default=0.5, help="how much a repainted key changes, 0-1"
    )
    sub.add_argument(
        "--heal", type=float, default=0.3, help="the same for the frames in between; 0 for none"
    )
    sub.add_argument(
        "--likeness", type=float, default=0.75, help="how hard the standing painting steers it, 0-1"
    )
    sub.add_argument("--look", default=LOOK, help="the style of everything, in words")
    sub.add_argument("--flat", dest="flats", nargs="*", default=FLATS, help="flat pictures to hang")
    sub.add_argument("--wall", default=WALL, help="what they hang on")
    sub.add_argument(
        "--source", type=Path, metavar="FOLDER", help="use the painting of this earlier result"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sprite-bench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="say whether ComfyUI and its models are in place")
    board = commands.add_parser("dashboard", help="serve a page of every model, with a queue")
    board.add_argument("--port", type=int, default=8020)
    board.add_argument(
        "--public-port", type=int, default=0, help="the gateway's port, kept awake while jobs run"
    )
    guide = commands.add_parser("guide", help="write the guide sheet and a prompt for a chat model")
    run = commands.add_parser("run", help="paint, correct, finish and compare")
    animate = commands.add_parser("animate", help="paint once, export every animation")
    painterly = commands.add_parser(
        "painterly", help="try one movement large and in full colour, carried and repainted"
    )
    for sub in (guide, run, animate, painterly):
        sub.add_argument("--template", choices=sorted(TEMPLATES), default="humanoid")
        sub.add_argument("--subject", default=DEFAULT_SUBJECT, help="what to paint, in words")
        sub.add_argument("--out", type=Path, help="output folder; default runs/<time>")
    for sub in (guide, run):
        sub.add_argument("--pose", default="stand")
    for sub in (run, animate, painterly):
        _add_painting(sub)
    run.add_argument(
        "--painters", type=painter_list, default=tuple(PAINTERS), help="comma list or all"
    )
    run.add_argument(
        "--corrections", type=correction_list, default=tuple(CORRECTIONS), help="comma list or all"
    )
    run.add_argument("--colors", type=int, default=32)
    _add_animate(animate)
    _add_painterly(painterly)
    add_hands(commands.add_parser("hands", help="first-person arms, weapons and spells"))
    motion = commands.add_parser("motion", help="turn words into a new movement, and preview it")
    motion.add_argument("--subject", required=True, help="the movement, in words")
    motion.add_argument("--save-as", required=True, help="its name, for --animations")
    motion.add_argument("--template", choices=sorted(TEMPLATES), default="humanoid")
    motion.add_argument(
        "--holding", choices=HOLDING, help="make it for first-person hands holding this, or none"
    )
    motion.add_argument("--height", type=int, default=96, help="standing height of the preview")
    motion.add_argument("--model", default=MODEL, help="which Claude writes it")
    motion.add_argument("--out", type=Path, help="preview folder; default runs/<time>")
    look = commands.add_parser("look", help="draw a bare body and its movements, unpainted")
    look.add_argument("--template", choices=sorted(TEMPLATES), default="humanoid")
    look.add_argument("--animations", type=animation_list, default=NAMES, help="comma list or all")
    look.add_argument("--out", type=Path, help="folder; default logs/look/<template>")
    return parser


def _check(settings: Settings) -> int:
    missing = missing_files(settings.comfyui_dir)
    for path in missing:
        print(f"missing: {settings.comfyui_dir / path}")
    if not missing:
        print(f"ComfyUI is ready in {settings.comfyui_dir}")
    return 1 if missing else 0


def _brief(args: argparse.Namespace) -> Brief:
    for path in [*args.imports, *([args.reference] if args.reference else [])]:
        if not path.is_file():
            raise ValueError(f"no such image: {path}")
    return Brief(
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


def _record(args: argparse.Namespace, folder: Path) -> None:
    settings = {k: v for k, v in vars(args).items() if k not in ("command", "out")}
    paints = args.command in ("run", "animate", "painterly")
    painting = {"checkpoint": Settings().checkpoint} if paints else {}
    write_record(folder, {"kind": args.command, **painting, **settings})


def _run(args: argparse.Namespace, folder: Path) -> int:
    brief = _brief(args)
    options = Options(
        template=args.template,
        pose=args.pose,
        painters=args.painters,
        corrections=args.corrections,
        height=args.height,
        colors=args.colors,
    )
    _record(args, folder)
    results = run_bench(options, brief, folder, Comfy(Settings()))
    for r in results:
        detail = r.note or f"mismatch {r.disagreement}, {r.seconds} s"
        print(f"{r.status:8}{r.painter:16}{r.correction:17}{detail}")
    print(f"open {(folder / 'index.html').resolve()}")
    return 1 if any(r.status == "failed" for r in results) else 0


def _take_over(args: argparse.Namespace) -> None:
    """With `--source`, say of the painting what its own record says."""
    record = read_record(args.source)
    for name in PAINTING:
        if name in record:
            setattr(args, name, record[name])
    if args.template not in TEMPLATES:
        raise ValueError(f"{args.source} was painted on an unknown body, {args.template!r}")


def _motion(args: argparse.Namespace, folder: Path) -> int:
    if args.holding:
        return view_motion(args, folder)
    check_name(args.save_as)
    kind = TEMPLATES[args.template].kind
    print("writing ...", flush=True)
    path = save_gesture(compose(args.subject, kind, args.model), kind, args.save_as)
    _record(args, folder)
    plan = Plan(args.template, "flat", (args.save_as,), args.height)
    run_animate(plan, Brief(args.subject), folder, None)
    print(f"saved {path.resolve()}; preview {(folder / 'index.html').resolve()}")
    return 0


def _look(args: argparse.Namespace, folder: Path) -> int:
    del folder  # not a result, so it stays out of `runs/` and the dashboard
    out = args.out or Path("logs") / "look" / args.template
    for path in draw_body(args.template, args.animations, out):
        print(path.resolve())
    return 0


def _animate(args: argparse.Namespace, folder: Path) -> int:
    if args.source is not None:
        _take_over(args)
    plan = Plan(
        template=args.template,
        painter=args.painter,
        names=args.animations,
        height=args.height,
        colors=args.colors,
        sprite=args.name,
        wounds=args.wounds,
        wound_strength=args.wound_strength,
        blood=parse_color(args.blood),
        source=args.source,
    )
    brief = _brief(args)
    _record(args, folder)
    sprites = run_animate(plan, brief, folder, Comfy(Settings()))
    print(f"{len(sprites)} sprites; open {(folder / 'index.html').resolve()}")
    return 0


def _painterly(args: argparse.Namespace, folder: Path) -> int:
    if args.source is not None:
        _take_over(args)
    trial = Trial(
        template=args.template,
        painter=args.painter,
        animation=args.animation,
        angles=args.angles,
        height=args.height,
        tweens=args.tweens,
        change=args.change,
        heal=args.heal,
        likeness=args.likeness,
        look=args.look,
        flats=tuple(args.flats),
        wall=args.wall,
        source=args.source,
    )
    brief = _brief(args)
    _record(args, folder)
    for method, by_angle in run_painterly(trial, brief, folder, Comfy(Settings())).items():
        print(f"{method:10} paint drift by angle: {by_angle}")
    print(f"open {(folder / 'index.html').resolve()}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        return _check(Settings())
    if args.command == "dashboard":
        serve(Path.cwd(), args.port, args.public_port)
        return 0
    folder = args.out or Path("runs") / time.strftime("%Y%m%d-%H%M%S")
    try:
        if args.command == "guide":
            write_guides(make_views(args.template, args.pose), args.subject, folder)
            _record(args, folder)
            print(f"wrote {folder.resolve()}")
            return 0
        does = {
            "animate": _animate,
            "hands": hands_command,
            "look": _look,
            "motion": _motion,
            "painterly": _painterly,
            "run": _run,
        }
        return does[args.command](args, folder)
    except (ComfyError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
