"""The `sprite-bench hands` command, and `motion --holding`: first-person arms and weapons."""

import argparse
from pathlib import Path

from sprite_bench.choreographer import MODEL
from sprite_bench.comfy import Comfy, Settings
from sprite_bench.firstperson import DEFAULT_ARM, HandsPlan, run_hands
from sprite_bench.gore import parse_color
from sprite_bench.library import write_record
from sprite_bench.movefiles import HOLDING, check_move_name, save_move
from sprite_bench.painters import ART, Brief
from sprite_bench.viewwords import compose_view

FREEDOM = 0.7  # less shows the 3D model through the paint, more loses the pose
HAND_PAINTERS = ("flat", "import", "sdxl-sheet", "sdxl-sheet-ref")


def screen_size(text: str) -> tuple[int, int]:
    width, _, height = text.partition("x")
    if not (width.isdecimal() and height.isdecimal()):
        raise argparse.ArgumentTypeError(f"not a size like 480x270: {text!r}")
    size = int(width), int(height)
    if not all(64 <= side <= 1920 for side in size):
        raise argparse.ArgumentTypeError("each side of the screen must be 64 to 1920 pixels")
    return size


def share(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = -1
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"not between 0 and 1: {text!r}")
    return value


def move_list(text: str) -> tuple[str, ...]:
    return () if text == "all" else tuple(dict.fromkeys(text.split(",")))


def add_hands(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--subject", default=DEFAULT_ARM, help="what the arm looks like, in words")
    sub.add_argument("--holding", choices=HOLDING, default="none")
    sub.add_argument("--weapon", default="", help="what the weapon looks like, in words")
    sub.add_argument(
        "--animations", type=move_list, default=(), help="comma list; default all built-in ones"
    )
    sub.add_argument("--painter", choices=HAND_PAINTERS, default="sdxl-sheet")
    sub.add_argument(
        "--freedom",
        type=share,
        help=f"how far SDXL paints each frame anew, 0 to 1; default {FREEDOM}, but 0, which "
        "shows the 3D model itself, for `flat`",
    )
    sub.add_argument("--style", default=ART, help="how those frames are painted, in words")
    sub.add_argument(
        "--style-from", type=Path, metavar="IMAGE", help="follow this painting's brushwork"
    )
    sub.add_argument("--reference", type=Path, help="concept image for sdxl-sheet-ref")
    sub.add_argument(
        "--import-arm", type=Path, nargs="+", default=[], metavar="FILE", help="for `import`"
    )
    sub.add_argument(
        "--import-weapon", type=Path, nargs="+", default=[], metavar="FILE", help="for `import`"
    )
    sub.add_argument("--arm-from", type=Path, metavar="FOLDER", help="reuse this result's arm")
    sub.add_argument(
        "--weapon-from", type=Path, metavar="FOLDER", help="reuse this result's weapon"
    )
    sub.add_argument("--screen", type=screen_size, default=(960, 540), help="such as 480x270")
    sub.add_argument("--glow", default="ff7a18", help="colour of magic, such as 4aa8ff")
    sub.add_argument("--colors", type=int, default=256)
    sub.add_argument("--name", default="HAND", help="start of every sprite file name")
    sub.add_argument("--seed", type=int, default=1)
    sub.add_argument("--steps", type=int, default=22)
    sub.add_argument("--control-strength", type=float, default=0.65)
    sub.add_argument("--control-end", type=float, default=0.7)
    sub.add_argument("--out", type=Path, help="output folder; default runs/<time>")


def _record(args: argparse.Namespace, folder: Path) -> None:
    settings = {k: v for k, v in vars(args).items() if k not in ("command", "out")}
    write_record(folder, {"kind": args.command, "checkpoint": Settings().checkpoint, **settings})


def hands_command(args: argparse.Namespace, folder: Path) -> int:
    images = [*args.import_arm, *args.import_weapon]
    images += [path for path in (args.reference, args.style_from) if path]
    for path in images:
        if not path.is_file():
            raise ValueError(f"no such image: {path}")
    if args.freedom is None:
        args.freedom = 0.0 if args.painter == "flat" else FREEDOM
    plan = HandsPlan(
        holding=args.holding,
        painter=args.painter,
        names=args.animations,
        screen=args.screen,
        colors=args.colors,
        sprite=args.name,
        looks=args.weapon,
        glow=parse_color(args.glow),
        arm_from=args.arm_from,
        weapon_from=args.weapon_from,
        weapon_imports=tuple(args.import_weapon),
        freedom=args.freedom,
        plate=args.style_from,
    )
    brief = Brief(
        args.subject,
        seed=args.seed,
        steps=args.steps,
        control_strength=args.control_strength,
        control_end=args.control_end,
        reference=args.reference,
        imports=tuple(args.import_arm),
        style=args.style,
    )
    _record(args, folder)
    sprites = run_hands(plan, brief, folder, Comfy(Settings()))
    print(f"{len(sprites)} sprites; open {(folder / 'index.html').resolve()}")
    return 0


def view_motion(args: argparse.Namespace, folder: Path) -> int:
    """Have Claude write a movement for these hands, keep it, and preview it unpainted."""
    check_move_name(args.save_as, args.holding)
    print("writing ...", flush=True)
    data = compose_view(args.subject, args.holding, args.model or MODEL)
    path = save_move(data, args.holding, args.save_as)
    _record(args, folder)
    plan = HandsPlan(args.holding, "flat", (args.save_as,))
    run_hands(plan, Brief(args.subject), folder, None)
    print(f"saved {path.resolve()}; preview {(folder / 'index.html').resolve()}")
    return 0
