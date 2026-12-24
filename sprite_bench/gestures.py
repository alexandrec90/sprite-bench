"""Custom animations: one JSON file of joint angles each, for one kind of body.

Those in `sprite_bench/movements/` ship with the project. Those in `runs/motions/` were
written from a prompt here; moving one across makes it permanent. No image model is
involved: a gesture only says how to move, and any painted creature with that body can do it.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path

from sprite_bench.joints import read_gesture
from sprite_bench.keys import Animation
from sprite_bench.motion import NAMES, animations
from sprite_bench.templates import TEMPLATES, Template

SHIPPED = Path(__file__).with_name("movements")
CUSTOM = Path("runs") / "motions"
NAME = re.compile(r"[a-z][a-z0-9-]{0,23}")


def check_name(name: str) -> str:
    """The name if a new gesture may have it."""
    if not NAME.fullmatch(name):
        raise ValueError(
            "a movement's name is 1 to 24 small letters, digits or dashes, letter first"
        )
    taken = {path.stem for path in SHIPPED.glob("*/*.json")}
    if name in NAMES or name in taken:
        raise ValueError(f"{name} already exists; choose another name")
    return name


def gesture_files(kind: str, custom: Path = CUSTOM) -> dict[str, Path]:
    """Every gesture this kind of body knows, by name. Shipped ones win."""
    found = [*sorted((custom / kind).glob("*.json")), *sorted((SHIPPED / kind).glob("*.json"))]
    return {path.stem: path for path in found if path.stem not in NAMES}


def gestures_by_template(custom: Path = CUSTOM) -> dict[str, list[str]]:
    kinds = {t.kind: sorted(gesture_files(t.kind, custom)) for t in TEMPLATES.values()}
    return {name: kinds[t.kind] for name, t in TEMPLATES.items()}


def find_animations(
    template: Template, names: Iterable[str], custom: Path = CUSTOM
) -> dict[str, Animation]:
    """The named animations, built in or gestures, in that order."""
    known, files = animations(template), gesture_files(template.kind, custom)
    found = {}
    for name in names:
        if name in known:
            found[name] = known[name]
        elif name in files:
            try:
                data = json.loads(files[name].read_text(encoding="utf-8"))
                found[name] = read_gesture(data, template.kind)
            except ValueError as error:
                raise ValueError(f"{files[name]}: {error}") from error
        else:
            offered = ", ".join([*known, *files])
            raise ValueError(f"a {template.name} has no animation {name!r}; it has {offered}")
    return found


def save_gesture(data: dict, kind: str, name: str, custom: Path = CUSTOM) -> Path:
    """Keep a gesture for reuse, replacing an earlier attempt of that name."""
    read_gesture(data, kind)
    path = custom / kind / f"{check_name(name)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path
