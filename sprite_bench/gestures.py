"""Custom animations: one JSON file of joint angles each, for one kind of body.

Those in `sprite_bench/movements/` ship with the project. Those in `runs/motions/` were
written from a prompt here; moving one across makes it permanent. No image model is
involved: a gesture only says how to move, and any painted creature with that body can do it.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from sprite_bench.gait import STAND
from sprite_bench.motion import NAMES, Animation, Key, animations
from sprite_bench.templates import TEMPLATES, Template

SHIPPED = Path(__file__).with_name("movements")
CUSTOM = Path("runs") / "motions"
NAME = re.compile(r"[a-z][a-z0-9-]{0,23}")
MAX_KEYS = 16
HOLD = (40, 2000)

# joint: (lowest, highest, what a positive value does). Degrees unless it says otherwise.
Joints = dict[str, tuple[float, float, str]]


def _both(joints: Joints) -> Joints:
    """Each joint once for the left side and once for the right."""
    return {f"{name}_{side}": rule for name, rule in joints.items() for side in "lr"}


JOINTS: dict[str, Joints] = {
    "biped": {
        "lean": (-35, 60, "bends the back forward"),
        "bend": (-30, 30, "bends the chest over to its right"),
        "twist": (-60, 60, "turns the chest to its right"),
        "nod": (-40, 45, "tips the head down"),
        "look": (-70, 70, "turns the head to its right"),
        "sway": (-15, 15, "moves the hips to its left over the feet"),
        "shift": (-0.2, 0.2, "moves the hips forward, in units (it stands 1.8 tall)"),
        "hip_turn": (-40, 40, "turns the hips to its right"),
        "hip_tilt": (-20, 20, "raises the left hip"),
        "leg_spread": (0, 40, "moves both feet apart"),
        **_both(
            {
                "arm": (
                    -70,
                    180,
                    "swings the upper arm forward and up: 0 hangs, 90 forward, 180 up",
                ),
                "arm_spread": (
                    -30,
                    170,
                    "lifts the upper arm out sideways: 90 level, 170 overhead",
                ),
                "elbow": (0, 150, "bends the elbow, bringing the forearm forward and up"),
                "forearm": (-90, 90, "swings the forearm outwards; negative crosses the body"),
                "hip": (-45, 110, "raises the thigh forward"),
                "knee": (0, 140, "bends the knee, bringing the shin back"),
                "foot": (-60, 40, "raises the toes"),
            }
        ),
    },
    "quadruped": {
        "neck": (-45, 45, "tips the head down"),
        "tail": (-75, 75, "swings the tail to its left"),
        "spine": (-25, 25, "curves the body sideways"),
        "hip_tilt": (-15, 15, "raises the left hip and right shoulder"),
        "bob": (-0.1, 0.1, "raises the chest and lowers the rear, in units"),
        **_both(
            {
                "front": (-60, 100, "swings the front leg forward"),
                "rear": (-60, 80, "swings the rear leg forward"),
            }
        ),
        **{
            f"{end}_{side}_knee": (0, 130, f"bends the {end} knee, bringing the foot back")
            for end in ("front", "rear")
            for side in "lr"
        },
    },
    "floater": {"jaw": (0, 1, "opens the mouth, from 0 shut to 1 wide")},
}

BODY: Joints = {
    "turn": (-360, 360, "spins the whole creature on the spot, to its right"),
    "tilt": (-90, 90, "tips the whole creature forward"),
    "roll": (-90, 90, "tips the whole creature over to its left"),
    "lift": (0, 0.6, "raises it off the ground, in units (a person stands 1.8 tall)"),
}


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


def _number(where: str, value: object, low: float, high: float) -> float:
    # `not low <= value` rather than `value < low`, so that NaN is refused too.
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise ValueError(f"{where} must be a number from {low} to {high}, not {value!r}")
    return float(value)


def _key(where: str, row: object, kind: str) -> Key:
    if not isinstance(row, dict) or not isinstance(row.get("pose", {}), dict):
        raise ValueError(f"{where} is not a pose")
    joints, pose = JOINTS[kind], row.get("pose", {})
    unknown = [n for n in pose if n not in joints]
    unknown += [n for n in row if n not in (*BODY, "pose", "hold")]
    if unknown:
        raise ValueError(f"{where}: a {kind} has no {', '.join(unknown)}")
    angles = {n: _number(f"{where}, {n}", v, *joints[n][:2]) for n, v in pose.items()}
    # `Any`: spread into `Key`, a dict of floats would claim to set its bool field too.
    body: dict[str, Any] = {n: _number(f"{where}, {n}", row.get(n, 0), *BODY[n][:2]) for n in BODY}
    hold = int(_number(f"{where}, hold", row.get("hold", 150), *HOLD))
    # Joints left out rest as they do when it stands.
    rest = STAND if kind == "biped" else {}
    return Key({**rest, **angles}, hold=hold, **body)


def read_gesture(data: object, kind: str) -> Animation:
    """Check every joint of a gesture against what the body can do."""
    keys = data.get("keys") if isinstance(data, dict) else None
    if not isinstance(data, dict) or not isinstance(keys, list) or not 1 <= len(keys) <= MAX_KEYS:
        raise ValueError(f"a movement needs 1 to {MAX_KEYS} poses in `keys`")
    poses = tuple(_key(f"pose {i}", row, kind) for i, row in enumerate(keys, start=1))
    return Animation(poses, loop=data.get("loop") is True)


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
