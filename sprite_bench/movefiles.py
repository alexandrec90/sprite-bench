"""First-person movements by name: the built-in ones, and those written from a prompt, which
are kept as JSON in `runs/motions/view/<what is held>/`."""

import json
from pathlib import Path

from sprite_bench.gestures import CUSTOM, NAME
from sprite_bench.grasp import joints_of
from sprite_bench.joints import HOLD, read_number
from sprite_bench.playback import Move, Step
from sprite_bench.viewmoves import built_in
from sprite_bench.weapons import WEAPONS, Weapon

BARE = "none"
HOLDING = (BARE, *WEAPONS)
FOLDER = "view"
MAX_STEPS = 16
MAX_FRAMES = 8


def held_weapon(name: str) -> Weapon | None:
    if name not in HOLDING:
        raise ValueError(f"nothing called {name!r} to hold; there are {', '.join(HOLDING)}")
    return WEAPONS.get(name)


def _read_step(number: int, row: object, weapon: Weapon | None) -> Step:
    pose = row.get("pose", {}) if isinstance(row, dict) else None
    if not isinstance(row, dict) or not isinstance(pose, dict):
        raise ValueError(f"pose {number} is not a pose")
    joints = joints_of(weapon)
    unknown = [n for n in pose if n not in joints]
    unknown += [n for n in row if n not in ("pose", "hold", "frames")]
    if unknown:
        raise ValueError(f"pose {number}: these hands have no {', '.join(unknown)}")
    return Step(
        {n: read_number(f"pose {number}, {n}", v, *joints[n][:2]) for n, v in pose.items()},
        int(read_number(f"pose {number}, frames", row.get("frames", 1), 1, MAX_FRAMES)),
        int(read_number(f"pose {number}, hold", row.get("hold", 60), *HOLD)),
    )


def read_move(data: object, weapon: Weapon | None) -> Move:
    """Check a movement from a file or from Claude against what these hands can do."""
    keys = data.get("keys") if isinstance(data, dict) else None
    if not isinstance(data, dict) or not isinstance(keys, list) or not 1 <= len(keys) <= MAX_STEPS:
        raise ValueError(f"a movement needs 1 to {MAX_STEPS} poses in `keys`")
    steps = tuple(_read_step(i, row, weapon) for i, row in enumerate(keys, start=1))
    return Move(steps, loop=data.get("loop") is True)


def check_move_name(name: str, holding: str) -> str:
    if not NAME.fullmatch(name):
        raise ValueError(
            "a movement's name is 1 to 24 small letters, digits or dashes, letter first"
        )
    if name in built_in(held_weapon(holding)):
        raise ValueError(f"{name} already exists; choose another name")
    return name


def save_move(data: dict, holding: str, name: str, custom: Path = CUSTOM) -> Path:
    """Keep a movement for these hands, replacing an earlier attempt of that name."""
    read_move(data, held_weapon(holding))
    path = custom / FOLDER / holding / f"{check_move_name(name, holding)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def find_moves(holding: str, names: tuple[str, ...] = (), custom: Path = CUSTOM) -> dict[str, Move]:
    """The named movements in that order; every built-in one when none is named."""
    weapon = held_weapon(holding)
    known = built_in(weapon)
    files = {p.stem: p for p in sorted((custom / FOLDER / holding).glob("*.json"))}
    found = {}
    for name in names or known:
        if name in known:
            found[name] = known[name]
        elif name in files:
            try:
                found[name] = read_move(json.loads(files[name].read_text(encoding="utf-8")), weapon)
            except ValueError as error:
                raise ValueError(f"{files[name]}: {error}") from error
        else:
            offered = ", ".join([*known, *files])
            raise ValueError(f"holding {holding}, there is no {name!r}; there are {offered}")
    return found
