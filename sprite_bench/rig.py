"""A body described as data: parts hanging from one another, and the joints that move them.

Every place is where it is on the standing body, in the axes of `templates`: x is the
creature's left, y up, z forward. A part marked `mirror` is written for the left side only.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import least_squares

SIDES = (("_l", 1.0), ("_r", -1.0))
MAX_PARTS = 60
FARTHEST = 5.0  # units; a person stands 1.8 tall
# Blood and bursting start from one of these.
CORE = ("torso", "body")
STRIDE_STEPS = 8


@dataclass(frozen=True)
class Part:
    """A tube from `a` to `b`, or a ball of radii `size` at `a`. It turns about `pivot`."""

    name: str
    parent: str
    pivot: np.ndarray
    a: np.ndarray
    b: np.ndarray
    radius: tuple[float, float] = (0.0, 0.0)
    size: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Joint:
    """Turns a part about `axis` by degrees, or slides it along `move` by units of it."""

    part: str
    axis: np.ndarray | None
    move: np.ndarray | None
    low: float
    high: float
    does: str


@dataclass(frozen=True)
class Rig:
    about: str  # its shape in words, never its looks
    parts: tuple[Part, ...]
    joints: dict[str, Joint]


@dataclass(frozen=True)
class Placed:
    part: Part
    a: np.ndarray
    b: np.ndarray
    turn: np.ndarray


def about_axis(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by `angle` radians about any unit axis."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def place(rig: Rig, pose: dict[str, float]) -> list[Placed]:
    """Every part where the pose puts it, in the rig's own order."""
    turns: dict[str, np.ndarray] = {}
    slides: dict[str, np.ndarray] = {}
    for name, joint in rig.joints.items():
        value = pose.get(name, 0)
        if not value:
            continue
        if joint.axis is not None:
            turn = about_axis(joint.axis, math.radians(value))
            turns[joint.part] = turns.get(joint.part, np.eye(3)) @ turn
        elif joint.move is not None:
            slides[joint.part] = slides.get(joint.part, np.zeros(3)) + joint.move * value
    # Where each part's pivot now is, where it was, and how the part has turned.
    done: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    out = []
    for part in rig.parts:
        slid = part.pivot + slides.get(part.name, np.zeros(3))
        own = turns.get(part.name, np.eye(3))
        if part.parent:
            now, was, turned = done[part.parent]
            pivot, turn = now + turned @ (slid - was), turned @ own
        else:
            pivot, turn = slid, own
        done[part.name] = pivot, part.pivot, turn
        a, b = (pivot + turn @ (end - part.pivot) for end in (part.a, part.b))
        out.append(Placed(part, a, b, turn))
    return out


# --- reading


def _numbers(where: str, value: Any, count: int, low: float, high: float) -> np.ndarray:
    good = isinstance(value, list) and len(value) == count
    # `low <= v <= high` is also what refuses NaN.
    if not good or not all(
        isinstance(v, int | float) and not isinstance(v, bool) and low <= v <= high for v in value
    ):
        raise ValueError(f"{where} must be {count} numbers from {low} to {high}, not {value!r}")
    return np.array(value, float)


def _known(where: str, row: Any, needed: tuple[str, ...], optional: tuple[str, ...]) -> dict:
    if not isinstance(row, dict):
        raise ValueError(f"{where} must be an object")
    missing = [k for k in needed if k not in row]
    extra = [k for k in row if k not in (*needed, *optional)]
    if missing or extra:
        said = [f"lacks {', '.join(missing)}"] if missing else []
        said += [f"has no use for {', '.join(extra)}"] if extra else []
        raise ValueError(f"{where} {' and '.join(said)}")
    return row


def _part(name: str, row: Any) -> Part:
    ball = isinstance(row, dict) and "size" in row
    shape = ("at", "size") if ball else ("from", "to", "radius")
    _known(f"part {name}", row, shape, ("parent", "mirror", "pivot"))

    def spot(key: str) -> np.ndarray:
        return _numbers(f"part {name}, {key}", row[key], 3, -FARTHEST, FARTHEST)

    a = spot("at" if ball else "from")
    b = a if ball else spot("to")
    if not ball and np.linalg.norm(b - a) < 0.01:
        raise ValueError(f"part {name} starts and ends at the same spot; give it `at` and `size`")
    pivot = spot("pivot") if "pivot" in row else a
    if not row.get("mirror") and any(abs(p[0]) > 1e-9 for p in (a, b, pivot)):
        # Views from the left are painted, and those from the right are their mirror image.
        raise ValueError(f"part {name} is off the middle (x is not 0), so it needs `mirror`")
    if ball:
        x, y, z = _numbers(f"part {name}, size", row["size"], 3, 0.005, FARTHEST)
        return Part(name, row.get("parent", ""), pivot, a, b, size=(x, y, z))
    start, end = _numbers(f"part {name}, radius", row["radius"], 2, 0.005, FARTHEST)
    return Part(name, row.get("parent", ""), pivot, a, b, (start, end))


def _read_parts(rows: Any) -> tuple[Part, ...]:
    if not isinstance(rows, dict) or not 1 <= len(rows) <= MAX_PARTS:
        raise ValueError(f"a body needs 1 to {MAX_PARTS} `parts`")
    parts: list[Part] = []
    mirrored: dict[str, bool] = {}
    for name, row in rows.items():
        part = _part(name, row)
        both = row.get("mirror") is True
        if part.parent and part.parent not in mirrored:
            raise ValueError(f"part {name} hangs from {part.parent!r}, which must come before it")
        if mirrored.get(part.parent) and not both:
            raise ValueError(f"part {name} hangs from one of a pair, so it needs `mirror`")
        mirrored[name] = both
        for end, side in SIDES if both else (("", 1.0),):
            flip = np.array([side, 1, 1])
            parent = part.parent + (end if mirrored.get(part.parent) else "")
            spots = (part.pivot * flip, part.a * flip, part.b * flip)
            parts.append(Part(name + end, parent, *spots, part.radius, part.size))
    if not any(p.name.startswith(CORE) for p in parts):
        raise ValueError(f"one part must be called {' or '.join(CORE)}: blood starts there")
    return tuple(parts)


def _read_joints(rows: Any, parts: tuple[Part, ...]) -> dict[str, Joint]:
    if not isinstance(rows, dict) or not rows:
        raise ValueError("a body needs `joints`")
    names = {p.name for p in parts}
    joints: dict[str, Joint] = {}
    for name, row in rows.items():
        where = f"joint {name}"
        way = "move" if isinstance(row, dict) and "move" in row else "turn"
        _known(where, row, ("part", way, "range", "does"), ())
        low, high = _numbers(f"{where}, range", row["range"], 2, -360, 360)
        if not low <= 0 <= high or low == high:
            raise ValueError(f"{where}, range must include 0, where the body stands")
        along = _numbers(f"{where}, {way}", row[way], 3, -FARTHEST, FARTHEST)
        length = float(np.linalg.norm(along))
        if length < 1e-6:
            raise ValueError(f"{where}, {way} points nowhere")
        pair = f"{row['part']}_l" in names
        if not pair and row["part"] not in names:
            raise ValueError(f"{where} moves {row['part']!r}, which is not a part")
        for end, side in SIDES if pair else (("", 1.0),):
            # A mirror image turns the other way about the axes that lie in the mirror.
            if way == "turn":
                axis, move = along / length * np.array([1, side, side]), None
            else:
                axis, move = None, along * np.array([side, 1, 1])
            joints[name + end] = Joint(row["part"] + end, axis, move, low, high, str(row["does"]))
    return joints


def read_rig(data: dict) -> Rig:
    """Check a body's `about`, `parts` and `joints`."""
    about = data.get("about")
    if not isinstance(about, str) or not about.strip():
        raise ValueError("a body needs `about`: its shape in a few words")
    parts = _read_parts(data.get("parts"))
    return Rig(about, parts, _read_joints(data.get("joints"), parts))


# --- walking


def _leg(rig: Rig, foot: str, joints: list[str]) -> Callable[[np.ndarray], dict[str, float]]:
    """How to bend one leg to bring the end of its `foot` to a point."""
    by_name = {p.name: p for p in rig.parts}
    missing = [n for n in joints if n not in rig.joints] + [n for n in [foot] if n not in by_name]
    if missing or not joints:
        raise ValueError(f"the walk names {', '.join(missing) or 'no joints'}, which is not there")
    chain = [by_name[foot]]
    while chain[0].parent:
        chain.insert(0, by_name[chain[0].parent])
    # Only the parts the foot hangs from, since this is worked out many times over.
    alone = Rig(rig.about, tuple(chain), {n: rig.joints[n] for n in joints})
    low, high = ([getattr(rig.joints[n], end) for n in joints] for end in ("low", "high"))

    def bent(point: np.ndarray) -> dict[str, float]:
        def miss(angles: np.ndarray) -> np.ndarray:
            return place(alone, dict(zip(joints, angles, strict=True)))[-1].b - point

        found = least_squares(miss, np.zeros(len(joints)), bounds=(low, high), x_scale=20)
        if np.linalg.norm(found.fun) > 0.02:
            raise ValueError(
                f"{foot} cannot reach {np.round(point, 2).tolist()} with {', '.join(joints)}; "
                "shorten the stride, or let the joints go further"
            )
        return {n: round(float(a), 2) for n, a in zip(joints, found.x, strict=True)}

    return bent


def stride_poses(rig: Rig, walk: Any) -> list[dict[str, float]]:
    """A walk worked out from the legs. A foot on the ground goes straight back at an even
    pace, so that it does not slide while the creature moves ahead."""
    _known("the walk", walk, ("stride", "legs"), ("sway",))
    (stride,) = _numbers("the walk's stride", [walk["stride"]], 1, 0.01, FARTHEST)
    sway = walk.get("sway", {})
    if not isinstance(walk["legs"], list) or not walk["legs"] or not isinstance(sway, dict):
        raise ValueError("the walk needs a list of `legs`, and `sway` as joint: amount")
    poses: list[dict[str, float]] = [{} for _ in range(STRIDE_STEPS)]
    for name, amount in sway.items():
        if name not in rig.joints:
            raise ValueError(f"the walk sways {name}, which is not a joint")
        for step, pose in enumerate(poses):
            pose[name] = amount * math.sin(math.tau * step / STRIDE_STEPS)
    for leg in walk["legs"]:
        _known("a walking leg", leg, ("foot", "joints", "height", "lands"), ())
        lands = _numbers("lands", leg["lands"], 2, 0, STRIDE_STEPS - 1)
        (height,) = _numbers("a leg's height", [leg["height"]], 1, 0, FARTHEST)
        for (end, _), first in zip(SIDES, lands, strict=True):
            foot = leg["foot"] + end
            bent = _leg(rig, foot, [name + end for name in leg["joints"]])
            rest = next(p.b for p in rig.parts if p.name == foot)
            for step, pose in enumerate(poses):
                at = ((step - first) % STRIDE_STEPS) / STRIDE_STEPS
                raised = max(0.0, 2 * at - 1)  # it is down for the first half
                along = raised - 0.5 if raised else 0.5 - 2 * at
                offset = [0, height * math.sin(math.pi * raised), stride * along]
                pose |= bent(rest + np.array(offset))
    return poses
