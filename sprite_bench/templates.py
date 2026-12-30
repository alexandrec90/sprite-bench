"""Creature templates built only from ellipsoids and tapered elliptic limbs.

Axes: x is the character's left, y is up, z is the direction it faces. Units are
arbitrary (a standing humanoid is about 1.8 tall); the camera scales to fit.

Five are written here. The files in `bodies/` add more: either a two-legged body with other
proportions, or a whole rig of its own.
"""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from sprite_bench.gait import BIPED_ATTACK, STAND, biped_walk, numbered, quadruped_walk
from sprite_bench.rig import Rig, place, read_rig

BODIES = Path(__file__).with_name("bodies")
# Canvas of one painted angle. Five lie side by side, near the size SDXL was trained on.
CELLS = {"tall": (320, 640), "even": (384, 512), "wide": (512, 384)}
LIMB_STEPS = 48
Point = tuple[float, float, float]
X: Point = (1.0, 0.0, 0.0)


@dataclass(frozen=True)
class Limb:
    """A tapered elliptic tube from `a` to `b`; `a == b` makes a single ellipsoid.

    Radii are (sideways, front-to-back) at each end. `length` is the radius along the
    axis, used for a single ellipsoid only. `side` is which way "sideways" points, at each
    end when it differs, so that the surface turns and twists with the body.
    """

    part: str
    a: Point
    b: Point
    ra: tuple[float, float]
    rb: tuple[float, float]
    length: float = 0.0
    side: Point = X
    side_b: Point | None = None
    up: Point = (0.0, 1.0, 0.0)  # a single ellipsoid's long axis
    steps: int = LIMB_STEPS  # how many ellipsoids make up a tube


@dataclass(frozen=True)
class Ellipsoid:
    part: str
    center: np.ndarray
    # Columns are the unit axes; radii are along them.
    axes: np.ndarray
    radii: np.ndarray
    kind: str = "ball"  # or a "box", or a "rod" along its second axis, of the same extent


@dataclass(frozen=True)
class Build:
    """Body proportions of a two-legged template."""

    lean: float = 0.0
    shoulder: float = 0.23
    chest: tuple[float, float] = (0.21, 0.13)
    waist: tuple[float, float] = (0.14, 0.10)
    arm: float = 0.062
    leg: float = 0.09
    arm_length: float = 0.31
    head: float = 0.12
    leg_length: float = 0.44  # the thigh; the shin is a little shorter
    torso: float = 0.36  # hips to chest

    @property
    def shin_length(self) -> float:
        return self.leg_length * 21 / 22


# What a body file may change in a `Build`, and how far.
PROPORTIONS: dict[str, tuple[float, float]] = {
    "lean": (-10, 45),
    "shoulder": (0.1, 0.5),
    "chest": (0.06, 0.5),
    "waist": (0.05, 0.5),
    "arm": (0.03, 0.2),
    "leg": (0.04, 0.25),
    "arm_length": (0.12, 0.6),
    "head": (0.06, 0.3),
    "leg_length": (0.12, 0.8),
    "torso": (0.15, 0.7),
}


@dataclass(frozen=True)
class Template:
    """One with a `rig` is a kind of its own, and its file holds its `moves` as well."""

    name: str
    cell: tuple[int, int]
    poses: dict[str, dict[str, float]]
    build: Build = field(default_factory=Build)
    kind: str = "biped"
    rig: Rig | None = None
    moves: dict[str, Any] = field(default_factory=dict)


def _biped_poses(weight: float = 1.0) -> dict[str, dict[str, float]]:
    return {
        "stand": STAND,
        **numbered("walk", biped_walk(weight)),
        **numbered("attack", BIPED_ATTACK),
    }


TEMPLATES: dict[str, Template] = {
    "humanoid": Template("humanoid", (320, 640), _biped_poses()),
    "hunched": Template(
        "hunched",
        (384, 512),
        _biped_poses(1.3),
        Build(lean=28, shoulder=0.27, chest=(0.25, 0.17), arm=0.07, arm_length=0.37, head=0.13),
    ),
    "brute": Template(
        "brute",
        (384, 512),
        _biped_poses(1.7),
        Build(
            shoulder=0.36,
            chest=(0.34, 0.24),
            waist=(0.27, 0.22),
            arm=0.11,
            leg=0.13,
            head=0.13,
        ),
    ),
    "quadruped": Template(
        "quadruped",
        (384, 512),
        {"stand": {}, **numbered("walk", quadruped_walk())},
        kind="quadruped",
    ),
    "floater": Template("floater", (384, 512), {"stand": {}}, kind="floater"),
}


def _swing(pitch: float, spread: float, side: float) -> np.ndarray:
    """Unit direction of a limb that hangs straight down at zero pitch and spread."""
    p, s = np.radians([pitch, spread])
    return np.array([side * np.sin(s), -np.cos(p) * np.cos(s), np.sin(p) * np.cos(s)])


def _yaw(degrees: float) -> np.ndarray:
    """Turn about the vertical; positive brings the left side forward."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _roll(degrees: float) -> np.ndarray:
    """Tip sideways; positive raises the left side."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _pitch(degrees: float) -> np.ndarray:
    """Tip forward."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _point(v: np.ndarray) -> Point:
    return float(v[0]), float(v[1]), float(v[2])


def _tube(part: str, a: np.ndarray, b: np.ndarray, ra: float, rb: float, side: Point = X) -> Limb:
    return Limb(part, _point(a), _point(b), (ra, ra), (rb, rb), side=side)


def _ball(
    part: str, at: np.ndarray, rx: float, ry: float, rz: float, turn: np.ndarray | None = None
) -> Limb:
    turn = np.eye(3) if turn is None else turn
    side, up = _point(turn[:, 0]), _point(turn[:, 1])
    return Limb(part, _point(at), _point(at), (rx, rz), (rx, rz), ry, side, up=up)


def _arm(build: Build, pose: dict[str, float], name: str, root: np.ndarray) -> list[Limb]:
    """`root` is where the shoulder leaves the chest."""
    side = 1.0 if name == "l" else -1.0
    turn = _yaw(pose.get("twist", 0))
    across = turn @ _roll(pose.get("bend", 0)) @ np.array([side * build.shoulder, 0, 0])
    shoulder = root + across
    pitch = pose.get(f"arm_{name}", 0)
    spread = pose.get(f"arm_spread_{name}", pose.get("arm_spread", 0))
    elbow = shoulder + turn @ _swing(pitch, spread, side) * build.arm_length
    bent = pitch + pose.get(f"elbow_{name}", 0)
    out = pose.get(f"forearm_{name}", 0)
    wrist = elbow + turn @ _swing(bent, spread / 2 + out, side) * build.arm_length
    hand = wrist + turn @ _swing(bent, out, side) * 0.06
    x = _point(turn[:, 0])
    return [
        _tube(f"shoulder_{name}", root, shoulder, 0.1, build.arm * 1.25, x),
        _tube(f"upper_arm_{name}", shoulder, elbow, build.arm * 1.25, build.arm, x),
        _tube(f"forearm_{name}", elbow, wrist, build.arm, build.arm * 0.7, x),
        _ball(f"hand_{name}", hand, build.arm * 0.8, build.arm * 1.2, build.arm, turn),
    ]


def _leg(build: Build, pose: dict[str, float], name: str, hip: np.ndarray) -> list[Limb]:
    side = 1.0 if name == "l" else -1.0
    # Swaying tips both legs the same way, so that the hips move over the planted foot.
    tip = -side * pose.get("sway", 0)
    pitch = pose.get(f"hip_{name}", 0)
    knee = hip + _swing(pitch, pose.get("leg_spread", 0) + tip, side) * build.leg_length
    ankle = knee + _swing(pitch - pose.get(f"knee_{name}", 0), tip, side) * build.shin_length
    toe = ankle + _pitch(-pose.get(f"foot_{name}", 0)) @ np.array([side * 0.03, -0.03, 0.14])
    return [
        _tube(f"thigh_{name}", hip, knee, build.leg, build.leg * 0.72),
        _tube(f"shin_{name}", knee, ankle, build.leg * 0.72, build.leg * 0.5),
        _tube(f"foot_{name}", ankle, toe, build.leg * 0.55, build.leg * 0.45),
    ]


def _biped(build: Build, pose: dict[str, float]) -> list[Limb]:
    lean, bend, twist = (pose.get(k, 0) for k in ("lean", "bend", "twist"))
    leg = build.leg_length + build.shin_length
    hips = np.array([leg * np.sin(np.radians(pose.get("sway", 0))), 0, pose.get("shift", 0)])
    # The back curves: its upper part leans further than its lower part.
    low = _roll(bend / 2) @ _pitch(build.lean + lean * 0.75) @ np.array([0, 1.0, 0])
    high = _roll(bend) @ _pitch(build.lean + lean * 1.3) @ np.array([0, 1.0, 0])
    chest = hips + low * build.torso
    neck = chest + high * 0.2
    pelvis = _yaw(pose.get("hip_turn", 0)) @ _roll(pose.get("hip_tilt", 0))
    ribs = _yaw(twist) @ _roll(bend)
    # The head keeps looking ahead while the chest turns under it.
    face = _yaw(twist * 0.2 + pose.get("look", 0)) @ _pitch(pose.get("nod", 0))
    # A big head sits higher, or it would sink into the chest.
    head = neck + face @ np.array([0.0, max(0.13, build.head), 0.03 + 0.10 * high[2]])
    hip_side, rib_side = _point(pelvis[:, 0]), _point(ribs[:, 0])
    torso = [
        Limb(
            "torso",
            _point(hips),
            _point(chest),
            build.waist,
            build.chest,
            side=hip_side,
            side_b=rib_side,
        ),
        Limb("torso", _point(chest), _point(neck), build.chest, (0.08, 0.08), side=rib_side),
        _ball("head", head, build.head * 0.88, build.head * 1.15, build.head, face),
    ]
    limbs = torso
    for name, side in (("l", 1.0), ("r", -1.0)):
        limbs += _arm(build, pose, name, chest + high * 0.1)
        socket = np.array([side * build.waist[0] * 0.62, -0.05, 0])
        limbs += _leg(build, pose, name, hips + pelvis @ socket)
    return limbs


def _quadruped(pose: dict[str, float]) -> list[Limb]:
    bob, spine = pose.get("bob", 0), pose.get("spine", 0)
    rear, front = np.array([0, 0.62 - bob, -0.36]), np.array([0, 0.68 + bob, 0.30])
    nod = _yaw(-spine) @ _pitch(pose.get("neck", 0))
    skull = front + nod @ np.array([0, 0.22, 0.26])
    muzzle = skull + nod @ np.array([0, -0.06, 0.18])
    wag = _yaw(pose.get("tail", 0)) @ np.array([0, -0.10, -0.36])
    tilt = pose.get("hip_tilt", 0)
    hind, fore = _yaw(spine) @ _roll(tilt), _yaw(-spine) @ _roll(-tilt)
    face = _point(nod[:, 0])
    limbs = [
        Limb(
            "torso",
            _point(rear),
            _point(front),
            (0.16, 0.17),
            (0.20, 0.23),
            side=_point(hind[:, 0]),
            side_b=_point(fore[:, 0]),
        ),
        _tube("neck", front, skull, 0.15, 0.10, face),
        _ball("head", skull, 0.12, 0.12, 0.14, nod),
        _tube("head", skull, muzzle, 0.09, 0.06, face),
        _tube("tail", rear, rear + wag, 0.06, 0.02),
    ]
    stride = pose.get("stride", 0)
    for end, base, turn in (("front", front, fore), ("rear", rear, hind)):
        for name, side in (("l", 1.0), ("r", -1.0)):
            swing = stride * side * (1 if end == "front" else -1)
            pitch = pose.get(f"{end}_{name}", swing)
            hip = base + turn @ np.array([side * 0.14, -0.08, 0])
            knee = hip + _swing(pitch, 0, side) * 0.27
            foot = knee + _swing(pitch - pose.get(f"{end}_{name}_knee", 8), 0, side) * 0.27
            limbs += [
                _tube(f"{end}_thigh_{name}", hip, knee, 0.09, 0.06),
                _tube(f"{end}_shin_{name}", knee, foot, 0.06, 0.045),
                _ball(f"{end}_foot_{name}", foot + np.array([0, 0, 0.03]), 0.06, 0.04, 0.09),
            ]
    return limbs


def _floater(pose: dict[str, float]) -> list[Limb]:
    """`jaw` opens the mouth, from 0 to 1."""
    middle, jaw = np.array([0, 0.6, 0]), pose.get("jaw", 0)
    limbs = [
        _ball("body", middle, 0.45, 0.45, 0.45),
        _ball("eye", middle + np.array([0, 0.14, 0.38]), 0.13, 0.13, 0.11),
        _ball("jaw", middle + np.array([0, -0.2 - 0.14 * jaw, 0.3 + 0.03 * jaw]), 0.24, 0.1, 0.18),
    ]
    for name, side in (("l", 1.0), ("r", -1.0)):
        base = middle + np.array([side * 0.26, 0.34, 0])
        limbs.append(
            _tube(f"horn_{name}", base, base + np.array([side * 0.12, 0.2, 0]), 0.06, 0.02)
        )
    return limbs


def _rigged(rig: Rig, pose: dict[str, float]) -> list[Limb]:
    limbs = []
    for placed in place(rig, pose):
        part = placed.part
        if part.size is not None:
            limbs.append(_ball(part.name, placed.a, *part.size, placed.turn))
            continue
        # Chosen standing and then turned with the part, so that its paint never slips round.
        along = (part.b - part.a) / np.linalg.norm(part.b - part.a)
        side = np.array([1.0, 0, 0] if abs(along[0]) < 0.8 else [0, 0, 1.0])
        limbs.append(_tube(part.name, placed.a, placed.b, *part.radius, _point(placed.turn @ side)))
    return limbs


def build_limbs(template: Template, pose: str) -> list[Limb]:
    if pose not in template.poses:
        raise ValueError(
            f"template {template.name!r} has no pose {pose!r}; it has {sorted(template.poses)}"
        )
    return pose_limbs(template, template.poses[pose])


def pose_limbs(template: Template, angles: dict[str, float]) -> list[Limb]:
    """The same limbs in the same order whatever the pose, so paint can follow them."""
    if template.rig is not None:
        return _rigged(template.rig, angles)
    if template.kind == "quadruped":
        return _quadruped(angles)
    if template.kind == "floater":
        return _floater(angles)
    return _biped(template.build, angles)


def _frame(axis: np.ndarray, sideways: np.ndarray) -> np.ndarray:
    """Columns: sideways, along the limb, front-to-back."""
    hint = sideways if abs(axis @ sideways) < 0.9 else np.array([0, 0, 1.0])
    side = hint - axis * (hint @ axis)
    side /= np.linalg.norm(side)
    return np.stack([side, axis, np.cross(side, axis)], axis=1)


def break_up(limbs: list[Limb]) -> list[Ellipsoid]:
    """Break each tube into overlapping ellipsoids."""
    out: list[Ellipsoid] = []
    for limb in limbs:
        a, b = np.array(limb.a, float), np.array(limb.b, float)
        side = np.array(limb.side, float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            radii = np.array([limb.ra[0], limb.length or limb.ra[0], limb.ra[1]])
            out.append(Ellipsoid(limb.part, a, _frame(np.array(limb.up, float), side), radii))
            continue
        side_b = side if limb.side_b is None else np.array(limb.side_b, float)
        for t in np.linspace(0, 1, limb.steps):
            axes = _frame((b - a) / length, side * (1 - t) + side_b * t)
            rx, rz = np.array(limb.ra) * (1 - t) + np.array(limb.rb) * t
            out.append(Ellipsoid(limb.part, a + (b - a) * t, axes, np.array([rx, min(rx, rz), rz])))
    return out


def to_ellipsoids(limbs: list[Limb]) -> list[Ellipsoid]:
    """The limbs as ellipsoids, standing on y = 0."""
    out = break_up(limbs)
    ground = min(e.center[1] - half_extent(e)[1] for e in out)
    drop = np.array([0, ground, 0])
    return [replace(e, center=e.center - drop) for e in out]


def half_extent(e: Ellipsoid) -> np.ndarray:
    """Half the size of the shape's axis-aligned bounding box."""
    reach = np.abs(e.axes * e.radii)
    if e.kind == "box":
        return reach.sum(axis=1)
    if e.kind == "rod":
        return reach[:, 1] + np.hypot(reach[:, 0], reach[:, 2])
    return np.sqrt((reach**2).sum(axis=1))


# --- bodies from files


def _within(where: str, value: Any, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise ValueError(f"{where} must be a number from {low} to {high}, not {value!r}")
    return float(value)


def _proportions(like: Build, changes: dict[str, Any]) -> Build:
    new: dict[str, Any] = {}
    for name, value in changes.items():
        if name not in PROPORTIONS:
            raise ValueError(f"no proportion {name!r}; there are {', '.join(PROPORTIONS)}")
        if name not in ("chest", "waist"):
            new[name] = _within(name, value, *PROPORTIONS[name])
        elif isinstance(value, list) and len(value) == 2:
            new[name] = tuple(_within(name, v, *PROPORTIONS[name]) for v in value)
        else:
            raise ValueError(f"{name} must be two numbers: half its width, half its depth")
    return replace(like, **new)


def read_body(name: str, data: Any) -> Template:
    """A template from a file: `like` and `build`, or a rig and its `animations`."""
    if not isinstance(data, dict):
        raise ValueError("a body is an object")
    likeness = "like" in data
    allowed = ("like", "build", "weight") if likeness else ("parts", "joints", "animations")
    unknown = [k for k in data if k not in (*allowed, "about", "cell")]
    if unknown:
        raise ValueError(f"a body has no use for {', '.join(unknown)}")
    cell = data.get("cell", "even")
    if cell not in CELLS:
        raise ValueError(f"cell must be one of {', '.join(CELLS)}")
    if not likeness:
        rig, moves = read_rig(data), data.get("animations")
        if not isinstance(moves, dict):
            raise ValueError("a body with its own parts needs `animations`")
        return Template(name, CELLS[cell], {"stand": {}}, kind=name, rig=rig, moves=moves)
    like = TEMPLATES.get(data["like"])
    if like is None or like.kind != "biped":
        raise ValueError(f"like must be a two-legged body, not {data['like']!r}")
    weight = _within("weight", data.get("weight", 1.0), 0.3, 2.5)
    build = _proportions(like.build, data.get("build", {}))
    return Template(name, CELLS[cell], _biped_poses(weight), build)


def read_bodies(folder: Path) -> dict[str, Template]:
    found = {}
    for path in sorted(folder.glob("*.json")):
        try:
            if path.stem in TEMPLATES:
                raise ValueError("a body of that name is built in")
            found[path.stem] = read_body(path.stem, json.loads(path.read_text(encoding="utf-8")))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    return found


TEMPLATES.update(read_bodies(BODIES))
