"""Creature templates built only from ellipsoids and tapered elliptic limbs.

Axes: x is the character's left, y is up, z is the direction it faces. Units are
arbitrary (a standing humanoid is about 1.8 tall); the camera scales to fit.
"""

from dataclasses import dataclass, field

import numpy as np

LIMB_STEPS = 48


@dataclass(frozen=True)
class Limb:
    """A tapered elliptic tube from `a` to `b`; `a == b` makes a single ellipsoid.

    Radii are (sideways, front-to-back) at each end. `length` is the radius along the
    axis, used for a single ellipsoid only.
    """

    part: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    ra: tuple[float, float]
    rb: tuple[float, float]
    length: float = 0.0


@dataclass(frozen=True)
class Ellipsoid:
    part: str
    center: np.ndarray
    # Columns are the unit axes; radii are along them.
    axes: np.ndarray
    radii: np.ndarray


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


@dataclass(frozen=True)
class Template:
    name: str
    cell: tuple[int, int]
    poses: dict[str, dict[str, float]]
    build: Build = field(default_factory=Build)
    kind: str = "biped"


# Degrees. Pitch swings a limb forward; spread swings it away from the body.
_STAND: dict[str, float] = {"arm_spread": 14, "elbow_l": 18, "elbow_r": 18, "leg_spread": 7}
_WALK: dict[str, dict[str, float]] = {
    f"walk{i + 1}": {
        **_STAND,
        "hip_l": hip,
        "hip_r": -hip,
        "knee_l": knee_l,
        "knee_r": knee_r,
        "arm_l": -hip,
        "arm_r": hip,
    }
    for i, (hip, knee_l, knee_r) in enumerate([(28, 5, 25), (6, 5, 50), (-28, 25, 5), (-6, 50, 5)])
}
_BIPED_POSES: dict[str, dict[str, float]] = {
    "stand": _STAND,
    **_WALK,
    "attack1": {**_STAND, "arm_r": 165, "elbow_r": 35, "hip_l": 14, "hip_r": -12},
    "attack2": {**_STAND, "arm_r": 80, "elbow_r": 8, "hip_l": 22, "hip_r": -18, "lean": 14},
}

TEMPLATES: dict[str, Template] = {
    "humanoid": Template("humanoid", (320, 640), _BIPED_POSES),
    "hunched": Template(
        "hunched",
        (384, 512),
        _BIPED_POSES,
        Build(lean=28, shoulder=0.27, chest=(0.25, 0.17), arm=0.07, arm_length=0.37, head=0.13),
    ),
    "brute": Template(
        "brute",
        (384, 512),
        _BIPED_POSES,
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
        {"stand": {}, "walk1": {"stride": 24}, "walk2": {"stride": -24}},
        kind="quadruped",
    ),
    "floater": Template("floater", (384, 512), {"stand": {}}, kind="floater"),
}


def _swing(pitch: float, spread: float, side: float) -> np.ndarray:
    """Unit direction of a limb that hangs straight down at zero pitch and spread."""
    p, s = np.radians([pitch, spread])
    return np.array([side * np.sin(s), -np.cos(p) * np.cos(s), np.sin(p) * np.cos(s)])


def _point(v: np.ndarray) -> tuple[float, float, float]:
    return float(v[0]), float(v[1]), float(v[2])


def _tube(part: str, a: np.ndarray, b: np.ndarray, ra: float, rb: float) -> Limb:
    return Limb(part, _point(a), _point(b), (ra, ra), (rb, rb))


def _ball(part: str, at: np.ndarray, rx: float, ry: float, rz: float) -> Limb:
    return Limb(part, _point(at), _point(at), (rx, rz), (rx, rz), ry)


def _biped(build: Build, pose: dict[str, float]) -> list[Limb]:
    hips = np.zeros(3)
    lean = np.radians(build.lean + pose.get("lean", 0))
    up = np.array([0.0, np.cos(lean), np.sin(lean)])
    chest, neck = hips + up * 0.36, hips + up * 0.56
    head = neck + np.array([0.0, 0.13, 0.03 + 0.10 * np.sin(lean)])
    limbs = [
        Limb("torso", _point(hips), _point(chest), build.waist, build.chest),
        Limb("torso", _point(chest), _point(neck), build.chest, (0.08, 0.08)),
        _ball("head", head, build.head * 0.88, build.head * 1.15, build.head),
    ]
    for name, side in (("l", 1.0), ("r", -1.0)):
        shoulder = hips + up * 0.47 + np.array([side * build.shoulder, 0, 0])
        pitch, spread = pose.get(f"arm_{name}", 0), pose.get("arm_spread", 0)
        elbow = shoulder + _swing(pitch, spread, side) * build.arm_length
        bent = pitch + pose.get(f"elbow_{name}", 0)
        wrist = elbow + _swing(bent, spread / 2, side) * build.arm_length
        hand = wrist + _swing(bent, 0, side) * 0.06
        limbs += [
            _tube(f"shoulder_{name}", chest + up * 0.08, shoulder, 0.1, build.arm * 1.25),
            _tube(f"upper_arm_{name}", shoulder, elbow, build.arm * 1.25, build.arm),
            _tube(f"forearm_{name}", elbow, wrist, build.arm, build.arm * 0.7),
            _ball(f"hand_{name}", hand, build.arm * 0.8, build.arm * 1.2, build.arm),
        ]
        hip = hips + np.array([side * build.waist[0] * 0.62, -0.05, 0])
        pitch, spread = pose.get(f"hip_{name}", 0), pose.get("leg_spread", 0)
        knee = hip + _swing(pitch, spread, side) * 0.44
        ankle = knee + _swing(pitch - pose.get(f"knee_{name}", 0), 0, side) * 0.42
        toe = ankle + np.array([side * 0.03, -0.03, 0.14])
        limbs += [
            _tube(f"thigh_{name}", hip, knee, build.leg, build.leg * 0.72),
            _tube(f"shin_{name}", knee, ankle, build.leg * 0.72, build.leg * 0.5),
            _tube(f"foot_{name}", ankle, toe, build.leg * 0.55, build.leg * 0.45),
        ]
    return limbs


def _quadruped(pose: dict[str, float]) -> list[Limb]:
    rear, front = np.array([0, 0.62, -0.36]), np.array([0, 0.68, 0.30])
    skull, muzzle = np.array([0, 0.90, 0.56]), np.array([0, 0.84, 0.74])
    limbs = [
        Limb("torso", _point(rear), _point(front), (0.16, 0.17), (0.20, 0.23)),
        _tube("neck", front, skull, 0.15, 0.10),
        _ball("head", skull, 0.12, 0.12, 0.14),
        _tube("head", skull, muzzle, 0.09, 0.06),
        _tube("tail", rear, np.array([0, 0.52, -0.72]), 0.06, 0.02),
    ]
    stride = pose.get("stride", 0)
    for end, base in (("front", front), ("rear", rear)):
        for name, side in (("l", 1.0), ("r", -1.0)):
            pitch = stride * side * (1 if end == "front" else -1)
            hip = base + np.array([side * 0.14, -0.08, 0])
            knee = hip + _swing(pitch, 0, side) * 0.27
            foot = knee + _swing(pitch - 8, 0, side) * 0.27
            limbs += [
                _tube(f"{end}_thigh_{name}", hip, knee, 0.09, 0.06),
                _tube(f"{end}_shin_{name}", knee, foot, 0.06, 0.045),
                _ball(f"{end}_foot_{name}", foot + np.array([0, 0, 0.03]), 0.06, 0.04, 0.09),
            ]
    return limbs


def _floater() -> list[Limb]:
    middle = np.array([0, 0.6, 0])
    limbs = [
        _ball("body", middle, 0.45, 0.45, 0.45),
        _ball("eye", middle + np.array([0, 0.14, 0.38]), 0.13, 0.13, 0.11),
        _ball("jaw", middle + np.array([0, -0.2, 0.3]), 0.24, 0.1, 0.18),
    ]
    for name, side in (("l", 1.0), ("r", -1.0)):
        base = middle + np.array([side * 0.26, 0.34, 0])
        limbs.append(
            _tube(f"horn_{name}", base, base + np.array([side * 0.12, 0.2, 0]), 0.06, 0.02)
        )
    return limbs


def build_limbs(template: Template, pose: str) -> list[Limb]:
    if pose not in template.poses:
        raise ValueError(
            f"template {template.name!r} has no pose {pose!r}; it has {sorted(template.poses)}"
        )
    return pose_limbs(template, template.poses[pose])


def pose_limbs(template: Template, angles: dict[str, float]) -> list[Limb]:
    """The same limbs in the same order whatever the pose, so paint can follow them."""
    if template.kind == "quadruped":
        return _quadruped(angles)
    if template.kind == "floater":
        return _floater()
    return _biped(template.build, angles)


def _frame(axis: np.ndarray) -> np.ndarray:
    """Columns: sideways, along the limb, front-to-back."""
    hint = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 0, 1.0])
    side = hint - axis * (hint @ axis)
    side /= np.linalg.norm(side)
    return np.stack([side, axis, np.cross(side, axis)], axis=1)


def to_ellipsoids(limbs: list[Limb]) -> list[Ellipsoid]:
    """Break each tube into overlapping ellipsoids, then stand the result on y = 0."""
    out: list[Ellipsoid] = []
    for limb in limbs:
        a, b = np.array(limb.a, float), np.array(limb.b, float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-9:
            radii = np.array([limb.ra[0], limb.length or limb.ra[0], limb.ra[1]])
            out.append(Ellipsoid(limb.part, a, np.eye(3), radii))
            continue
        axes = _frame((b - a) / length)
        for t in np.linspace(0, 1, LIMB_STEPS):
            rx, rz = np.array(limb.ra) * (1 - t) + np.array(limb.rb) * t
            out.append(Ellipsoid(limb.part, a + (b - a) * t, axes, np.array([rx, min(rx, rz), rz])))
    ground = min(e.center[1] - half_extent(e)[1] for e in out)
    drop = np.array([0, ground, 0])
    return [Ellipsoid(e.part, e.center - drop, e.axes, e.radii) for e in out]


def half_extent(e: Ellipsoid) -> np.ndarray:
    """Half the size of the ellipsoid's axis-aligned bounding box."""
    return np.sqrt(((e.axes * e.radii) ** 2).sum(axis=1))
