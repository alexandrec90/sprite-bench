"""Animations as key poses, and the shapes a template takes in each of them.

Every key moves the same ellipsoids in the same order, which is what lets one painted
pose dress all of them.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from sprite_bench.gait import STEPS, quadruped_legs
from sprite_bench.templates import (
    TEMPLATES,
    Ellipsoid,
    Template,
    half_extent,
    pose_limbs,
    to_ellipsoids,
)

GRAVITY = 3.2
CORE = ("torso", "body", "shoulder")
LOWER = {"hand": "forearm", "foot": "shin"}


@dataclass(frozen=True)
class Key:
    """One frame. Angles are degrees; `burst` and `bleed` are seconds since the hit."""

    pose: dict[str, float] = field(default_factory=dict)
    turn: float = 0  # extra rotation of the whole creature on the spot
    tilt: float = 0  # falls forward, or back when negative
    roll: float = 0  # falls onto its left side
    burst: float = 0  # the body parts have been flying apart this long
    bleed: float = 0  # blood has been spraying this long
    pool: float = 0  # radius of the blood pool
    torn: bool = False  # wear the wounded paint
    lift: float = 0  # height off the ground
    hold: int = 150  # milliseconds this frame should stay on screen


@dataclass(frozen=True)
class Animation:
    keys: tuple[Key, ...]
    rotations: bool = True  # drawn from eight angles; otherwise one frame for all
    loop: bool = False  # the last frame leads back into the first


# A slow wind-up and a very short strike are what give a blow its weight.
ATTACK_TIMING = (130, 230, 60, 180, 160)


def _walk(poses: dict[str, dict[str, float]]) -> Animation:
    keys = tuple(Key(poses[f"walk{i}"], hold=100) for i in range(1, STEPS + 1))
    return Animation(keys, loop=True)


_BURST = tuple(
    Key(burst=t, bleed=t, pool=pool, torn=True)
    for t, pool in ((0.07, 0), (0.2, 0), (0.38, 0.12), (0.6, 0.3), (0.85, 0.45), (2.4, 0.6))
)
_BACK = {"leg_spread": 7, "arm_spread": 45, "elbow_l": 30, "elbow_r": 40}

_BIPED = {
    "pain": Animation(
        (
            Key(
                {**_BACK, "lean": -16, "hip_l": -8, "hip_r": 14, "knee_r": 14, "arm_l": -20},
                bleed=0.16,
                torn=True,
            ),
        )
    ),
    "death": Animation(
        (
            Key({**_BACK, "lean": -20, "hip_l": 12, "knee_l": 25}, 12, bleed=0.12, torn=True),
            Key(
                {**_BACK, "lean": 14, "hip_l": 45, "knee_l": 75, "hip_r": 35, "knee_r": 70},
                28,
                bleed=0.26,
                torn=True,
            ),
            Key(
                {**_BACK, "arm_spread": 20, "lean": 22, "hip_l": 12, "knee_l": 98, "knee_r": 88},
                44,
                bleed=0.42,
                pool=0.12,
                torn=True,
            ),
            Key(
                {**_BACK, "arm_l": 60, "arm_r": 45, "hip_l": 55, "knee_l": 80, "knee_r": 60},
                58,
                tilt=-42,
                bleed=0.6,
                pool=0.25,
                torn=True,
            ),
            Key(
                {**_BACK, "arm_spread": 62, "arm_r": 40, "hip_l": 42, "knee_l": 60, "hip_r": 16},
                70,
                tilt=-84,
                bleed=0.8,
                pool=0.42,
                torn=True,
            ),
            Key(
                {**_BACK, "arm_spread": 72, "hip_l": 14, "knee_l": 26, "leg_spread": 14},
                78,
                tilt=-90,
                pool=0.62,
                torn=True,
            ),
        ),
        rotations=False,
    ),
    "gib": Animation(_BURST, rotations=False),
}

_QUADRUPED = {
    "walk": _walk(TEMPLATES["quadruped"].poses),
    # Crouch, rear up, pounce, bite, recover.
    "attack": Animation(
        tuple(
            Key({**quadruped_legs(*legs), "neck": neck, "tail": tail}, tilt=tilt, hold=hold)
            for (legs, neck, tail, tilt), hold in zip(
                (
                    ((30, 62, 26, 58), 14, 10, 0),
                    ((58, 78, 22, 44), -14, -12, -24),
                    ((62, 14, -34, 6), -10, 8, -8),
                    ((26, 30, -22, 22), 26, -8, 5),
                    ((12, 26, 6, 26), 6, 0, 0),
                ),
                ATTACK_TIMING,
                strict=True,
            )
        )
    ),
    "pain": Animation((Key({"stride": 12}, tilt=-12, bleed=0.16, torn=True),)),
    "death": Animation(
        tuple(
            Key({"stride": s}, turn, roll=roll, bleed=bleed, pool=pool, torn=True)
            for s, turn, roll, bleed, pool in (
                (12, 30, 8, 0.12, 0),
                (18, 45, 24, 0.26, 0),
                (22, 60, 46, 0.42, 0.12),
                (24, 70, 68, 0.6, 0.25),
                (24, 80, 84, 0.8, 0.42),
                (20, 84, 90, 0, 0.6),
            )
        ),
        rotations=False,
    ),
    "gib": Animation(_BURST, rotations=False),
}

_FLOATER = {
    "walk": Animation(
        tuple(
            Key(
                tilt=5 * np.cos(at),
                roll=4 * np.sin(at),
                lift=0.06 + 0.05 * np.sin(at),
                hold=110,
            )
            for at in np.arange(STEPS) * 2 * np.pi / STEPS
        ),
        loop=True,
    ),
    "attack": Animation(
        tuple(
            Key({"jaw": jaw}, tilt=tilt, lift=lift, hold=hold)
            for (jaw, tilt, lift), hold in zip(
                ((0.1, -12, 0.03), (0.5, -26, 0), (1, 6, 0.1), (0.9, 24, 0.08), (0.3, 8, 0.06)),
                ATTACK_TIMING,
                strict=True,
            )
        )
    ),
    "pain": Animation((Key(tilt=-22, bleed=0.16, torn=True),)),
    "death": Animation(
        tuple(
            Key(turn=turn, roll=roll, bleed=bleed, pool=pool, torn=True)
            for turn, roll, bleed, pool in (
                (10, 10, 0.12, 0),
                (20, 30, 0.26, 0),
                (30, 55, 0.42, 0.15),
                (35, 80, 0.6, 0.3),
                (40, 100, 0.8, 0.45),
                (40, 110, 0, 0.6),
            )
        ),
        rotations=False,
    ),
    "gib": Animation(_BURST, rotations=False),
}

NAMES = ("walk", "attack", "pain", "death", "gib")


def animations(template: Template) -> dict[str, Animation]:
    if template.kind == "quadruped":
        return _QUADRUPED
    if template.kind == "floater":
        return _FLOATER
    return {
        "walk": _walk(template.poses),
        "attack": Animation(
            tuple(
                Key(template.poses[f"attack{i}"], hold=hold)
                for i, hold in enumerate(ATTACK_TIMING, start=1)
            )
        ),
        **_BIPED,
    }


def _spun(axis: int, degrees: float) -> np.ndarray:
    """Rotation about x (axis 0, top goes forward) or z (axis 2, top goes to the left)."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _moved(e: Ellipsoid, turn: np.ndarray, about: np.ndarray, shift: np.ndarray) -> Ellipsoid:
    return replace(e, center=turn @ (e.center - about) + about + shift, axes=turn @ e.axes)


def chunk(part: str) -> str:
    """Which piece a part belongs to when the body bursts."""
    if part.startswith(CORE):
        return "core"
    words = part.split("_")
    return "_".join(LOWER.get(word, word) for word in words)


def chunks(shapes: list[Ellipsoid]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for i, e in enumerate(shapes):
        found.setdefault(chunk(e.part), []).append(i)
    return found


def _about(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by `angle` radians about any unit axis."""
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def _laid_flat(along: np.ndarray) -> np.ndarray:
    """Rotation that brings a piece's long axis down to the horizontal."""
    level = float(np.hypot(along[0], along[2]))
    if abs(along[1]) < 1e-6:
        return np.eye(3)
    # A piece landing exactly upright topples sideways.
    heading = np.array([along[0], 0, along[2]]) / level if level > 1e-6 else np.array([1.0, 0, 0])
    axis = np.cross(heading, [0, 1, 0])
    return _about(axis, -float(np.arctan2(along[1], level)))


def burst(shapes: list[Ellipsoid], seconds: float, seed: int = 0) -> list[Ellipsoid]:
    """Throw the body parts outwards, tumbling, until each lands."""
    out = list(shapes)
    middle = np.mean([e.center for e in shapes], axis=0)
    rng = np.random.default_rng(seed)
    for name, members in chunks(shapes).items():
        center = np.mean([shapes[i].center for i in members], axis=0)
        away = center - middle
        # Drawn for every piece, so one piece's flight never depends on another's.
        push, lift, rate = rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.5), rng.uniform(3, 7)
        axis = rng.normal(size=3)
        if name == "core":
            speed, rate, axis = np.array([0, 0.35, 0]), 1.3, np.array([-1.0, 0, 0.25])
        else:
            speed = np.array([away[0] * 2.6 * push + rng.uniform(-0.3, 0.3), lift, away[2] * push])
        landing = (speed[1] + np.sqrt(speed[1] ** 2 + 2 * GRAVITY * center[1])) / GRAVITY
        t = min(seconds, landing)
        shift = speed * t - np.array([0, GRAVITY * t**2 / 2, 0])
        turn = _about(axis / np.linalg.norm(axis), rate * t)
        moved = [_moved(shapes[i], turn, center, shift) for i in members]
        if seconds >= landing:
            flat = _laid_flat(moved[-1].center - moved[0].center)
            moved = [_moved(e, flat, center + shift, np.zeros(3)) for e in moved]
            low = min(e.center[1] - half_extent(e)[1] for e in moved)
            moved = [replace(e, center=e.center - np.array([0, low, 0])) for e in moved]
        sunk = min(e.center[1] - half_extent(e)[1] for e in moved)
        lifted = np.array([0, max(0.0, -sunk), 0])
        for i, e in zip(members, moved, strict=True):
            out[i] = replace(e, center=e.center + lifted)
    return out


def key_shapes(template: Template, key: Key) -> list[Ellipsoid]:
    shapes = to_ellipsoids(pose_limbs(template, key.pose or template.poses["stand"]))
    if key.tilt or key.roll:
        turn = _spun(2, key.roll) @ _spun(0, key.tilt)
        origin = np.zeros(3)
        shapes = [_moved(e, turn, origin, origin) for e in shapes]
        ground = min(e.center[1] - half_extent(e)[1] for e in shapes)
        shapes = [replace(e, center=e.center - np.array([0, ground, 0])) for e in shapes]
        # Falling carries the body sideways; keep it over the spot it stood on.
        middle = np.mean([e.center for e in shapes], axis=0) * np.array([1, 0, 1])
        shapes = [replace(e, center=e.center - middle) for e in shapes]
    if key.lift:
        shapes = [replace(e, center=e.center + np.array([0, key.lift, 0])) for e in shapes]
    return burst(shapes, key.burst) if key.burst else shapes
