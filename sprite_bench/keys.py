"""What an animation is made of: key poses, each shown for its own time."""

from dataclasses import dataclass, field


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
