"""Weapons built from boxes, rods and balls, and where hands take hold of them.

A weapon's frame has its origin in the main grip: x left, y up the grip and z ahead. Every
weapon is the same on its left and right, so one painted side serves for both. Shapes whose
part is `mag` or `action` move on their own: a magazine drops out, a slide or pump runs back.
"""

from dataclasses import dataclass, field, replace

import numpy as np

from sprite_bench.templates import Ellipsoid, Limb, Point, break_up

FIST = {"thumb": 0.8, "index": 0.88, "middle": 0.88, "ring": 0.9, "little": 0.92}
# The thumb lies along the gun's left side.
TRIGGER = {"thumb": 0.5, "around": 1.0, "index": 0.5, "middle": 0.74, "ring": 0.76, "little": 0.78}
PINCH = {"thumb": 0.55, "index": 0.42, "middle": 0.45, "ring": 0.5, "little": 0.55}
CUPPED = {"thumb": 0.45, "index": 0.55, "middle": 0.58, "ring": 0.6, "little": 0.62}
# Columns are the hand's thumb side, fingers and palm, in the weapon's frame.
UPRIGHT = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
_S, _C = np.sin(np.radians(28)), np.cos(np.radians(28))
UNDER = np.array([[-_S, _C, 0], [0, 0, 1], [_C, _S, 0]])
# Fingers up the side and over the top, thumb towards the eye. A hand from above would have to
# bend at the wrist like a knee, and hide the whole gun.
BESIDE = np.array([[0, _S, _C], [0, _C, -_S], [-1.0, 0, 0]])


@dataclass(frozen=True)
class Hold:
    """A hand around a handle. The left hand's are written as the right one it mirrors."""

    at: Point
    radius: float
    turn: np.ndarray = field(default_factory=lambda: UPRIGHT)
    fingers: dict[str, float] = field(default_factory=lambda: FIST)
    along: float = 0.076  # from the wrist to what is held: here, across the fingers' roots

    def wrist(self) -> np.ndarray:
        """What is held lies against the palm, or the fingers when it is further `along`."""
        return np.array(self.at) - self.turn @ np.array([0, self.along, 0.015 + self.radius])


@dataclass(frozen=True)
class Weapon:
    name: str
    looks: str
    shapes: tuple[Ellipsoid, ...]
    main: Hold
    views: tuple[str, ...] = ("side", "back", "top")
    cell: tuple[int, int] = (512, 512)
    support: Hold | None = None  # where the left hand steadies it
    mag: Hold | None = None
    action: Hold | None = None
    drop: Point = (0.0, -0.24, 0.0)  # how far a magazine is taken out
    travel: Point = (0.0, 0.0, -0.045)  # how far the action runs back
    apart: float = 0.0  # share of `drop` a magazine is painted out of the weapon at
    pumped: bool = False  # the supporting hand works the action
    muzzle: Point = (0.0, 0.0, 0.0)


def _tilt(degrees: float) -> np.ndarray:
    """Tip the top forward."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _behind(rake: float, round_it: float = 28) -> np.ndarray:
    """A hand on a gun's grip: the root of the thumb behind it, the palm across it at a slant
    and the fingers round its front. `rake` is how far the grip leans, as in `_tilt`."""
    c, s = np.cos(np.radians(round_it)), np.sin(np.radians(round_it))
    return _tilt(rake) @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]]) @ UPRIGHT


def box(part: str, at: Point, half: Point, tilt: float = 0) -> Ellipsoid:
    return Ellipsoid(part, np.array(at), _tilt(tilt), np.array(half), "box")


def rod(part: str, at: Point, radius: float, half: float, tilt: float = 90) -> Ellipsoid:
    """Points ahead, unless `tilt` says how far from upright."""
    return Ellipsoid(part, np.array(at), _tilt(tilt), np.array([radius, half, radius]), "rod")


def ball(part: str, at: Point, half: Point) -> Ellipsoid:
    return Ellipsoid(part, np.array(at), np.eye(3), np.array(half))


def _blade(low: float, high: float, wide: float) -> list[Ellipsoid]:
    """Flat, straight for most of its length and then drawn to a point."""
    out = []
    edges = np.linspace(low, high, 41)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        left = (high - (a + b) / 2) / (high - low)
        half = wide * (0.82 + 0.18 * left) * min(1.0, (left / 0.16) ** 0.7)
        middle, tall = (a + b) / 2, (b - a) / 2 + 1e-4
        out.append(box("blade", (0, middle, 0), (0.0032, tall, half)))
        # The ridge along the middle gives the flat of the blade a line to catch the light.
        out.append(box("blade", (0, middle, 0), (0.0052, tall, half * 0.3)))
    return out


def _guard(low: float, back: float, front: float) -> list[Ellipsoid]:
    middle, half = (back + front) / 2, (front - back) / 2
    return [
        box("guard", (0, low, middle), (0.005, 0.0028, half)),
        box("guard", (0, low + 0.016, front), (0.005, 0.018, 0.0028)),
        box("trigger", (0, low + 0.015, middle - 0.004), (0.003, 0.011, 0.003), -12),
    ]


def _club() -> tuple[Ellipsoid, ...]:
    head = break_up(
        [Limb("head", (0, 0.05, 0), (0, 0.60, 0), (0.017, 0.017), (0.046, 0.046), steps=40)]
    )
    studs = [
        Ellipsoid("stud", np.array([x, y, z]), np.eye(3), np.array([0.009, 0.009, 0.009]))
        for y, r in ((0.36, 0.036), (0.45, 0.041), (0.54, 0.045))
        for x, z in ((r, 0), (-r, 0), (0, r), (0, -r))
    ]
    handle = [rod("handle", (0, -0.01, 0), 0.0165, 0.085, 0)]
    return (*handle, ball("pommel", (0, -0.1, 0), (0.022, 0.016, 0.022)), *head, *studs)


WEAPONS: dict[str, Weapon] = {
    "sword": Weapon(
        "sword",
        "medieval arming sword, worn steel blade, brass crossguard, leather-wrapped grip",
        (
            rod("handle", (0, -0.008, 0), 0.0145, 0.066, 0),
            ball("pommel", (0, -0.088, 0), (0.019, 0.021, 0.021)),
            box("guard", (0, 0.063, 0), (0.0125, 0.0095, 0.088)),
            ball("guard", (0, 0.063, 0.088), (0.014, 0.013, 0.014)),
            ball("guard", (0, 0.063, -0.088), (0.014, 0.013, 0.014)),
            *_blade(0.072, 0.74, 0.027),
        ),
        Hold((0, 0, 0), 0.0145),
        views=("side", "back"),
        cell=(512, 896),
    ),
    "club": Weapon(
        "club",
        "crude heavy wooden club, cracked dark wood, iron studs, leather-wrapped handle",
        _club(),
        Hold((0, 0, 0), 0.0165),
        views=("side", "back"),
        cell=(512, 896),
    ),
    "pistol": Weapon(
        "pistol",
        "heavy worn steel semi-automatic pistol, black grip, scratched metal",
        (
            box("grip", (0, 0.002, -0.002), (0.0125, 0.046, 0.0185), 10),
            box("frame", (0, 0.053, 0.040), (0.0125, 0.012, 0.088)),
            box("action", (0, 0.079, 0.042), (0.0150, 0.017, 0.100)),
            box("action", (0, 0.099, -0.048), (0.0070, 0.004, 0.006)),
            box("action", (0, 0.099, 0.132), (0.0022, 0.004, 0.005)),
            box("hammer", (0, 0.074, -0.066), (0.0035, 0.011, 0.0055), -25),
            box("frame", (0, 0.048, -0.040), (0.0090, 0.005, 0.016), -8),
            rod("barrel", (0, 0.079, 0.120), 0.0080, 0.034),
            *_guard(0.012, 0.022, 0.078),
            box("mag", (0, -0.002, -0.002), (0.0100, 0.044, 0.0155), 10),
            box("mag", (0, -0.047, -0.010), (0.0135, 0.0040, 0.0205), 10),
        ),
        Hold((0, 0, -0.002), 0.0150, _behind(10), TRIGGER, along=0.068),
        mag=Hold((0, -0.068, -0.011), 0.013, fingers=CUPPED),
        action=Hold((0, 0.085, 0.010), 0.013, BESIDE, PINCH, along=0.110),
        apart=0.6,
        muzzle=(0, 0.079, 0.165),
    ),
    "shotgun": Weapon(
        "shotgun",
        "old pump-action shotgun, blued steel barrel, worn walnut stock and pump",
        (
            box("grip", (0, -0.004, -0.006), (0.0150, 0.050, 0.020), 22),
            box("stock", (0, 0.030, -0.120), (0.0170, 0.030, 0.090), 8),
            box("receiver", (0, 0.062, 0.030), (0.0200, 0.034, 0.110)),
            rod("barrel", (0, 0.082, 0.370), 0.0130, 0.250),
            rod("tube", (0, 0.050, 0.310), 0.0120, 0.180),
            rod("action", (0, 0.050, 0.300), 0.0235, 0.080),
            ball("sight", (0, 0.098, 0.605), (0.0040, 0.0040, 0.0040)),
            *_guard(0.006, 0.026, 0.086),
            rod("mag", (0, 0.036, 0.040), 0.0105, 0.030),
        ),
        Hold((0, 0, -0.002), 0.0170, _behind(22), TRIGGER),
        support=Hold((0, 0.050, 0.300), 0.0235, UNDER, CUPPED),
        mag=Hold((0, 0.030, 0.040), 0.0110, UNDER, CUPPED),
        travel=(0, 0, -0.095),
        apart=0.45,
        pumped=True,
        muzzle=(0, 0.082, 0.640),
    ),
    "rifle": Weapon(
        "rifle",
        "battered military assault rifle, dark steel, scuffed black furniture",
        (
            box("grip", (0, -0.006, -0.004), (0.0140, 0.052, 0.020), 16),
            box("stock", (0, 0.046, -0.170), (0.0155, 0.034, 0.075), 3),
            box("receiver", (0, 0.062, 0.030), (0.0190, 0.028, 0.130)),
            box("receiver", (0, 0.096, 0.030), (0.0095, 0.008, 0.110)),
            rod("handguard", (0, 0.064, 0.270), 0.0245, 0.112),
            rod("barrel", (0, 0.064, 0.450), 0.0095, 0.110),
            rod("barrel", (0, 0.064, 0.555), 0.0140, 0.022),
            box("sight", (0, 0.108, -0.055), (0.0085, 0.012, 0.007)),
            box("sight", (0, 0.098, 0.375), (0.0030, 0.026, 0.006)),
            *_guard(0.006, 0.026, 0.074),
            box("mag", (0, -0.018, 0.112), (0.0115, 0.072, 0.029), -10),
            box("action", (0, 0.110, 0.110), (0.0130, 0.010, 0.012)),
        ),
        Hold((0, 0, -0.002), 0.0170, _behind(16), TRIGGER),
        support=Hold((0, 0.064, 0.270), 0.0245, UNDER, CUPPED),
        mag=Hold((0, -0.045, 0.115), 0.0125, fingers=CUPPED),
        action=Hold((0, 0.110, 0.110), 0.0170, BESIDE, PINCH, along=0.125),
        drop=(0, -0.26, 0.03),
        muzzle=(0, 0.064, 0.590),
    ),
}


def moved(weapon: Weapon, mag: float = 0, action: float = 0) -> list[Ellipsoid]:
    """Its shapes with the magazine and the action moved by these shares of their way."""
    away = {"mag": np.array(weapon.drop) * mag, "action": np.array(weapon.travel) * action}
    still = np.zeros(3)
    return [replace(e, center=e.center + away.get(e.part, still)) for e in weapon.shapes]
