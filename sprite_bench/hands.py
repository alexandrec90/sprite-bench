"""A sculpted right arm with jointed fingers, seen from the eye. The left is its mirror image.

Space is the body templates' own (x left, y up, z ahead) with the eye at the origin, in metres.
A hand has a frame of its own: x to the thumb's side, y along the straight fingers and z out of
the palm, from the wrist. `arm.npz` holds the skin's points in that frame and how strongly each
bone pulls them; `scripts/make_arm.py` makes it.
"""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

# finger: how far it fans out in degrees
FANS = {"index": 9, "middle": 2, "ring": -6, "little": -15}
# Where each thumb bone points, straight out and folded over the fingers.
THUMB_OPEN = ((0.70, 0.66, 0.25), (0.58, 0.80, 0.14), (0.45, 0.88, 0.10))
THUMB_SHUT = ((0.12, 0.64, 0.76), (-0.58, 0.56, 0.59), (-0.92, 0.36, 0.14))
# Round the back of a gun's grip and along its far side.
THUMB_ROUND = ((0.42, 0.16, 0.89), (0.10, 0.72, 0.69), (-0.08, 0.93, 0.35))

OPEN = {"thumb": 0.0, "index": 0.0, "middle": 0.0, "ring": 0.0, "little": 0.0}
RESTING = {**OPEN, "spread": 0.8, "hook": 0.0}
UPPER, FORE = 0.26, 0.262
SHOULDER = np.array([-0.19, -0.30, -0.08])
ELBOW_POLE = np.array([-0.55, -1.0, 0.0])
MIRROR = np.diag([-1.0, 1.0, 1.0])
# How far above the elbow the arm is painted. The rest is hardly ever in sight.
PAINTED_ABOVE = 0.05


@dataclass(frozen=True)
class Arm:
    points: np.ndarray  # P x 3, as sculpted
    faces: np.ndarray  # F x 3
    weights: np.ndarray  # P x bones: upper, fore, palm, then three to a finger from the thumb
    fingers: np.ndarray  # 5 x 4 x 3: each finger's three joints and its tip
    elbow: np.ndarray
    shoulder: np.ndarray


@dataclass(frozen=True)
class Hand:
    """Where a hand is. A left hand is described as the right one it mirrors."""

    wrist: np.ndarray
    turn: np.ndarray  # columns: thumb side, along the fingers, out of the palm
    fingers: dict[str, float]
    elbow: float = 0.0  # degrees the elbow is swung out and up


@dataclass(frozen=True)
class Bones:
    """The upper arm and the forearm. `hinge` is the axis the elbow bends about."""

    elbow: np.ndarray
    upper: np.ndarray  # unit, towards the elbow
    fore: np.ndarray  # unit, towards the wrist
    hinge: np.ndarray

    def frame(self, along: np.ndarray) -> np.ndarray:
        """Columns: the inside of the elbow, along the bone, the hinge."""
        return np.stack([np.cross(self.hinge, along), along, -self.hinge], axis=1)

    def twist(self, thumb: np.ndarray) -> float:
        """How far the wrist turns the thumb from the inside of the elbow, in radians."""
        plain, _, across = self.frame(self.fore).T
        return float(np.arctan2(-thumb @ across, thumb @ plain))


@lru_cache(maxsize=1)
def load_arm() -> Arm:
    with np.load(Path(__file__).with_name("arm.npz")) as data:
        weights = data["weights"].astype(float)
        return Arm(
            data["points"].astype(float),
            data["faces"].astype(int),
            weights / weights.sum(axis=1, keepdims=True),
            *(data[name].astype(float) for name in ("fingers", "elbow", "shoulder")),
        )


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _framed(side: np.ndarray, ahead: np.ndarray) -> np.ndarray:
    side = _unit(side - ahead * float(side @ ahead))
    return np.stack([side, ahead, np.cross(side, ahead)], axis=1)


def _least_turn(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The shortest rotation that takes one direction to another."""
    x, y, z = np.cross(a, b)
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + skew + skew @ skew / max(1 + float(a @ b), 1e-6)


def _finger(name: str, at: np.ndarray, curl: float, shared: dict[str, float]):
    """`curl` closes every joint, `hook` only the outer two, as in a claw, and `fold` only the
    knuckle, as in a hand around a ball."""
    hook, spread, fold = (shared.get(n, 0) for n in ("hook", "spread", "fold"))
    # Fingers cannot stay fanned out in a fist.
    aside = np.radians(FANS[name] * (0.15 + spread) * (1 - min(max(curl, 0), 1)))
    ahead = np.array([np.sin(aside), np.cos(aside), 0])
    side = np.array([np.cos(aside), -np.sin(aside), 0])
    knuckle = min(curl * 85 + fold * 70, 90) - hook * 12
    bends = np.cumsum([knuckle, curl * 100 + hook * 70, curl * 65 + hook * 45])
    bones = [_unit(b - a) for a, b in zip(at[:-1], at[1:], strict=True)]
    # Sculpted slightly bent, a finger shows which way it bends.
    hinge = np.cross(bones[0], bones[2])
    for bone, bend in zip(bones, np.radians(bends), strict=True):
        to = ahead * np.cos(bend) + np.array([0, 0, np.sin(bend)])
        yield _framed(side, to) @ _framed(hinge, bone).T


def _thumb(at: np.ndarray, shut: float, around: float):
    """`around` takes it from wherever `shut` puts it to the far side of a grip."""
    turn = np.eye(3)
    for i, (a, b) in enumerate(zip(at[:-1], at[1:], strict=True)):
        to = _unit((1 - shut) * np.array(THUMB_OPEN[i]) + shut * np.array(THUMB_SHUT[i]))
        to = _unit((1 - around) * to + around * np.array(THUMB_ROUND[i]))
        turn = _least_turn(turn @ _unit(b - a), to) @ turn
        yield turn


def finger_turns(fingers: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """For each finger bone, thumb first: how it turns, 15 x 3 x 3, and where its joint goes."""
    turns, places = [], []
    for joints, name in zip(load_arm().fingers, OPEN, strict=True):
        curl = fingers.get(name, 0)
        if name == "thumb":
            bones = _thumb(joints, curl, fingers.get("around", 0))
        else:
            bones = _finger(name, joints, curl, fingers)
        at = joints[0]
        for i, turn in enumerate(bones):
            turns.append(turn)
            places.append(at)
            at = at + turn @ (joints[i + 1] - joints[i])
    return np.array(turns), np.array(places)


def reach(
    shoulder: np.ndarray, wrist: np.ndarray, swing: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Shoulder and elbow for a wrist, the elbow swung out by `swing` degrees. A hand always
    gets where it must be: beyond the arm's length the shoulder follows it, out of sight."""
    away = wrist - shoulder
    length = float(np.linalg.norm(away))
    way = _unit(away)
    span = float(np.clip(length, abs(UPPER - FORE) + 0.08, 0.985 * (UPPER + FORE)))
    shoulder = wrist - way * span
    along = (UPPER**2 - FORE**2 + span**2) / (2 * span)
    out = np.sqrt(max(UPPER**2 - along**2, 0.0))
    pole = _unit(ELBOW_POLE - way * float(ELBOW_POLE @ way))
    angle = np.radians(swing)
    pole = pole * np.cos(angle) + np.cross(pole, way) * np.sin(angle)
    return shoulder, shoulder + way * along + pole * out


def _sculpted() -> Bones:
    arm = load_arm()
    upper, fore = _unit(arm.elbow - arm.shoulder), _unit(-arm.elbow)
    return Bones(arm.elbow, upper, fore, _unit(np.cross(upper, fore)))


def _skin(hand: Hand, bones: Bones) -> np.ndarray:
    """Every point of the skin follows its bones, each by how strongly it is pulled."""
    arm, before = load_arm(), _sculpted()
    turns, places = finger_turns(hand.fingers)
    starts = arm.fingers[:, :3].reshape(-1, 3)
    moved = np.einsum("bij,pbj->pbi", turns, arm.points[:, None] - starts) + places
    in_hand = np.einsum("pb,pbi->pi", arm.weights[:, 3:], moved)
    in_hand += arm.weights[:, 2:3] * arm.points
    share = arm.weights[:, 2:].sum(axis=1, keepdims=True)
    out = share * hand.wrist + in_hand @ hand.turn.T

    # The forearm turns with the wrist, less and less towards the elbow.
    twist = bones.twist(hand.turn[:, 0]) - before.twist(np.array([1.0, 0, 0]))
    twist = (twist + np.pi) % (2 * np.pi) - np.pi
    local = (arm.points - arm.elbow) @ before.frame(before.fore)
    angle = twist * np.clip((local[:, 1] / FORE - 0.08) / 0.84, 0, 1)
    c, s = np.cos(angle), np.sin(angle)
    x, y, z = local.T
    local = np.stack([x * c + z * s, y, z * c - x * s], axis=1)
    out += arm.weights[:, 1:2] * (bones.elbow + local @ bones.frame(bones.fore).T)

    local = (arm.points - arm.elbow) @ before.frame(before.upper)
    return out + arm.weights[:, :1] * (bones.elbow + local @ bones.frame(bones.upper).T)


def pose_arm(hand: Hand) -> np.ndarray:
    """The right arm's skin with its hand there."""
    shoulder, elbow = reach(SHOULDER, hand.wrist, hand.elbow)
    upper, fore = _unit(elbow - shoulder), _unit(hand.wrist - elbow)
    return _skin(hand, Bones(elbow, upper, fore, _unit(np.cross(upper, fore))))


def rest_arm() -> tuple[np.ndarray, np.ndarray]:
    """The skin as it is painted, straight with the hand open and up, and which faces a
    painter should see."""
    ahead = np.array([0.0, 1.0, 0.0])
    # The elbow faces wherever leaves the forearm as untwisted as it was sculpted.
    angle = _sculpted().twist(np.array([1.0, 0, 0]))
    inside = np.array([np.cos(angle), 0, np.sin(angle)])
    bones = Bones(np.array([0, -FORE, 0]), ahead, ahead, np.cross(ahead, inside))
    skin = _skin(Hand(np.zeros(3), np.eye(3), RESTING), bones)
    low = skin[load_arm().faces][:, :, 1].min(axis=1)
    return skin, low > -FORE - PAINTED_ABOVE
