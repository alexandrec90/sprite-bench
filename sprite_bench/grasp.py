"""One moment of a first-person scene: both arms, and the weapon they hold, from plain numbers.

A weapon leads and the hands follow. `grip_r`, `support`, `at_mag` and `at_action` say how far
a hand has gone from its own free pose to that hold on the weapon, so letting go, fetching a
magazine and coming back are only those shares changing.
"""

from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from sprite_bench.hands import MIRROR, Hand, load_arm, pose_arm, rest_arm
from sprite_bench.meshes import Skin, point_normals
from sprite_bench.templates import Ellipsoid, half_extent
from sprite_bench.weapons import Hold, Weapon, moved

FINGERS = ("thumb", "index", "middle", "ring", "little")
# joint: (lowest, highest, what a positive value does), as in gestures.py
Joints = dict[str, tuple[float, float, str]]


def _both(joints: Joints) -> Joints:
    return {f"{name}_{side}": rule for name, rule in joints.items() for side in "rl"}


HAND_JOINTS: Joints = {
    "drop": (0, 1, "lowers everything out of sight below the screen"),
    **_both(
        {
            "out": (-0.3, 0.5, "moves the hand away from the middle, to its own side, in metres"),
            "up": (-0.6, 0.3, "raises the hand, in metres; 0 is eye level, -0.3 is out of sight"),
            "ahead": (0.15, 0.7, "moves the hand away from the eye, in metres"),
            "pitch": (-90, 120, "raises the fingertips: 0 point ahead, 90 point up"),
            "yaw": (-90, 90, "turns the fingertips inwards"),
            "roll": (-60, 200, "turns the palm: 0 down, 90 inwards with the thumb up, 180 up"),
            "elbow": (-30, 80, "swings the elbow out and up, also while the hand holds something"),
            **{n: (-0.15, 1, f"curls the {n}: 0 straight, 1 in a fist") for n in FINGERS},
            "fold": (0, 1, "bends the fingers only at the knuckles, as around a ball"),
            "hook": (0, 1, "bends only the outer finger joints, as in a claw"),
            "spread": (0, 1, "fans the fingers out"),
            "glow": (0, 1.5, "size of the magic light in the palm"),
            "cast": (0, 1, "sends that light from the palm to the middle of the screen, far ahead"),
        }
    ),
    "glow": (0, 1.5, "size of a magic light halfway between the two palms"),
}
WEAPON_JOINTS: Joints = {
    "w_out": (-0.4, 0.5, "moves the weapon to the right, in metres"),
    "w_up": (-0.6, 0.3, "raises the weapon, in metres; 0 is eye level"),
    "w_ahead": (0.15, 0.8, "moves the weapon away from the eye, in metres"),
    "w_pitch": (-130, 90, "raises the muzzle, or tips a blade's point back; negative, ahead"),
    "w_yaw": (-90, 90, "turns the muzzle or the front edge to the left"),
    "w_roll": (-130, 130, "tips the top of the weapon to the left"),
    "grip_r": (0, 1, "1 holds the weapon in the right hand, 0 lets go"),
    "support": (0, 1, "1 puts the left hand on the front of a long gun"),
    "at_mag": (0, 1, "1 puts the left hand on the magazine; it wins over `support`"),
    "at_action": (0, 1, "1 puts the left hand on the slide or bolt; it wins over both"),
    "mag_out": (0, 1, "slides the magazine out, and the left hand with it"),
    "mag_gone": (0, 1, "over 0.5, the magazine is not there"),
    "action": (0, 1, "pulls the slide, bolt or pump back"),
    "trigger": (0, 1, "pulls the trigger"),
    "flash": (0, 1.5, "size of the muzzle flash"),
}

FREE = {
    "drop": 0.0,
    "glow": 0.0,
    **{
        f"{name}_{side}": value
        for name, value in {
            "out": 0.165,
            "up": -0.145,
            "ahead": 0.36,
            "pitch": 30.0,
            "yaw": 22.0,
            "roll": 30.0,
            "elbow": 15.0,
            "thumb": 0.35,
            "index": 0.34,
            "middle": 0.44,
            "ring": 0.50,
            "little": 0.54,
            "fold": 0.1,
            "hook": 0.0,
            "spread": 0.35,
            "glow": 0.0,
            "cast": 0.0,
        }.items()
        for side in "rl"
    },
}
AWAY_LEFT = {"out_l": 0.12, "up_l": -0.52, "ahead_l": 0.26, "roll_l": 90.0}
HELD = {**dict.fromkeys(WEAPON_JOINTS, 0.0), **AWAY_LEFT, "grip_r": 1.0, "elbow_r": 0.0}
RESTS: dict[str, dict[str, float]] = {
    "sword": {"w_out": 0.17, "w_up": -0.20, "w_ahead": 0.42, "w_pitch": -18, "w_roll": 14},
    "club": {"w_out": 0.18, "w_up": -0.21, "w_ahead": 0.42, "w_pitch": -20, "w_roll": 14},
    "pistol": {
        **{"w_out": 0.06, "w_up": -0.115, "w_ahead": 0.31},
        **{"w_pitch": 5, "w_yaw": 9, "w_roll": 8, "elbow_r": 35},
    },
    "shotgun": {"w_out": 0.11, "w_up": -0.19, "w_ahead": 0.27, "w_yaw": 6, "support": 1},
    "rifle": {"w_out": 0.11, "w_up": -0.19, "w_ahead": 0.28, "w_yaw": 6, "support": 1},
}
DROP = 0.42
# Where thrown magic goes: far ahead, in the middle of the screen.
CAST = np.array([0, 0, 1.8])


def rest_pose(weapon: Weapon | None) -> dict[str, float]:
    return FREE if weapon is None else {**FREE, **HELD, **RESTS[weapon.name]}


def joints_of(weapon: Weapon | None) -> Joints:
    return HAND_JOINTS if weapon is None else {**HAND_JOINTS, **WEAPON_JOINTS}


def centred(shapes: list[Ellipsoid]) -> list[Ellipsoid]:
    """Moved so that their middle lies at the origin."""
    low = np.min([e.center - half_extent(e) for e in shapes], axis=0)
    high = np.max([e.center + half_extent(e) for e in shapes], axis=0)
    # Left and right halves must stay where a mirrored view expects them.
    middle = (low + high) / 2 * np.array([0, 1, 1])
    return [replace(e, center=e.center - middle) for e in shapes]


@lru_cache(maxsize=1)
def arm_figure() -> Skin:
    """The arm at rest around the origin, with only the faces that are painted."""
    skin, painted = rest_arm()
    faces = load_arm().faces
    normals = point_normals(skin, faces)
    shown = skin[faces[painted]].reshape(-1, 3)
    skin = skin - (shown.min(axis=0) + shown.max(axis=0)) / 2
    return Skin(faces[painted], skin, normals, skin, normals)


def weapon_figure(weapon: Weapon) -> list[Ellipsoid]:
    """With a magazine that hides inside the weapon pulled out, so that it gets painted."""
    return centred(moved(weapon, mag=weapon.apart))


@dataclass(frozen=True)
class Scene:
    arms: Skin  # the right one's points, then the left one's
    shapes: list[Ellipsoid]  # the weapon
    rest: list[Ellipsoid]  # the same shapes as painted
    lights: list[tuple[np.ndarray, float]] = field(default_factory=list)  # magic: place, size
    muzzle: tuple[np.ndarray, float] | None = None


def _about(axis: str, degrees: float) -> np.ndarray:
    return Rotation.from_euler(axis, degrees, degrees=True).as_matrix()


def _aimed(pitch: float, yaw: float, roll: float) -> np.ndarray:
    """Front up, front to +x, then `roll` about the way ahead."""
    return _about("y", yaw) @ _about("x", -pitch) @ _about("z", roll)


# A hand with its fingers ahead and its palm down.
FLAT = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])


def free_hand(pose: dict[str, float], side: str) -> Hand:
    """As a right hand, whichever it is."""
    wrist = np.array([-pose[f"out_{side}"], pose[f"up_{side}"], pose[f"ahead_{side}"]])
    turn = _aimed(pose[f"pitch_{side}"], pose[f"yaw_{side}"], pose[f"roll_{side}"]) @ FLAT
    fingers = {n: pose[f"{n}_{side}"] for n in (*FINGERS, "fold", "hook", "spread")}
    return Hand(wrist, turn, fingers, pose[f"elbow_{side}"])


def _toward(hand: Hand, goal: Hand, share: float) -> Hand:
    """The elbow is free whatever the hand holds."""
    if share <= 0:
        return hand
    if share >= 1:
        return replace(goal, elbow=hand.elbow)
    both = Rotation.from_matrix(np.stack([hand.turn, goal.turn]))
    fingers = {
        n: (1 - share) * hand.fingers.get(n, 0) + share * goal.fingers.get(n, 0)
        for n in {**hand.fingers, **goal.fingers}
    }
    wrist = (1 - share) * hand.wrist + share * goal.wrist
    return Hand(wrist, Slerp([0, 1], both)(share).as_matrix(), fingers, hand.elbow)


def _holding(hold: Hold, turn: np.ndarray, at: np.ndarray, moved_by: np.ndarray) -> Hand:
    return Hand(at + turn @ (hold.wrist() + moved_by), turn @ hold.turn, hold.fingers)


def _hands(
    weapon: Weapon, pose: dict[str, float], turn: np.ndarray, at: np.ndarray
) -> tuple[Hand, Hand]:
    """Both hands, each drawn from its free pose to its holds. The left is still mirrored."""
    main = _holding(weapon.main, turn, at, np.zeros(3))
    pulled = main.fingers["index"] + 0.22 * pose["trigger"]
    main = replace(main, fingers={**main.fingers, "index": pulled})
    right = _toward(free_hand(pose, "r"), main, pose["grip_r"])
    left = free_hand(pose, "l")
    back = np.array(weapon.travel) * pose["action"]
    holds = (
        (weapon.support, "support", back if weapon.pumped else np.zeros(3)),
        (weapon.mag, "at_mag", np.array(weapon.drop) * pose["mag_out"]),
        (weapon.action, "at_action", back),
    )
    for hold, name, moved_by in holds:
        if hold is not None:
            goal = _holding(hold, MIRROR @ turn @ MIRROR, MIRROR @ at, moved_by)
            left = _toward(left, goal, pose[name])
    return right, left


def _palm(hand: Hand, out: float) -> np.ndarray:
    return hand.wrist + hand.turn @ np.array([0, 0.085, out])


def _lights(pose: dict[str, float], right: Hand, left: Hand) -> list[tuple[np.ndarray, float]]:
    lights = []
    for hand, side, flip in ((right, "r", np.eye(3)), (left, "l", MIRROR)):
        if pose[f"glow_{side}"] > 0:
            size = pose[f"glow_{side}"] * 0.05
            place, gone = flip @ _palm(hand, 0.03 + size), pose[f"cast_{side}"]
            lights.append((place + (CAST - place) * gone, size))
    if pose["glow"] > 0:
        middle = (_palm(right, 0.02) + MIRROR @ _palm(left, 0.02)) / 2
        lights.append((middle, pose["glow"] * 0.05))
    return lights


def _both_arms(right: Hand, left: Hand, lowered: np.ndarray) -> Skin:
    faces, rest = load_arm().faces, arm_figure()
    skins = pose_arm(right), pose_arm(left)
    normals = [point_normals(skin, faces) for skin in skins]
    return Skin(
        np.concatenate([faces, faces + len(rest.points)]),
        np.concatenate([skins[0], skins[1] @ MIRROR]) + lowered,
        np.concatenate([normals[0], normals[1] @ MIRROR]),
        np.concatenate([rest.points, rest.points]),
        np.concatenate([rest.normals, rest.normals]),
    )


def pose_scene(weapon: Weapon | None, pose: dict[str, float]) -> Scene:
    """`pose` names every joint of `joints_of(weapon)`."""
    lowered = np.array([0, -DROP * pose["drop"], 0])
    if weapon is None:
        right, left = free_hand(pose, "r"), free_hand(pose, "l")
        held, held_rest, muzzle = [], [], None
    else:
        at = np.array([-pose["w_out"], pose["w_up"], pose["w_ahead"]])
        turn = _aimed(pose["w_pitch"], pose["w_yaw"], -pose["w_roll"])
        right, left = _hands(weapon, pose, turn, at)
        shown = [
            (replace(e, center=turn @ e.center + at, axes=turn @ e.axes), r)
            for e, r in zip(
                moved(weapon, pose["mag_out"], pose["action"]),
                weapon_figure(weapon),
                strict=True,
            )
            if e.part != "mag" or pose["mag_gone"] <= 0.5
        ]
        held, held_rest = [e for e, _ in shown], [r for _, r in shown]
        flash = pose["flash"]
        muzzle = (at + turn @ np.array(weapon.muzzle) + lowered, flash) if flash > 0 else None
    return Scene(
        _both_arms(right, left, lowered),
        [replace(e, center=e.center + lowered) for e in held],
        held_rest,
        [(place + lowered, size) for place, size in _lights(pose, right, left)],
        muzzle,
    )
