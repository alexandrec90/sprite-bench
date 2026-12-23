"""Walk cycles and attacks as joint angles, in degrees.

Left and right run half a cycle apart, and the hips, chest and arms all follow the legs, so
that a step moves the whole body and not only the limbs.
"""

import math

STEPS = 8
Pose = dict[str, float]

STAND: Pose = {"arm_spread": 14, "elbow_l": 18, "elbow_r": 18, "leg_spread": 7}

# One leg through a step: hip, knee and foot. It lands, takes the weight, passes under the
# body, pushes off, then swings through bent.
_LEG = (
    (28, 5, 16),
    (21, 18, 0),
    (3, 8, 0),
    (-13, 4, -10),
    (-24, 18, -36),
    (-4, 56, -34),
    (22, 62, -6),
    (34, 32, 10),
)


def biped_walk(weight: float = 1.0) -> list[Pose]:
    """`weight` above 1 sways and rolls more, as a heavy body does."""
    poses = []
    for step in range(STEPS):
        forward = math.cos(math.tau * step / STEPS)
        # Positive while the left leg carries the body.
        carry = math.sin(math.tau * step / STEPS)
        # The arms trail the legs a little, which is what makes them look loose.
        arm = math.cos(math.tau * (step - 0.6) / STEPS)
        pose = {
            "arm_spread": 13,
            "leg_spread": 4,
            "lean": 5,
            "sway": 3.5 * weight * carry,
            "hip_turn": 9 * forward,
            "hip_tilt": -4 * weight * carry,
            "twist": -13 * weight * forward,
            "bend": 3 * weight * carry,
            "nod": 3 + 2 * math.cos(2 * math.tau * step / STEPS),
        }
        for name, side, leg in (("l", 1, step), ("r", -1, step + STEPS // 2)):
            hip, knee, foot = _LEG[leg % STEPS]
            swing = -side * arm
            pose |= {f"hip_{name}": hip, f"knee_{name}": knee, f"foot_{name}": foot}
            pose |= {f"arm_{name}": 24 * swing, f"elbow_{name}": 28 + 16 * swing}
        poses.append(pose)
    return poses


# A right-handed overhead swipe: gather, coil, strike, follow through, recover.
BIPED_ATTACK: list[Pose] = [
    {
        "arm_spread_l": 24,
        "arm_spread_r": 30,
        "leg_spread": 9,
        "lean": -4,
        "twist": 26,
        "hip_turn": 10,
        "sway": -4,
        "bend": -5,
        "arm_l": 28,
        "elbow_l": 48,
        "arm_r": 70,
        "elbow_r": 95,
        "hip_l": 16,
        "knee_l": 26,
        "hip_r": 6,
        "knee_r": 26,
    },
    {
        "arm_spread_l": 30,
        "arm_spread_r": 24,
        "leg_spread": 9,
        "lean": -14,
        "twist": 40,
        "hip_turn": 16,
        "sway": -5,
        "bend": -9,
        "nod": -6,
        "arm_l": 52,
        "elbow_l": 30,
        "arm_r": 150,
        "elbow_r": 80,
        "hip_l": 38,
        "knee_l": 58,
        "foot_l": -8,
        "hip_r": -4,
        "knee_r": 16,
        "shift": -0.06,
    },
    {
        "arm_spread_l": 30,
        "arm_spread_r": 10,
        "leg_spread": 8,
        "lean": 16,
        "twist": -8,
        "hip_turn": 4,
        "bend": 3,
        "nod": 6,
        "arm_l": 0,
        "elbow_l": 36,
        "arm_r": 112,
        "elbow_r": 14,
        "hip_l": 34,
        "knee_l": 12,
        "foot_l": 10,
        "hip_r": -20,
        "knee_r": 12,
        "foot_r": -24,
        "shift": 0.06,
    },
    {
        "arm_spread_l": 34,
        "arm_spread_r": -26,
        "leg_spread": 8,
        "lean": 34,
        "twist": -42,
        "hip_turn": -12,
        "sway": 3,
        "bend": 8,
        "nod": 14,
        "arm_l": -42,
        "elbow_l": 34,
        "arm_r": 42,
        "elbow_r": 12,
        "hip_l": 48,
        "knee_l": 52,
        "hip_r": -30,
        "knee_r": 14,
        "foot_r": -42,
        "shift": 0.14,
    },
    {
        "arm_spread_l": 20,
        "arm_spread_r": 6,
        "leg_spread": 8,
        "lean": 15,
        "twist": -18,
        "hip_turn": -4,
        "nod": 6,
        "arm_l": -14,
        "elbow_l": 34,
        "arm_r": 14,
        "elbow_r": 34,
        "hip_l": 26,
        "knee_l": 32,
        "hip_r": -12,
        "knee_r": 16,
        "foot_r": -14,
        "shift": 0.07,
    },
]

_REACH = 17
# When each foot of a four-legged walk lands, in steps.
_LANDS = {"rear_l": 0, "front_l": 2, "rear_r": 4, "front_r": 6}


def quadruped_walk() -> list[Pose]:
    poses = []
    for step in range(STEPS):
        round_ = math.tau * step / STEPS
        pose = {
            "neck": 5 * math.cos(2 * round_),
            "tail": 16 * math.sin(round_),
            "hip_tilt": -4 * math.sin(round_),
            "spine": 5 * math.cos(round_),
            "bob": 0.012 * math.cos(2 * round_),
        }
        for leg, lands in _LANDS.items():
            at = math.tau * (step - lands) / STEPS
            pitch = _REACH * math.cos(at)
            # Bent just enough that the foot stays level as the body passes over it.
            bend = 2 * math.degrees(
                math.acos(math.cos(math.radians(_REACH)) / math.cos(math.radians(pitch)))
            )
            lift = 34 * max(0.0, -math.sin(at))
            pose |= {leg: pitch + bend / 2 + lift / 2, f"{leg}_knee": bend + lift}
        poses.append(pose)
    return poses


def quadruped_legs(front: float, front_knee: float, rear: float, rear_knee: float) -> Pose:
    """Both sides nearly together, as when it crouches or leaps."""
    pose: Pose = {}
    for name, off in (("l", 4), ("r", -4)):
        pose |= {f"front_{name}": front + off, f"front_{name}_knee": front_knee}
        pose |= {f"rear_{name}": rear - off, f"rear_{name}_knee": rear_knee}
    return pose


def numbered(name: str, poses: list[Pose]) -> dict[str, Pose]:
    return {f"{name}{i}": pose for i, pose in enumerate(poses, start=1)}
