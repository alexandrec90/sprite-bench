"""The first-person movements that come built in: blows, spells, shots and reloads."""

import numpy as np

from sprite_bench.grasp import FINGERS, rest_pose
from sprite_bench.playback import Move, Pose, Step
from sprite_bench.weapons import Weapon

WEAVE = 12  # frames once around the light


def _fingers(side: str, curl: float, **others: float) -> Pose:
    values = {**dict.fromkeys(FINGERS, curl), **others}
    return {f"{name}_{side}": value for name, value in values.items()}


GUARD: Pose = {
    **_fingers("r", 0.98, thumb=1.0, spread=0),
    **_fingers("l", 0.98, thumb=1.0, spread=0),
    **{f"{n}_{s}": v for n, v in {"up": -0.15, "ahead": 0.31, "roll": 62}.items() for s in "rl"},
    "out_l": 0.13,
    "ahead_l": 0.35,
}


def _on(side: str, joints: Pose) -> Pose:
    return {f"{name}_{side}": value for name, value in joints.items()}


def _punch(side: str) -> Move:
    other = "l" if side == "r" else "r"

    def blow(back: float, **joints: float) -> Pose:
        """The other fist is pulled back as this one goes out."""
        spare = {"ahead": 0.35 - back, "up": -0.15 - back / 3, "elbow": 15 + 250 * back}
        return {**GUARD, **_on(side, {"pitch": 10, **joints}), **_on(other, spare)}

    wound = blow(-0.04, out=0.23, up=-0.19, ahead=0.26, roll=85, yaw=2, elbow=50)
    lands = blow(0.07, out=0.04, up=-0.085, ahead=0.44, roll=20, yaw=10, elbow=45)
    sinks = blow(0.08, out=0.015, up=-0.080, ahead=0.48, roll=5, yaw=16, elbow=55)
    return Move(
        (
            Step({}, 1, 40),
            Step(GUARD, 3, 45),
            Step(wound, 2, 60),
            Step(lands, 2, 35),
            Step(sinks, 1, 90),
            Step(blow(0.02, out=0.12, up=-0.17, ahead=0.34, roll=55, yaw=14, elbow=30), 2, 50),
            Step(GUARD, 2, 50),
            Step({}, 3, 50),
        )
    )


def _hand(side: str, place: tuple[float, ...], turn: tuple[float, ...], **fingers: float) -> Pose:
    """`place` is out, up and ahead; `turn` is pitch, yaw, roll and elbow."""
    joints = dict(zip(("out", "up", "ahead"), place, strict=True))
    joints |= dict(zip(("pitch", "yaw", "roll", "elbow"), turn, strict=True))
    return {**_on(side, joints), **_fingers(side, fingers.pop("curl", 0.1), **fingers)}


def _cast() -> Move:
    """The left hand winds a light up over the right palm; it is drawn back and thrown."""
    cup = {"curl": 0.12, "thumb": 0.1, "fold": 0.3, "hook": 0.25, "spread": 0.8}
    rake = {"curl": 0.3, "thumb": 0.3, "fold": 0.35, "hook": 0.4, "spread": 0.9}
    steps = [
        Step({}, 1, 50),
        Step(
            {
                **_hand("r", (0.20, -0.21, 0.36), (5, 5, 110, 40), curl=0.0, spread=1.0),
                **_hand("l", (0.23, -0.10, 0.40), (40, -10, 50, 20), curl=0.0, spread=1.0),
            },
            3,
            50,
        ),
    ]
    # out, up and ahead of the left hand, its yaw and roll, and the light: once around.
    circle = (
        (0.13, -0.045, 0.37, 30, 35, 0.35),
        (0.06, -0.035, 0.42, 55, 15, 0.60),
        (0.10, -0.060, 0.48, 40, 40, 0.80),
        (0.15, -0.090, 0.42, 20, 75, 1.00),
    )
    for i, (out, up, ahead, yaw, roll, glow) in enumerate(circle):
        under = (0.10 - 0.01 * i, -0.18 + 0.008 * i, 0.39)
        steps.append(
            Step(
                {
                    **_hand("r", under, (15 + 5 * i, 30, 135 + 12 * i, 5 + 6 * i), **cup),
                    **_hand("l", (out, up, ahead), (12, yaw, roll, 18), **(rake if i % 2 else cup)),
                    "glow_r": glow,
                },
                2,
                60,
            )
        )
    aim = _hand("l", (0.09, -0.12, 0.50), (55, 10, 40, 30), curl=0.05, spread=0.8)
    back = _hand("r", (0.21, -0.15, 0.27), (50, 15, 95, 60), **rake)
    pulled = _hand("l", (0.21, -0.19, 0.30), (20, 15, 80, 50), curl=0.75, thumb=0.8)
    push = _hand("r", (0.05, -0.13, 0.56), (72, 5, 8, 30), curl=0.0, spread=1.0)
    kick = _hand("r", (0.08, -0.08, 0.46), (100, 0, -5, 50), curl=0.18, spread=0.8)
    limp = _hand("r", (0.13, -0.13, 0.40), (35, 15, 15, 30), curl=0.35, thumb=0.3, fold=0.3)
    steps += [
        Step({**back, **aim, "glow_r": 1.1}, 3, 55),
        Step({**push, **pulled, "glow_r": 1.2, "cast_r": 0.05}, 2, 35),
        Step({**push, **pulled, "glow_r": 1.1, "cast_r": 1.0, "ahead_r": 0.58}, 3, 40),
        Step({**kick, **pulled}, 2, 50),
        Step(limp, 2, 60),
        Step({}, 3, 60),
    ]
    return Move(tuple(steps))


def _ripple(turn: float) -> Pose:
    """Fingers closing one after another, once for each turn."""
    curls = {n: 0.2 + 0.2 * np.cos(turn - 0.9 * i) for i, n in enumerate(FINGERS)}
    return {**curls, "thumb": 0.15 + 0.15 * np.cos(turn + 0.9)}


def _weave() -> Move:
    """Both hands roll around a light, one over it while the other is under it, with the palms
    always turned to it."""
    steps = []
    for i in range(WEAVE):
        pose: Pose = {"glow": 1.1 + 0.2 * np.sin(4 * np.pi * i / WEAVE)}
        for side, start in (("r", 0.0), ("l", np.pi)):
            turn = start + 2 * np.pi * i / WEAVE
            over, near = float(np.sin(turn)), float(np.cos(turn))
            joints = {
                "out": 0.125 - 0.025 * abs(over),
                "up": -0.125 + 0.06 * over,
                "ahead": 0.46 - 0.045 * near,
                "pitch": 35 - 22 * over,
                "yaw": 22 + 14 * abs(over),
                "roll": 88 - 58 * over,
                # Swung out further, it comes so near the eye that the arm looks like a cloak.
                "elbow": -12 - 10 * over,
                "fold": 0.35 + 0.15 * near,
                "spread": 0.6 + 0.3 * near,
                **_ripple(turn),
            }
            pose |= {n: float(v) for n, v in _on(side, joints).items()}
        steps.append(Step(pose, 1, 100))
    return Move(tuple(steps), loop=True)


def _idle(weapon: Weapon | None) -> Move:
    """Breathing, with the weight going from side to side. Bare hands flex as they do."""
    if weapon is not None:
        rest = rest_pose(weapon)
        moves = ((0.004, -0.007, -1.2, 1.5), (-0.003, -0.010, 0.6, -1.0))
        stirred = [
            {
                "w_out": rest["w_out"] + out,
                "w_up": rest["w_up"] + up,
                "w_pitch": rest["w_pitch"] + pitch,
                "w_roll": rest["w_roll"] + roll,
                "elbow_r": 5.0,
            }
            for out, up, pitch, roll in moves
        ]
    else:
        fist = {"up": -0.150, "ahead": 0.345, "roll": 48, "pitch": 24, "elbow": 24, "fold": 0.2}
        loose = {"up": -0.165, "ahead": 0.370, "roll": 22, "pitch": 36, "elbow": 8, "fold": 0.05}
        shut = {**fist, **{n: 0.8 for n in FINGERS}, "spread": 0.0}
        slack = {**loose, **{n: 0.2 + 0.06 * i for i, n in enumerate(FINGERS)}, "spread": 0.6}
        stirred = [
            {**_on("r", shut), **_on("l", slack)},
            {**_on("r", slack), **_on("l", shut)},
        ]
    return Move(
        (Step({}, 1, 120), Step(stirred[0], 4, 120), Step(stirred[1], 5, 120), Step({}, 3, 120)),
        loop=True,
    )


def _swing() -> Move:
    """Up over the right shoulder, then down across the view to the left."""
    wound = {"w_out": 0.25, "w_up": -0.06, "w_ahead": 0.36, "w_pitch": 22, "w_roll": -42}
    wound["elbow_r"] = 45
    high = {"w_out": 0.13, "w_up": -0.05, "w_ahead": 0.50, "w_pitch": -38, "w_roll": 28}
    low = {"w_out": -0.10, "w_up": -0.20, "w_ahead": 0.52, "w_pitch": -72, "w_roll": 82}
    past = {"w_out": -0.24, "w_up": -0.36, "w_ahead": 0.42, "w_pitch": -88, "w_roll": 112}
    return Move(
        (
            Step({}, 1, 50),
            Step(wound, 4, 55),
            Step(wound, 1, 90),
            Step(high, 2, 30),
            Step(low, 2, 30),
            Step(past, 2, 40),
            Step({"w_up": -0.55, "w_out": 0.12, "w_pitch": -40}, 2, 60),
            Step({}, 4, 55),
        )
    )


def _stab() -> Move:
    back = {"w_out": 0.17, "w_up": -0.17, "w_ahead": 0.30, "w_pitch": -70, "w_roll": 10}
    out = {"w_out": 0.05, "w_up": -0.12, "w_ahead": 0.62, "w_pitch": -86, "w_yaw": 6, "w_roll": 4}
    return Move(
        (Step({}, 1, 50), Step(back, 4, 55), Step(out, 2, 35), Step(out, 1, 110), Step({}, 5, 55))
    )


def _fire(weapon: Weapon) -> Move:
    rest = rest_pose(weapon)
    lift = {"pistol": 13, "rifle": 3, "shotgun": 9}[weapon.name]

    def kicked(share: float, **more: float) -> Pose:
        back = {
            "w_ahead": rest["w_ahead"] - 0.048 * share,
            "w_pitch": rest["w_pitch"] + lift * share,
        }
        return {**back, "trigger": 1, **more}

    shot = (Step({}, 1, 35), Step({"trigger": 1}, 1, 35), Step(kicked(0.5, flash=1.0), 1, 45))
    if not weapon.pumped:
        run = Step(kicked(1, action=1, flash=0.7), 1, 40)
        return Move((*shot, run, Step(kicked(0.6), 1, 45), Step({}, 3, 45)))
    tipped = {"w_roll": -14, "w_pitch": rest["w_pitch"] + 5, "w_up": rest["w_up"] + 0.01}
    return Move(
        (
            *shot,
            Step(kicked(1), 1, 60),
            Step({}, 3, 55),
            Step(tipped, 2, 50),
            Step({**tipped, "action": 1}, 2, 45),
            Step({**tipped, "action": 1}, 1, 60),
            Step(tipped, 2, 45),
            Step({}, 2, 55),
        )
    )


def _reload(weapon: Weapon) -> Move:
    """The left hand comes off, takes the magazine away, brings another and works the action."""
    rest = rest_pose(weapon)
    raised = rest["w_up"] + 0.055
    up = {"w_up": raised, "w_pitch": rest["w_pitch"] + 18, "w_roll": -18, "w_yaw": 14}
    base = {**up, "support": 0}
    out = {**base, "at_mag": 1, "mag_out": 1}
    gone = {**out, "at_mag": 0, "mag_gone": 1}
    racking = {**base, "at_mag": 1, "at_action": 1}
    return Move(
        (
            Step({}, 1, 50),
            Step({**base, "at_mag": 1}, 5, 50),
            Step({**base, "at_mag": 1, "mag_out": 0.25}, 1, 50),
            Step(out, 2, 45),
            Step(gone, 2, 60),
            Step(gone, 1, 220),
            Step(out, 2, 60),
            Step({**base, "at_mag": 1, "mag_out": 0.2}, 2, 50),
            Step({**base, "at_mag": 1, "w_up": raised + 0.012}, 1, 110),
            Step(racking, 4, 50),
            Step({**racking, "action": 1}, 2, 45),
            Step({**racking, "at_action": 0.75}, 1, 60),
            Step({}, 5, 50),
        )
    )


def _load_shells(weapon: Weapon) -> Move:
    """Two shells pushed into the underside, the left hand fetching each."""
    rest = rest_pose(weapon)
    # Once inside, a shell counts as gone, or it would come out with the hand.
    tipped = {
        "w_roll": -38,
        "w_pitch": rest["w_pitch"] + 14,
        "w_up": rest["w_up"] + 0.04,
        "mag_gone": 1,
    }
    empty = {**tipped, "support": 0, "mag_out": 1}
    near = {**empty, "at_mag": 1, "mag_out": 0.45, "mag_gone": 0}
    pushed = {**near, "mag_out": 0}
    shell = (
        Step(empty, 3, 50),
        Step(near, 3, 50),
        Step(pushed, 2, 50),
        Step({**pushed, "mag_gone": 1}, 1, 80),
    )
    return Move((Step({}, 1, 50), Step(tipped, 2, 50), *shell, *shell, Step({}, 4, 55)))


def built_in(weapon: Weapon | None) -> dict[str, Move]:
    """Every movement these hands know without being taught."""
    away: Pose = {"drop": 0.85}
    moves = {
        "raise": Move((Step(away, 1, 45), Step({}, 5, 45))),
        "lower": Move((Step({}, 1, 45), Step(away, 5, 45))),
        "idle": _idle(weapon),
    }
    if weapon is None:
        blows = {"punch": _punch("r"), "jab": _punch("l")}
        return {**moves, **blows, "cast": _cast(), "weave": _weave()}
    if weapon.mag is not None:
        load = _load_shells if weapon.pumped else _reload
        return {**moves, "fire": _fire(weapon), "reload": load(weapon)}
    moves["swing"] = _swing()
    return {**moves, "stab": _stab()} if weapon.name == "sword" else moves
