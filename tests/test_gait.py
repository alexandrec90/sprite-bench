"""Walk cycles and attacks: the whole body moves, and the feet stay on the ground."""

import numpy as np
import pytest

from sprite_bench.gait import (
    BIPED_ATTACK,
    STAND,
    STEPS,
    biped_walk,
    numbered,
    quadruped_legs,
    quadruped_walk,
)
from sprite_bench.motion import ATTACK_TIMING, Key, animations, key_shapes
from sprite_bench.templates import TEMPLATES, half_extent


def center(shapes, part):
    return np.mean([e.center for e in shapes if e.part == part], axis=0)


def bottom(shapes, part):
    return min(e.center[1] - half_extent(e)[1] for e in shapes if e.part == part)


def swapped(pose):
    """The mirror image: sides exchanged, and turns to one side made turns to the other."""
    out = {}
    for name, value in pose.items():
        if name.endswith(("_l", "_r")):
            out[name[:-1] + ("r" if name.endswith("l") else "l")] = value
        else:
            flips = name in ("sway", "twist", "bend", "hip_turn", "hip_tilt")
            out[name] = -value if flips else value
    return out


def test_second_half_of_the_walk_mirrors_the_first():
    walk = biped_walk()
    assert len(walk) == STEPS
    for i in range(STEPS // 2):
        assert walk[i + STEPS // 2] == pytest.approx(swapped(walk[i]))


def test_heavier_walkers_sway_more():
    light, heavy = (max(p["sway"] for p in biped_walk(w)) for w in (1, 1.7))
    assert heavy == pytest.approx(1.7 * light)


def test_numbered_counts_from_one():
    assert numbered("walk", [STAND, {}]) == {"walk1": STAND, "walk2": {}}


@pytest.mark.parametrize("name", ["humanoid", "hunched", "brute"])
def test_walking_moves_chest_hips_and_head_not_only_the_limbs(name):
    template = TEMPLATES[name]
    frames = [key_shapes(template, k) for k in animations(template)["walk"].keys]
    heads = np.array([center(f, "head") for f in frames])
    assert np.ptp(heads[:, 1]) > 0.02  # bobs
    assert np.ptp(heads[:, 0]) > 0.02  # sways
    leads = [center(f, "shoulder_l")[2] - center(f, "shoulder_r")[2] for f in frames]
    assert max(leads) > 0.03
    assert min(leads) < -0.03


def test_arms_swing_against_the_legs():
    template = TEMPLATES["humanoid"]
    stride = key_shapes(template, animations(template)["walk"].keys[0])
    assert center(stride, "foot_l")[2] > center(stride, "foot_r")[2] + 0.3
    assert center(stride, "hand_r")[2] > center(stride, "hand_l")[2] + 0.3


def test_paint_turns_with_a_twisting_chest():
    shapes = key_shapes(TEMPLATES["humanoid"], Key({**STAND, "twist": 40}))
    torso = [e for e in shapes if e.part == "torso"]
    turned = [np.degrees(np.arctan2(e.axes[2, 0], e.axes[0, 0])) for e in torso]
    assert turned[0] == pytest.approx(0, abs=1)
    assert turned[-1] == pytest.approx(40, abs=1)
    assert np.all(np.diff(turned) > -1e-6)


def test_attack_coils_then_lunges_and_strikes_fast():
    assert len(BIPED_ATTACK) == len(ATTACK_TIMING)
    template = TEMPLATES["humanoid"]
    frames = [key_shapes(template, k) for k in animations(template)["attack"].keys]
    claw = np.array([center(f, "hand_r") for f in frames])
    head = np.array([center(f, "head") for f in frames])
    coil, hit = 1, 3
    assert claw[coil, 1] > head[coil, 1]
    assert claw[hit, 2] > claw[coil, 2] + 0.5
    assert claw[hit, 1] < claw[coil, 1] - 0.5
    assert head[hit, 2] > head[coil, 2] + 0.25
    assert min(ATTACK_TIMING) == ATTACK_TIMING[2]
    assert max(ATTACK_TIMING) == ATTACK_TIMING[1]


def test_quadruped_always_has_two_feet_down_and_lifts_each_in_turn():
    template = TEMPLATES["quadruped"]
    feet = ("front_foot_l", "front_foot_r", "rear_foot_l", "rear_foot_r")
    heights = []
    for pose in quadruped_walk():
        shapes = key_shapes(template, Key(pose))
        heights.append([bottom(shapes, f) for f in feet])
    down = np.array(heights) < 0.07
    assert (down.sum(axis=1) >= 2).all()
    assert (~down).any(axis=0).all()


def test_quadruped_legs_pair_up():
    pose = quadruped_legs(30, 60, -20, 10)
    assert pose["front_l_knee"] == pose["front_r_knee"] == 60
    assert (pose["front_l"] + pose["front_r"]) / 2 == 30
    assert (pose["rear_l"] + pose["rear_r"]) / 2 == -20


def test_floater_hovers_and_opens_its_mouth():
    template = TEMPLATES["floater"]
    known = animations(template)
    lows = [
        min(e.center[1] - half_extent(e)[1] for e in key_shapes(template, k))
        for k in known["walk"].keys
    ]
    assert min(lows) >= 0
    assert np.ptp(lows) > 0.05

    def gape(key):
        shapes = key_shapes(template, Key(key.pose))
        return center(shapes, "eye")[1] - center(shapes, "jaw")[1]

    gapes = [gape(k) for k in known["attack"].keys]
    assert gapes[2] == max(gapes) > min(gapes) + 0.05
