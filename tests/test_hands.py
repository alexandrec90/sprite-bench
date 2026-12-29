"""The sculpted arm, its jointed hand, and hands on weapons."""

import numpy as np
import pytest

from sprite_bench.grasp import (
    FINGERS,
    HAND_JOINTS,
    WEAPON_JOINTS,
    Scene,
    arm_figure,
    centred,
    free_hand,
    joints_of,
    pose_scene,
    rest_pose,
    weapon_figure,
)
from sprite_bench.gripsheet import ANGLES, CELL, grip_sheet
from sprite_bench.hands import (
    FORE,
    MIRROR,
    OPEN,
    SHOULDER,
    UPPER,
    Arm,
    Bones,
    Hand,
    finger_turns,
    load_arm,
    pose_arm,
    reach,
    rest_arm,
)
from sprite_bench.templates import Limb, break_up
from sprite_bench.weapons import UPRIGHT, WEAPONS, Hold, Weapon, ball, box, moved, rod

AT = np.array([-0.1, -0.1, 0.4])


def tip(fingers, name):
    """Where the end of a finger is, in the hand's own frame."""
    last = 3 * FINGERS.index(name) + 2
    bone = load_arm().fingers[FINGERS.index(name)]
    turns, places = finger_turns(fingers)
    return places[last] + turns[last] @ (bone[3] - bone[2])


def edges(points):
    faces = load_arm().faces
    return np.linalg.norm(points[faces] - points[np.roll(faces, 1, axis=1)], axis=2)


@pytest.mark.parametrize("name", FINGERS)
def test_each_finger_moves_alone(name):
    for other in FINGERS:
        apart = np.linalg.norm(tip({**OPEN, name: 1.0}, other) - tip(OPEN, other))
        assert (apart > 0.03) == (other == name)


def test_a_fist_closes_towards_the_palm_and_a_claw_keeps_its_knuckles_open():
    fist, claw = dict.fromkeys(FINGERS, 1.0), {**OPEN, "hook": 1.0}
    closed = tip(fist, "middle")
    assert 0 < closed[2] < 0.06 and closed[1] < 0.12
    assert closed[1] < tip(claw, "middle")[1] < tip(OPEN, "middle")[1]
    # The thumb folds over the fingers, not beside them.
    assert tip(fist, "thumb")[2] > closed[2] and tip(fist, "thumb")[0] < 0.02


def test_spreading_fans_the_fingers():
    width = [np.ptp([tip({**OPEN, "spread": s}, n)[0] for n in FINGERS[1:]]) for s in (0, 1)]
    assert width[1] > width[0] + 0.02


@pytest.mark.parametrize("wrist", [(-0.1, -0.1, 0.35), (0.2, 0, 1.4), tuple(SHOULDER + 0.01)])
def test_the_hand_always_arrives_and_bones_keep_their_length(wrist):
    shoulder, elbow = reach(SHOULDER, np.array(wrist))
    assert np.linalg.norm(elbow - shoulder) == pytest.approx(UPPER, abs=1e-6)
    assert np.linalg.norm(np.array(wrist) - elbow) == pytest.approx(FORE, abs=1e-6)


def test_the_elbow_swings_out_and_up_while_the_hand_stays():
    wrist = np.array([-0.1, -0.1, 0.35])
    down, out = (reach(SHOULDER, wrist, swing)[1] for swing in (0, 60))
    assert out[0] < down[0] - 0.02 and out[1] > down[1] + 0.02
    assert np.linalg.norm(wrist - out) == pytest.approx(FORE, abs=1e-6)
    palm = load_arm().weights[:, 2] > 0.999
    hands = [pose_arm(Hand(wrist, np.eye(3), OPEN, swing))[palm] for swing in (0, 60)]
    assert hands[0] == pytest.approx(hands[1])


def test_folding_bends_only_the_knuckles():
    folded, straight = (finger_turns({**OPEN, "fold": f})[0][3:6] for f in (1.0, 0.0))
    # Seen from the first bone of the index finger, the outer two have not moved.
    assert folded[0].T @ folded == pytest.approx(straight[0].T @ straight, abs=1e-6)
    assert tip({**OPEN, "fold": 1.0}, "index")[2] > tip(OPEN, "index")[2] + 0.04


@pytest.mark.parametrize("grip", [0, 0.5, 1])
def test_the_elbow_is_free_while_a_weapon_is_held(grip):
    sword = WEAPONS["sword"]
    rest = {**rest_pose(sword), "grip_r": grip}
    still, swung = (pose_scene(sword, {**rest, "elbow_r": e}).arms.points for e in (0, 50))
    fore = np.flatnonzero(load_arm().weights[:, 1] > 0.99)
    assert np.linalg.norm(still[fore] - swung[fore], axis=1).max() > 0.02


def test_the_file_holds_a_whole_arm():
    arm = load_arm()
    assert isinstance(arm, Arm) and arm.faces.max() == len(arm.points) - 1
    assert arm.weights.shape == (len(arm.points), 18)
    assert arm.weights.sum(axis=1) == pytest.approx(1)
    assert np.linalg.norm(arm.elbow) == pytest.approx(FORE, abs=0.003)
    assert np.linalg.norm(arm.elbow - arm.shoulder) == pytest.approx(UPPER, abs=0.01)
    # Muscular: a forearm at least 10 cm through at its thickest.
    skin, _ = rest_arm()
    fore = skin[(arm.weights[:, 1] > 0.9) & (skin[:, 1] < -0.1)]
    assert np.ptp(fore[:, 0]) > 0.10


def test_skin_follows_the_hand_without_tearing():
    turned = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    fist = pose_arm(Hand(AT, turned, dict.fromkeys(FINGERS, 1.0)))
    palm = load_arm().weights[:, 2] > 0.999
    assert fist[palm] == pytest.approx(AT + load_arm().points[palm] @ turned.T)
    assert edges(fist).max() < 0.03


@pytest.mark.parametrize("roll", [-60, 0, 60, 120, 200])
def test_the_forearm_twists_evenly_instead_of_wringing(roll):
    hand = free_hand({**rest_pose(None), "roll_r": roll}, "r")
    skin, arm = pose_arm(hand), load_arm()
    fore = arm.weights[:, 1] > 0.99
    inside = fore[arm.faces].all(axis=1)
    now, before = edges(skin)[inside], edges(arm.points)[inside]
    assert (now / before).max() < 2.2


def test_a_bent_elbow_has_a_frame_that_turns_right_handed():
    bones = Bones(np.zeros(3), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]))
    frame = bones.frame(bones.fore)
    assert np.linalg.det(frame) == pytest.approx(1)
    assert bones.twist(frame[:, 0]) == pytest.approx(0)
    assert bones.twist(bones.hinge) == pytest.approx(np.pi / 2)


def test_only_the_top_of_the_arm_is_left_unpainted():
    skin, painted = rest_arm()
    faces = load_arm().faces
    assert 0.6 < painted.mean() < 1
    assert skin[faces[painted]][..., 1].min() > skin[faces[~painted]][..., 1].min()
    figure = arm_figure()
    shown = figure.points[figure.faces]
    assert shown.max(axis=(0, 1)) == pytest.approx(-shown.min(axis=(0, 1)))


def test_hand_directions():
    pose = {**rest_pose(None), "pitch_r": 0, "yaw_r": 0, "roll_r": 0}
    thumb, ahead, palm = free_hand(pose, "r").turn.T
    assert thumb == pytest.approx([1, 0, 0])  # a right hand's thumb is on its left
    assert ahead == pytest.approx([0, 0, 1]) and palm == pytest.approx([0, -1, 0])
    assert free_hand({**pose, "pitch_r": 90}, "r").turn[:, 1] == pytest.approx([0, 1, 0])
    assert free_hand({**pose, "roll_r": 90}, "r").turn[:, 0] == pytest.approx([0, 1, 0])
    assert free_hand({**pose, "yaw_r": 90}, "r").turn[:, 1] == pytest.approx([1, 0, 0])


@pytest.mark.parametrize("weapon", WEAPONS.values(), ids=WEAPONS)
def test_weapons_are_the_same_on_both_sides(weapon):
    shapes = weapon_figure(weapon)
    assert sum(e.center[0] * e.radii.prod() for e in shapes) == pytest.approx(0, abs=1e-12)
    for hold in (weapon.main, weapon.support, weapon.mag, weapon.action):
        if hold is not None:
            assert np.linalg.det(hold.turn) == pytest.approx(1)
            assert hold.turn @ hold.turn.T == pytest.approx(np.eye(3), abs=1e-9)


def palm_of(scene, side):
    points = np.split(scene.arms.points, 2)["rl".index(side)]
    return points[load_arm().weights[:, 2] > 0.9].mean(axis=0)


def test_the_left_arm_mirrors_the_right():
    scene = pose_scene(None, rest_pose(None))
    right, left = np.split(scene.arms.points, 2)
    assert left == pytest.approx(right @ MIRROR)
    right, left = np.split(scene.arms.normals, 2)
    assert left == pytest.approx(right @ MIRROR)


@pytest.mark.parametrize("weapon", WEAPONS.values(), ids=WEAPONS)
def test_the_right_hand_follows_the_weapon_until_it_lets_go(weapon):
    rest = rest_pose(weapon)
    grip = np.array([-rest["w_out"], rest["w_up"], rest["w_ahead"]])
    assert np.linalg.norm(palm_of(pose_scene(weapon, rest), "r") - grip) < 0.06
    further = {**rest, "w_ahead": rest["w_ahead"] + 0.1}
    shift = palm_of(pose_scene(weapon, further), "r") - palm_of(pose_scene(weapon, rest), "r")
    assert shift == pytest.approx([0, 0, 0.1], abs=1e-3)
    free = palm_of(pose_scene(weapon, {**further, "grip_r": 0}), "r")
    assert free == pytest.approx(palm_of(pose_scene(weapon, {**rest, "grip_r": 0}), "r"))


@pytest.mark.parametrize("name", ["pistol", "rifle", "shotgun"])
def test_a_hand_wraps_round_the_grip_of_a_gun(name):
    """It used to lie flat against one side, and looked melted into the gun."""
    weapon = WEAPONS[name]
    hold = weapon.main
    grip = next(e for e in weapon.shapes if e.part == "grip")

    def beside_grip(point):
        there = hold.turn @ point + hold.wrist() - grip.center
        return grip.axes.T @ there

    thumb, middle = (beside_grip(tip(hold.fingers, n)) for n in ("thumb", "middle"))
    root = beside_grip(finger_turns(hold.fingers)[1][0])
    knuckle = beside_grip(finger_turns(hold.fingers)[1][3 * FINGERS.index("middle")])
    assert thumb[0] > grip.radii[0]  # along the left side
    assert knuckle[0] < -grip.radii[0]  # the back of the hand is on the right
    assert middle[2] > 0 and middle[0] > knuckle[0] + 0.02  # and the fingers come round
    assert root[2] < -grip.radii[2]  # with the root of the thumb behind it all


@pytest.mark.parametrize("name", ["pistol", "rifle", "shotgun"])
def test_the_left_hand_carries_the_magazine(name):
    weapon, rest = WEAPONS[name], rest_pose(WEAPONS[name])
    for out in (0, 1):
        scene = pose_scene(weapon, {**rest, "support": 0, "at_mag": 1, "mag_out": out})
        mags = [e.center for e in scene.shapes if e.part == "mag"]
        assert min(np.linalg.norm(palm_of(scene, "l") - m) for m in mags) < 0.09
    gone = pose_scene(weapon, {**rest, "mag_gone": 1})
    assert not any(e.part == "mag" for e in gone.shapes)
    assert len(gone.shapes) == len(gone.rest)


@pytest.mark.parametrize("name", ["pistol", "rifle"])
def test_the_left_hand_reaches_a_slide_from_below(name):
    """From above, the wrist bends like a knee and the forearm hides the gun."""
    hold = WEAPONS[name].action
    fingers, palm = hold.turn[:, 1], hold.turn[:, 2]
    assert hold.wrist()[1] < hold.at[1] - 0.05
    assert fingers[1] > 0.5 and abs(palm[1]) < 0.5
    assert np.linalg.det(hold.turn) == pytest.approx(1)


def test_the_pump_takes_the_supporting_hand_with_it():
    weapon = WEAPONS["shotgun"]
    rest = rest_pose(weapon)
    palms = [palm_of(pose_scene(weapon, {**rest, "action": a}), "l") for a in (0, 1)]
    assert palms[0][2] - palms[1][2] == pytest.approx(0.095, abs=0.005)
    back = moved(weapon, action=1)
    assert [e.part for e in back if e.center[2] < 0.21 and e.part == "action"] == ["action"]


def test_lights_sit_in_the_palms_and_between_them():
    pose = {**rest_pose(None), "glow_r": 1, "glow_l": 1, "glow": 1}
    (right, _), (left, _), (between, _) = pose_scene(None, pose).lights
    assert right[0] == pytest.approx(-left[0])
    assert between[0] == pytest.approx(0, abs=1e-9)
    thrown = pose_scene(None, {**pose, "cast_r": 1}).lights[0][0]
    assert thrown[2] > right[2] + 0.5
    flash = pose_scene(WEAPONS["pistol"], {**rest_pose(WEAPONS["pistol"]), "flash": 1})
    ahead = rest_pose(WEAPONS["pistol"])["w_ahead"]
    assert flash.muzzle is not None and flash.muzzle[0][2] > ahead + 0.1


def test_every_joint_has_a_rest_within_its_limits():
    assert joints_of(None) == HAND_JOINTS
    for weapon in (None, *WEAPONS.values()):
        joints, rest = joints_of(weapon), rest_pose(weapon)
        assert set(joints) == set(rest)
        assert (set(WEAPON_JOINTS) <= set(joints)) == (weapon is not None)
        for name, (low, high, _) in joints.items():
            assert low <= rest[name] <= high, name


def test_a_thicker_handle_keeps_the_wrist_further_away():
    thin, thick = (Hold((0, 0, 0), r).wrist() for r in (0.01, 0.03))
    assert thick - thin == pytest.approx(-0.02 * UPRIGHT[:, 2])


def test_a_new_weapon_needs_only_shapes_and_a_grip():
    handle = rod("stick", (0, 0, 0), 0.01, 0.4, 0)
    stick = Weapon("sword", "a stick", (handle,), Hold((0, 0, 0), 0.01))
    scene = pose_scene(stick, rest_pose(stick))
    assert isinstance(scene, Scene) and [e.part for e in scene.shapes] == ["stick"]


def test_the_grip_sheet_has_a_row_for_every_hold():
    wide = CELL * len(ANGLES)
    assert grip_sheet(WEAPONS["pistol"]).size == (wide, 3 * CELL)
    sheet = np.asarray(grip_sheet(WEAPONS["sword"])).astype(int)
    assert sheet.shape == (CELL, wide, 3)
    steel = sheet[..., 2] > sheet[..., 0] + 20
    assert 0.01 < steel.mean() < 0.3  # the weapon is told apart from the hand
    assert grip_sheet(None).size == (wide, 2 * CELL)


def test_a_tube_is_broken_into_as_many_pieces_as_asked():
    pieces = break_up([Limb("a", (0, -1, 0), (0, 1, 0), (0.1, 0.1), (0.1, 0.1), steps=5)])
    assert [e.center[1] for e in pieces] == pytest.approx([-1, -0.5, 0, 0.5, 1])


def test_figures_are_centred_but_keep_their_middle_plane():
    shapes = [box("a", (0.5, 1, 2), (0.1, 0.5, 0.1)), ball("b", (0.5, 2, 2), (0.1, 0.1, 0.1))]
    assert centred(shapes)[0].center == pytest.approx([0.5, -0.3, 0])
