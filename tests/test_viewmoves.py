"""First-person movements: built in, from files, and from words."""

import itertools
import json

import pytest

from sprite_bench import viewwords
from sprite_bench.choreographer import NoAnswer, clamp
from sprite_bench.grasp import joints_of, rest_pose
from sprite_bench.joints import read_number
from sprite_bench.movefiles import (
    HOLDING,
    check_move_name,
    find_moves,
    held_weapon,
    read_move,
    save_move,
)
from sprite_bench.playback import TRAIL, Frame, Move, Step, play
from sprite_bench.viewmoves import WEAVE, built_in
from sprite_bench.viewwords import compose_view, view_instructions, view_shape

SNAP = {"loop": False, "keys": [{"pose": {}}, {"pose": {"thumb_r": 1}, "frames": 2, "hold": 80}]}


@pytest.mark.parametrize("holding", HOLDING)
def test_built_in_movements_stay_within_the_joints(holding):
    weapon = held_weapon(holding)
    joints = joints_of(weapon)
    moves = built_in(weapon)
    assert {"raise", "lower", "idle"} < set(moves)
    for name, move in moves.items():
        for frame in play(move, weapon):
            assert set(frame.pose) == set(joints)
            for joint, value in frame.pose.items():
                assert joints[joint][0] <= value <= joints[joint][1], (name, joint)


@pytest.mark.parametrize("holding", HOLDING)
def test_movements_that_do_not_loop_end_where_the_next_can_start(holding):
    weapon = held_weapon(holding)
    for name, move in built_in(weapon).items():
        if not move.loop and name != "lower":
            assert play(move, weapon)[-1].pose == pytest.approx(rest_pose(weapon)), name


def test_a_reload_takes_the_left_hand_off_and_back():
    rifle = held_weapon("rifle")
    frames = [f.pose for f in play(built_in(rifle)["reload"], rifle)]
    assert frames[0]["support"] == frames[-1]["support"] == 1
    gone = [i for i, p in enumerate(frames) if p["mag_gone"] > 0.5]
    racked = [i for i, p in enumerate(frames) if p["action"] == 1]
    assert min(p["support"] for p in frames) == 0
    assert gone and racked and max(gone) < min(racked)
    # A new magazine appears only while the hand is low, never beside the weapon.
    assert frames[max(gone) + 1]["mag_out"] == 1


def test_play_fills_in_the_frames_between():
    move = Move((Step({"glow": 0.0}, 5), Step({"glow": 1.0}, 2, 40), Step({"glow": 0.0}, 4)))
    frames = play(move, None)
    assert isinstance(frames[0], Frame)
    assert [round(f.pose["glow"], 3) for f in frames] == [0, 0.5, 1, 0.844, 0.5, 0.156, 0]
    assert frames[1].hold == 40


def test_a_movement_flows_through_a_pose_on_its_way():
    move = Move((Step({"up_r": 0.0}), Step({"up_r": 0.1}, 3), Step({"up_r": 0.2}, 3)))
    ups = [f.pose["up_r"] for f in play(move, None)]
    steps = [b - a for a, b in itertools.pairwise(ups)]
    assert min(steps[2:4]) > max(steps[0], steps[-1])  # fastest there, not standing still


def test_fingers_trail_the_arm_and_arrive_with_it():
    there = {"up_r": 0.1, "little_r": 1.0, "index_r": 1.0}
    move = Move((Step({"up_r": 0.0, "little_r": 0.0, "index_r": 0.0}), Step(there, 6)))
    frames = [f.pose for f in play(move, None)]
    middle = frames[3]
    assert middle["up_r"] / 0.1 > middle["index_r"] > middle["little_r"] > 0
    assert frames[-1]["little_r"] == pytest.approx(1)
    assert TRAIL["little"] > TRAIL["index"] > TRAIL["roll"]


@pytest.mark.parametrize("name", ["cast", "weave", "punch", "jab"])
def test_both_whole_arms_take_part(name):
    """Fingers alone look as if they tickle the light."""
    frames = [f.pose for f in play(built_in(None)[name], None)]
    for side in "rl":
        for joint, far in {"up": 0.02, "ahead": 0.05, "roll": 20, "elbow": 10}.items():
            values = [pose[f"{joint}_{side}"] for pose in frames]
            assert max(values) - min(values) > far, (joint, side)


def test_a_loop_has_no_jump_where_it_starts_again():
    frames = [f.pose["up_r"] for f in play(built_in(None)["weave"], None)]
    assert len(frames) == WEAVE
    steps = [abs(a - b) for a, b in zip(frames, frames[1:] + frames[:1], strict=True)]
    assert steps[-1] <= max(steps[:-1]) * 1.01


def test_a_saved_movement_is_found_again_for_its_own_hands(tmp_path):
    path = save_move(SNAP, "none", "snap", tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == SNAP
    found = find_moves("none", ("snap", "punch"), tmp_path)
    assert list(found) == ["snap", "punch"]
    assert found["snap"].steps[1] == Step({"thumb_r": 1.0}, 2, 80)
    assert "snap" not in find_moves("none", (), tmp_path)
    with pytest.raises(ValueError, match="there is no 'snap'"):
        find_moves("sword", ("snap",), tmp_path)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"snap\.json"):
        find_moves("none", ("snap",), tmp_path)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "1 to 16 poses"),
        ({"keys": []}, "1 to 16 poses"),
        ({"keys": [3]}, "not a pose"),
        ({"keys": [{"pose": {"w_up": 0}}]}, "no w_up"),
        ({"keys": [{"pose": {"index_r": 4}}]}, "from -0.15 to 1"),
        ({"keys": [{"frames": 99}]}, "frames"),
    ],
)
def test_movements_the_hands_cannot_make_are_refused(data, message):
    with pytest.raises(ValueError, match=message):
        read_move(data, None)


def test_names():
    assert check_move_name("reload", "none") == "reload"
    for name in ("Bad Name", "punch"):
        with pytest.raises(ValueError, match=r"movement's name|already exists"):
            check_move_name(name, "none")
    with pytest.raises(ValueError, match="nothing called"):
        held_weapon("banana")
    with pytest.raises(ValueError, match="must be a number"):
        read_number("x", True, 0, 1)


@pytest.mark.parametrize("holding", HOLDING)
def test_claude_is_told_every_joint_of_these_hands(holding):
    joints = joints_of(held_weapon(holding))
    told = view_instructions(holding)
    assert all(f"- {joint}: " in told for joint in joints) and '"keys"' in told
    pose = view_shape(holding)["properties"]["keys"]["items"]["properties"]["pose"]
    assert set(pose["properties"]) == set(joints)


def test_claudes_bold_numbers_are_brought_back(monkeypatch):
    answer = {"loop": False, "keys": [{"hold": 1, "frames": 50, "pose": {"index_r": 9}}]}
    monkeypatch.setattr(viewwords, "ask_claude", lambda *_: answer)
    data = compose_view("snaps", "none")
    assert data["keys"] == [{"hold": 40, "frames": 8, "pose": {"index_r": 1}}]
    assert data["prompt"] == "snaps"
    assert clamp({"a": 5, "b": 5}, {"a": (0, 1, "")}) == {"a": 1, "b": 5}
    answer["keys"] = [{"hold": 1, "frames": 1, "pose": {"tail": 9}}]
    with pytest.raises(NoAnswer, match="no tail"):
        compose_view("wags", "none")
