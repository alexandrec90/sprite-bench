"""Bodies from files: how they are read, how their joints turn, and how they walk."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sprite_bench import cli
from sprite_bench.guides import render_all
from sprite_bench.keys import Animation
from sprite_bench.look import draw_body, moving, standing, tinted
from sprite_bench.motion import Key, animations, key_shapes
from sprite_bench.rig import Joint, Part, Placed, Rig, about_axis, place, read_rig, stride_poses
from sprite_bench.templates import BODIES, TEMPLATES, half_extent, read_bodies, read_body

LOGS = Path(__file__).resolve().parents[1] / "logs"
RIGGED = [t.name for t in TEMPLATES.values() if t.rig is not None]
BUG = {
    "about": "a ball on two legs",
    "parts": {
        "body": {"at": [0, 1, 0], "size": [0.3, 0.3, 0.3]},
        "leg": {
            "parent": "body",
            "mirror": True,
            "from": [0.2, 0.9, 0],
            "to": [0.2, 0.5, 0.1],
            "radius": [0.08, 0.06],
        },
        "leg_end": {
            "parent": "leg",
            "mirror": True,
            "from": [0.2, 0.5, 0.1],
            "to": [0.2, 0.05, 0],
            "radius": [0.06, 0.04],
        },
    },
    "joints": {
        "swing": {"part": "leg", "turn": [-1, 0, 0], "range": [-60, 60], "does": "forward"},
        "out": {"part": "leg", "turn": [0, 0, 1], "range": [0, 60], "does": "outwards"},
        "bend": {"part": "leg_end", "turn": [1, 0, 0], "range": [-20, 90], "does": "back"},
        "rise": {"part": "body", "move": [0, 1, 0], "range": [0, 1], "does": "up"},
    },
    "animations": {
        "walk": {
            "stride": 0.3,
            "legs": [
                {"foot": "leg_end", "joints": ["swing", "bend"], "height": 0.1, "lands": [0, 4]}
            ],
        },
        "attack": {"keys": [{"pose": {"out_l": 40}}]},
        "pain": {"keys": [{"pose": {"rise": 0.1}}]},
        "death": {"keys": [{}, {"roll": 45}, {"roll": 90}]},
    },
}


def changed(**parts):
    """The body with some of its entries replaced, or dropped when None."""
    data = copy.deepcopy(BUG)
    for path, value in parts.items():
        *outer, last = path.split("__")
        at = data
        for step in outer:
            at = at[step]
        if value is None:
            del at[last]
        else:
            at[last] = value
    return data


def end_of(rig, pose, part):
    return next(p.b for p in place(rig, pose) if p.part.name == part)


@pytest.fixture
def bug(monkeypatch):
    template = read_body("bug", copy.deepcopy(BUG))
    monkeypatch.setitem(TEMPLATES, "bug", template)
    return template


def test_a_mirrored_part_and_its_joints_come_in_pairs():
    rig = read_rig(BUG)
    assert [p.name for p in rig.parts] == ["body", "leg_l", "leg_r", "leg_end_l", "leg_end_r"]
    paired = {f"{joint}_{side}" for joint in ("bend", "out", "swing") for side in "lr"}
    assert set(rig.joints) == {"rise", *paired}
    for pose in ({"swing": 30, "bend": 20}, {"out": 40}, {"swing": -20, "out": 10}):
        both = {f"{n}_{side}": v for n, v in pose.items() for side in "lr"}
        left, right = (end_of(rig, both, f"leg_end_{side}") for side in "lr")
        assert left == pytest.approx(right * [-1, 1, 1])


def test_joints_turn_the_way_they_say_and_carry_what_hangs_from_them():
    rig = read_rig(BUG)
    rest = end_of(rig, {}, "leg_end_l")
    assert end_of(rig, {"swing_l": 30}, "leg_end_l")[2] > rest[2] + 0.2
    assert end_of(rig, {"out_l": 30}, "leg_end_l")[0] > rest[0] + 0.2
    assert end_of(rig, {"out_l": 30}, "leg_end_r") == pytest.approx(rest * [-1, 1, 1])
    assert end_of(rig, {"rise": 0.5}, "leg_end_l") == pytest.approx(rest + np.array([0, 0.5, 0]))


@pytest.mark.parametrize(
    ("parts", "said"),
    [
        ({"about": None}, "about"),
        ({"parts": {}}, "1 to 60"),
        ({"parts__body__size": [0.3, 0.3]}, "size must be 3 numbers"),
        ({"parts__body__size": [0.3, 0.3, float("nan")]}, "size must be"),
        ({"parts__body__at": [0.1, 1, 0]}, "off the middle"),
        ({"parts__body__colour": "red"}, "no use for colour"),
        ({"parts__leg__to": None}, "lacks to"),
        ({"parts__leg__to": [0.2, 0.9, 0]}, "same spot"),
        ({"parts__leg__parent": "tail"}, "must come before"),
        ({"parts__leg_end__mirror": False, "parts__leg_end__from": [0, 1, 0]}, "off the middle"),
        ({"joints": {}}, "joints"),
        ({"joints__swing__part": "arm"}, "not a part"),
        ({"joints__swing__turn": [0, 0, 0]}, "points nowhere"),
        ({"joints__swing__range": [10, 60]}, "include 0"),
        ({"cell": "round"}, "cell must be"),
        ({"looks": "scary"}, "no use for looks"),
        ({"animations": None}, "animations"),
    ],
)
def test_a_bad_body_says_what_is_wrong(parts, said):
    with pytest.raises(ValueError, match=said):
        read_body("bug", changed(**parts))


def test_a_body_without_a_middle_is_refused():
    data = changed()
    data["parts"] = {"blob": data["parts"]["body"]}
    with pytest.raises(ValueError, match="torso or body"):
        read_rig(data)


@pytest.mark.parametrize(
    ("parts", "said"),
    [
        ({"animations__pain": None}, "needs the animations"),
        ({"animations__attack__keys": [{"pose": {"nod": 3}}]}, "attack: pose 1: a bug has no nod"),
        ({"animations__attack__keys": [{"pose": {"bend_l": 99}}]}, "bend_l must be"),
        ({"animations__walk__stride": 3}, "cannot reach"),
        ({"animations__walk__sway": {"hips": 3}}, "sways hips"),
    ],
)
def test_a_bad_movement_in_a_body_is_named(monkeypatch, parts, said):
    template = read_body("bug", changed(**parts))
    monkeypatch.setitem(TEMPLATES, "bug", template)
    with pytest.raises(ValueError, match=said):
        animations(template)


def test_blood_is_added_to_a_body_from_a_file(bug):
    known = animations(bug)
    assert known["walk"].loop and len(known["walk"].keys) == 8
    assert known["pain"].keys[0].torn and known["pain"].keys[0].bleed
    death = known["death"]
    assert not death.rotations and all(k.torn for k in death.keys)
    assert death.keys[-1].pool > death.keys[0].pool == 0 and death.keys[-1].bleed == 0


def feet_through_the_walk(template):
    """Where the end of each foot is at every step: step, foot, axis."""
    names = [leg["foot"] + side for leg in template.moves["walk"]["legs"] for side in ("_l", "_r")]
    poses = stride_poses(template.rig, template.moves["walk"])
    return np.array([[end_of(template.rig, pose, foot) for foot in names] for pose in poses])


@pytest.mark.parametrize("name", ["bug", "spider"])
def test_planted_feet_go_straight_back_at_one_pace(bug, name):
    template = TEMPLATES[name]
    feet = feet_through_the_walk(template)
    floor = feet[..., 1].min()
    down = feet[..., 1] < floor + 0.03
    assert (down.sum(axis=1) >= feet.shape[1] / 2).all()  # half of them always hold it up
    assert (~down).any(axis=0).all()  # and each is lifted in turn
    pace = template.moves["walk"]["stride"] / 4
    for step in range(8):
        both = down[step] & down[(step + 1) % 8]
        moved = feet[(step + 1) % 8][both] - feet[step][both]
        assert moved == pytest.approx(np.tile([0, 0, -pace], (both.sum(), 1)), abs=0.04)


def test_only_proportions_change_in_a_body_like_another():
    goblin = TEMPLATES["goblin"]
    assert goblin.kind == "biped" and goblin.rig is None

    def tall(template):
        return max(e.center[1] + half_extent(e)[1] for e in key_shapes(template, Key()))

    assert tall(goblin) < 0.85 * tall(TEMPLATES["humanoid"])
    for wrong, said in (
        ({"like": "spider"}, "two-legged"),
        ({"build": {"horns": 2}}, "no proportion"),
        ({"build": {"head": 9}}, "head must be"),
        ({"build": {"chest": 0.2}}, "two numbers"),
        ({"weight": "heavy"}, "weight"),
    ):
        with pytest.raises(ValueError, match=said):
            read_body("x", {"like": "humanoid", **wrong})


def test_longer_legs_and_a_bigger_head_do_not_break_the_body():
    build = {"leg_length": 0.7, "head": 0.28, "torso": 0.5}
    shapes = key_shapes(read_body("x", {"like": "humanoid", "build": build}), Key())
    head = next(e for e in shapes if e.part == "head")
    chest = max(e.center[1] for e in shapes if e.part.startswith("shoulder"))
    assert head.center[1] > chest + 0.25
    assert min(e.center[1] - half_extent(e)[1] for e in shapes) == pytest.approx(0)


def test_a_broken_file_is_named(tmp_path):
    (tmp_path / "blob.json").write_text(json.dumps(BUG), encoding="utf-8")
    assert list(read_bodies(tmp_path)) == ["blob"]
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.json"):
        read_bodies(tmp_path)
    (tmp_path / "bad.json").unlink()
    (tmp_path / "brute.json").write_text(json.dumps(BUG), encoding="utf-8")
    with pytest.raises(ValueError, match="built in"):
        read_bodies(tmp_path)


def test_a_joint_turns_its_part_about_the_pivot_by_the_right_hand_rule():
    assert about_axis(np.array([0, 0, 1]), np.pi / 2) @ [1, 0, 0] == pytest.approx([0, 1, 0])
    zero, up = np.zeros(3), np.array([0, 1.0, 0])
    arm = Part("body", "", pivot=up, a=up, b=up + np.array([1, 0, 0]), radius=(0.1, 0.1))
    rig = Rig("a stick", (arm,), {"raise": Joint("body", np.array([0, 0, 1.0]), None, 0, 90, "")})
    (placed,) = place(rig, {"raise": 90})
    assert isinstance(placed, Placed) and placed.a == pytest.approx(up)
    assert placed.b == pytest.approx([0, 2, 0]) and zero == pytest.approx(rig.parts[0].pivot - up)


def test_a_look_shows_eight_angles_standing_and_one_picture_per_pose(bug):
    shapes = key_shapes(bug, Key())
    view = render_all(shapes, (80, 80), (0,))[0]
    assert tinted(view, shapes).size == (80, 80)
    assert standing(bug).width % 8 == 0
    turning = Animation((Key(), Key({"rise": 0.5})))
    frames = moving(bug, turning)
    assert len(frames) == 2 and frames[0].size == frames[1].size
    single = moving(bug, Animation(turning.keys, rotations=False))
    assert single[0].width * 4 == frames[0].width


def test_every_file_is_a_body():
    assert {p.stem for p in BODIES.glob("*.json")} <= set(TEMPLATES)
    assert {"spider", "flying-eye"} <= set(RIGGED)


def test_the_look_command_draws_a_body(tmp_path, capsys):
    command = ["look", "--template", "goblin", "--animations", "pain,wave", "--out", str(tmp_path)]
    assert cli.main(command) == 0
    assert "wave.gif" in capsys.readouterr().out
    with Image.open(tmp_path / "wave.gif") as gif:
        assert gif.n_frames == 4
    pixels = np.asarray(Image.open(tmp_path / "stand.png")).astype(int)
    blue, orange = pixels[..., 2] - pixels[..., 0] > 20, pixels[..., 0] - pixels[..., 2] > 20
    # From the front its left side is on the viewer's right.
    front = pixels.shape[1] // 8
    assert np.nonzero(blue[:, :front])[1].mean() > np.nonzero(orange[:, :front])[1].mean()


@pytest.mark.parametrize("name", RIGGED)
def test_bodies_from_files_are_drawn_for_a_look(name):
    """Leaves `logs/look/<name>/`, which is how a person judges a body."""
    made = draw_body(name, ("walk", "attack", "pain", "death"), LOGS / "look" / name)
    assert all(path.stat().st_size > 1000 for path in made)
