"""Custom movements: their files, their limits, and what the shipped ones look like."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sprite_bench.animate import frame_camera
from sprite_bench.gestures import (
    SHIPPED,
    check_name,
    find_animations,
    gesture_files,
    gestures_by_template,
    save_gesture,
)
from sprite_bench.guides import join, render, shaded_image
from sprite_bench.joints import joints_of, read_gesture
from sprite_bench.motion import NAMES, Key, animations, key_shapes
from sprite_bench.templates import TEMPLATES, half_extent

LOGS = Path(__file__).resolve().parents[1] / "logs"
NOD = {"loop": True, "keys": [{"hold": 100, "pose": {"nod": 20}}, {"pose": {}}]}


def center(shapes, part):
    return np.mean([e.center for e in shapes if e.part == part], axis=0)


def shipped(template, name):
    return find_animations(TEMPLATES[template], [name])[name]


def test_every_shipped_gesture_moves_its_body_and_stays_above_ground():
    for template in TEMPLATES.values():
        rest = key_shapes(template, Key())
        names = sorted(p.stem for p in (SHIPPED / template.kind).glob("*.json"))
        assert names or template.rig, template.kind  # a body from a file may have none yet
        for name, gesture in find_animations(template, names).items():
            moved = [key_shapes(template, key) for key in gesture.keys]
            for shapes in moved:
                assert [e.part for e in shapes] == [e.part for e in rest]
                assert min(e.center[1] - half_extent(e)[1] for e in shapes) > -1e-6
            far = max(
                np.abs(a.center - b.center).max()
                for shapes in moved
                for a, b in zip(shapes, rest, strict=True)
            )
            assert far > 0.1, name


def test_the_shipped_gestures_are_drawn_for_a_look():
    """Leaves `logs/gestures.png`: a row per gesture, from the front and from its right."""
    rows = []
    for name in ("humanoid", "brute", "quadruped", "floater"):
        template = TEMPLATES[name]
        for gesture in find_animations(template, gesture_files(template.kind, LOGS)).values():
            poses = [key_shapes(template, key) for key in gesture.keys]
            camera = frame_camera(poses, 70)
            views = [render(p, camera, angle) for angle in (0, 90) for p in poses]
            assert all(v.mask.any() for v in views)
            rows.append(join([shaded_image(v) for v in views]))
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    top = 0
    for row in rows:
        sheet.paste(row, (0, top))
        top += row.height
    LOGS.mkdir(exist_ok=True)
    sheet.save(LOGS / "gestures.png")


def test_a_wave_is_beside_the_head_and_swings_sideways():
    human = TEMPLATES["humanoid"]
    hands = [center(key_shapes(human, k), "hand_r") for k in shipped("humanoid", "wave").keys]
    shoulder = center(key_shapes(human, Key()), "shoulder_r")
    assert all(h[1] > shoulder[1] + 0.15 for h in hands)
    assert np.ptp([h[0] for h in hands]) > 0.12
    assert all(h[0] < shoulder[0] for h in hands)  # its own right side


def test_a_bow_lowers_the_head_and_a_cheer_leaves_the_ground():
    human = TEMPLATES["humanoid"]
    heads = [center(key_shapes(human, k), "head")[1] for k in shipped("humanoid", "bow").keys]
    assert min(heads) < heads[0] - 0.25
    lows = [
        min(e.center[1] - half_extent(e)[1] for e in key_shapes(human, k))
        for k in shipped("humanoid", "cheer").keys
    ]
    assert max(lows) > 0.1 and min(lows) == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("side", ["l", "r"])
def test_the_forearm_swings_outwards_on_either_side(side):
    human, sign = TEMPLATES["humanoid"], 1 if side == "l" else -1
    level = {f"arm_{side}": 0, f"arm_spread_{side}": 10, f"elbow_{side}": 90}
    inward, straight, outward = (
        sign * center(key_shapes(human, Key({**level, f"forearm_{side}": f})), f"hand_{side}")[0]
        for f in (-50, 0, 50)
    )
    assert inward < straight - 0.1 < outward - 0.2


@pytest.mark.parametrize("kind", sorted({t.kind for t in TEMPLATES.values()}))
def test_every_joint_offered_moves_something(kind):
    template = next(t for t in TEMPLATES.values() if t.kind == kind)
    rest = read_gesture({"keys": [{}]}, kind).keys[0]
    before = key_shapes(template, rest)
    for joint, (low, high, _) in joints_of(kind).items():
        after = key_shapes(template, Key({**rest.pose, joint: high or low}))
        moved = max(
            max(np.abs(a.center - b.center).max(), np.abs(a.axes - b.axes).max())
            for a, b in zip(before, after, strict=True)
        )
        assert moved > 0.01, joint


def test_joints_left_out_rest_as_when_standing():
    nod = read_gesture(NOD, "biped")
    assert nod.loop and [k.hold for k in nod.keys] == [100, 150]
    assert nod.keys[1].pose == TEMPLATES["humanoid"].poses["stand"]
    assert not read_gesture({"keys": [{}]}, "floater").loop


@pytest.mark.parametrize(
    ("keys", "said"),
    [
        (None, "1 to 16"),
        ([], "1 to 16"),
        ([{}] * 17, "1 to 16"),
        (["x"], "not a pose"),
        ([{"pose": []}], "not a pose"),
        ([{"pose": {"tail": 5}}], "no tail"),
        ([{"burst": 1}], "no burst"),
        ([{}, {"pose": {"nod": 300}}], "pose 2, nod"),
        ([{"pose": {"nod": float("nan")}}], "nod"),
        ([{"pose": {"nod": True}}], "nod"),
        ([{"lift": -1}], "lift"),
        ([{"hold": 1}], "hold"),
    ],
)
def test_a_bad_gesture_says_what_is_wrong(keys, said):
    with pytest.raises(ValueError, match=said):
        read_gesture({"keys": keys}, "biped")


def test_a_saved_gesture_is_found_by_its_own_kind_of_body(tmp_path):
    save_gesture(NOD, "biped", "nod-twice", tmp_path)
    path = save_gesture(NOD, "biped", "nod-twice", tmp_path)  # a second try replaces the first
    assert json.loads(path.read_text(encoding="utf-8")) == NOD
    known = gestures_by_template(tmp_path)
    assert "nod-twice" in known["brute"] and "wave" in known["brute"]
    assert "nod-twice" not in known["quadruped"]
    found = find_animations(TEMPLATES["brute"], ["nod-twice", "walk"], tmp_path)
    assert list(found) == ["nod-twice", "walk"]
    assert found["walk"] == animations(TEMPLATES["brute"])["walk"]
    with pytest.raises(ValueError, match="no animation 'nod-twice'"):
        find_animations(TEMPLATES["floater"], ["nod-twice"], tmp_path)


def test_a_broken_file_is_named_and_harms_no_other(tmp_path):
    save_gesture(NOD, "biped", "good", tmp_path)
    (tmp_path / "biped" / "bad.json").write_text("{")
    assert find_animations(TEMPLATES["humanoid"], ["good"], tmp_path)
    with pytest.raises(ValueError, match=r"bad\.json"):
        find_animations(TEMPLATES["humanoid"], ["bad"], tmp_path)
    with pytest.raises(ValueError, match="nod"):
        save_gesture({"keys": [{"pose": {"nod": 999}}]}, "biped", "wild", tmp_path)
    assert not (tmp_path / "biped" / "wild.json").exists()


@pytest.mark.parametrize("name", [*NAMES, "wave", "Wave", "../x", "", "a b", "x" * 25, "a\n"])
def test_names_that_are_taken_or_unsafe_are_refused(name):
    with pytest.raises(ValueError, match=r"movement|exists"):
        check_name(name)
    assert check_name("wave-shy2") == "wave-shy2"
