"""Drawing a skin of triangles, and making the arm's from MakeHuman's files."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from sprite_bench.eyeview import AHEAD, eye_camera
from sprite_bench.guides import Camera, render
from sprite_bench.meshes import Skin, draw_skin, in_front, point_normals
from sprite_bench.templates import Ellipsoid

ROOT = Path(__file__).resolve().parents[1]
CUBE = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
SIDES = np.array(
    [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
)


@pytest.fixture(scope="module")
def make_arm():
    spec = importlib.util.spec_from_file_location("make_arm", ROOT / "scripts/make_arm.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def cube(half, at=(0, 0, 0), rest=None):
    points = CUBE * half + np.array(at)
    faces = np.concatenate([SIDES[:, [0, 1, 2]], SIDES[:, [0, 2, 3]]])
    normals = point_normals(points, faces)
    rest = points if rest is None else rest
    return Skin(faces, points, normals, rest, normals)


def test_normals_point_outwards():
    skin = cube(0.5)
    assert (np.einsum("pi,pi->p", skin.normals, skin.points) > 0.5).all()


@pytest.mark.parametrize("angle", [0, 45, 180])
def test_triangles_and_primitives_agree(angle):
    camera = Camera(64, 64, 20, 32)
    box = Ellipsoid("a", np.zeros(3), np.eye(3), np.full(3, 0.7), "box")
    view, _ = draw_skin(cube(0.7), camera, angle)
    same = render([box], camera, angle)
    both = view.mask & same.mask
    assert (view.mask ^ same.mask).sum() < 0.06 * same.mask.sum()
    assert view.depth[both] == pytest.approx(same.depth[both], abs=1e-6)
    assert view.position[both] == pytest.approx(same.position[both], abs=1e-6)


def test_an_eye_sees_surfaces_that_lead_away_as_they_are():
    camera = eye_camera(96, 54)
    where = np.array([0.1, -0.2, 0.7])
    box = Ellipsoid("a", where, np.eye(3), np.full(3, 0.15), "box")
    view, _ = draw_skin(cube(0.15, where), camera, AHEAD)
    same = render([box], camera, AHEAD)
    both = view.mask & same.mask
    assert both.sum() > 100
    assert view.position[both] == pytest.approx(same.position[both], abs=1e-6)


def test_paint_is_looked_up_where_the_skin_was():
    away = np.array([5.0, 0, 0])
    skin = cube(0.5, rest=CUBE * 0.5 + away)
    now, painted = draw_skin(skin, Camera(32, 32, 20, 16), 0)
    assert painted.position[now.mask] == pytest.approx(now.position[now.mask] + away)


def test_what_is_behind_the_eye_or_off_the_screen_is_left_out():
    camera = eye_camera(96, 54)
    assert not draw_skin(cube(0.1, (0, 0, -1)), camera, AHEAD)[0].mask.any()
    assert not draw_skin(cube(0.1, (9, 0, 1)), camera, AHEAD)[0].mask.any()


def test_the_nearer_of_two_things_is_seen():
    camera = Camera(32, 32, 10, 16)
    small, _ = draw_skin(cube(0.3, (0, 0, 1)), camera, 0)
    large, _ = draw_skin(cube(1.0, (0, 0, -1)), camera, 0)
    both, first = in_front(small, large)
    assert (first == small.mask).all() and (both.mask == large.mask).all()
    assert both.depth[16, 16] == pytest.approx(1.3) and both.depth[16, 8] == pytest.approx(0)
    hidden, first = in_front(large, small)
    assert not first[small.mask].any() and (hidden.depth == both.depth).all()


def test_smoothing_rounds_a_cube_but_keeps_a_cut_edge(make_arm):
    values = np.hstack([CUBE, np.eye(8)])
    out, quads = make_arm.smooth(values, SIDES, 3)
    assert len(out) == 8 + 12 + 6 and len(quads) == 24
    assert np.linalg.norm(out[:8, :3], axis=1).max() < 1.5
    assert out[:, 3:].sum(axis=1) == pytest.approx(1)
    opened, _ = make_arm.smooth(values, SIDES[1:], 3)
    assert opened[:4, :3] == pytest.approx(CUBE[:4])


def test_reading_makehumans_files(make_arm):
    points, faces = make_arm.read_mesh("v 0 1 2\ng body\nf 1/1 2/2 3/3 4/4\ng joint-a\nf 5 6 7 8\n")
    assert points == [[0, 1, 2]] and faces == [[0, 1, 2, 3]]
    assert make_arm.read_shape("# note\n7 .5 0 -1\n") == {7: [0.5, 0, -1]}
    turn = make_arm.hand_frame(*np.array([[0, 0, 0], [1, 2, 0], [0, 2, 0], [-1, 2, 0]], float))
    assert turn == pytest.approx(np.eye(3))


def test_thickening_leaves_the_axis_and_the_length(make_arm):
    points = np.array([[0, 0.5, 0], [1.0, 0.5, 0]])
    pulls = np.zeros((2, len(make_arm.BONES)))
    pulls[:, 1] = 1
    bones = [(np.zeros(3), np.array([0, 1.0, 0]))] * len(make_arm.BONES)
    thick = make_arm.thicken(points, pulls, bones, 1.0)
    assert thick[0] == pytest.approx(points[0])
    assert thick[1] == pytest.approx([make_arm.GIRTH["fore"], 0.5, 0])
    assert make_arm.thicken(points, pulls, bones, 0.0) == pytest.approx(points)


def test_cords_stand_out_in_the_middle_of_a_bone_and_nowhere_else(make_arm):
    turn = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    ends = np.zeros(3), np.array([0, 1.0, 0])

    def across(height, pull):
        ring = np.stack([np.cos(turn), np.full(120, height), np.sin(turn)], axis=1)
        out = make_arm.cords(ring, np.full(120, pull), ends, 6, 0.1)
        assert out[:, 1] == pytest.approx(ring[:, 1])
        return np.hypot(out[:, 0], out[:, 2])

    wide = across(0.4, 1.0)
    assert 0.07 < np.ptp(wide) < 0.11
    ridges = (wide > np.roll(wide, 1)) & (wide >= np.roll(wide, -1))
    assert ridges.sum() == 6
    assert across(1.0, 1.0) == pytest.approx(1) and across(0.4, 0.0) == pytest.approx(1)
    assert len(make_arm.CORDS) == 2


def stand_in(folder, make_arm):
    """A body of one tube per bone, in the files' own formats."""
    bones = [b for group in make_arm.BONES.values() for b in group]
    points, faces, rig, pull = [], [], {"bones": {}, "joints": {}}, {}
    for i, bone in enumerate(bones):
        first = len(points)
        spot = np.array([-i * 0.7, (i * 37 % 11) * 0.5, (i * 17 % 7) * 0.5])
        points += (CUBE * 0.2 + spot).tolist()
        faces += (SIDES + first).tolist()
        rig["bones"][f"{bone}.R"] = {"head": f"{bone}h", "tail": f"{bone}t"}
        rig["joints"] |= {
            f"{bone}h": list(range(first, first + 4)),
            f"{bone}t": list(range(first + 4, first + 8)),
        }
        pull[f"{bone}.R"] = [[first + k, 1.0] for k in range(8)]
    lines = [f"v {x} {y} {z}" for x, y, z in points] + ["g body"]
    lines += ["f " + " ".join(str(c + 1) for c in face) for face in faces]
    texts = {
        make_arm.MESH: "\n".join(lines),
        make_arm.RIG: json.dumps(rig),
        make_arm.WEIGHTS: json.dumps({"weights": pull}),
        **dict.fromkeys(make_arm.SHAPES, "# nothing\n0 0 0 0\n"),
    }
    for name, text in texts.items():
        (folder / Path(name).name).write_text(text, encoding="utf-8")


def test_the_script_writes_what_the_arm_is_loaded_from(make_arm, tmp_path, monkeypatch, capsys):
    stand_in(tmp_path, make_arm)
    monkeypatch.setattr(make_arm.urllib.request, "urlopen", lambda *_: pytest.fail("downloads"))
    make_arm.fetch(tmp_path)  # everything is there already
    out = tmp_path / "arm.npz"
    assert make_arm.main(["--source", str(tmp_path), "--out", str(out), "--muscle", "0.5"]) == 0
    assert "faces" in capsys.readouterr().out
    with np.load(out) as arm:
        assert arm["fingers"].shape == (5, 4, 3) and arm["weights"].shape[1] == 18
        assert arm["faces"].max() < len(arm["points"])
    names = {"points", "faces", "weights", "fingers", "elbow", "shoulder"}
    assert set(make_arm.make_arm(tmp_path, 1.0)) == names
