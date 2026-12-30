"""The hands command end to end, unpainted or with SDXL replaced by a stub."""

import argparse
import json

import numpy as np
import pytest
from PIL import Image
from scipy import ndimage

from sprite_bench import cli, handscli
from sprite_bench.comfy import Settings
from sprite_bench.evenlight import even_light
from sprite_bench.eyeview import Glow, draw_scene, eye_camera, glow_colors, see
from sprite_bench.firstperson import (
    HandsPlan,
    HandSprite,
    arm_briefs,
    arm_views,
    crop_box,
    export_hands,
    fit_paint,
    make_hand_sprites,
    paint_all,
    read_strip,
    run_hands,
    weapon_brief,
    weapon_views,
)
from sprite_bench.grasp import pose_scene, rest_pose
from sprite_bench.handscli import (
    add_hands,
    hands_command,
    move_list,
    screen_size,
    share,
    view_motion,
)
from sprite_bench.library import read_library
from sprite_bench.movefiles import held_weapon
from sprite_bench.painters import ART, Brief
from sprite_bench.viewmoves import WEAVE
from sprite_bench.weapons import WEAPONS

SMALL = (96, 54)


class StubComfy:
    def __init__(self):
        self.settings = Settings()
        self.images = []
        self.jobs = []

    def is_up(self):
        return True

    def put_image(self, image):
        self.images.append(image)
        return str(len(self.images) - 1)

    def run(self, job):
        self.jobs.append(job)
        depth = np.asarray(self.images[int(job.guide)])[..., 0]
        out = np.full((*depth.shape, 3), 220, np.uint8)
        out[depth > 0] = [40, 60, 160] if "weapon design" in job.prompt else [180, 110, 80]
        return Image.fromarray(out)


@pytest.fixture(autouse=True)
def elsewhere(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


def draw(holding, skins, **joints):
    weapon = held_weapon(holding)
    scene = pose_scene(weapon, {**rest_pose(weapon), **joints})
    return draw_scene(scene, eye_camera(192, 108), skins, np.array([0, 1.0, 0])), scene


@pytest.mark.parametrize("name", WEAPONS)
def test_painters_see_the_whole_arm_and_the_whole_weapon(name):
    for views in (arm_views(), weapon_views(name)):
        for view in views:
            edges = [view.mask[0], view.mask[-1], view.mask[:, 0], view.mask[:, -1]]
            assert view.mask.any() and not any(edge.any() for edge in edges)
            assert view.mask.shape[0] % 64 == view.mask.shape[1] % 64 == 0
    assert weapon_views("none") == []


def test_paint_lands_on_the_right_things(tmp_path):
    comfy = StubComfy()
    plan = HandsPlan("pistol")
    skins = paint_all(plan, Brief("an arm"), tmp_path, comfy)
    assert [len(s) for s in skins] == [2, 4]  # the weapon's other side is mirrored
    frame, scene = draw("pistol", skins)
    view, is_arm, _ = see(scene, eye_camera(192, 108))
    blue = frame[..., 2] > frame[..., 0]
    assert blue[view.mask & ~is_arm].mean() > 0.97 and blue[is_arm].mean() < 0.03
    assert (frame[..., 3] > 0.5).sum() == view.mask.sum()
    palm, back, weapon = comfy.jobs  # each side of the hand has its own words
    assert "the palm of an open" in palm.prompt and "fingernails" in palm.negative
    assert "the back of an open" in back.prompt and "extra fingers" in back.negative
    assert "skinless" in palm.negative and "skinless" in back.negative
    assert "pistol" in weapon.prompt and "hand" in weapon.negative


def test_light_shines_on_the_hand_and_the_flash_beyond_the_muzzle(tmp_path):
    skins = paint_all(HandsPlan(painter="flat"), Brief("x"), tmp_path, None)
    dark, _ = draw("none", skins)
    lit, _ = draw("none", skins, glow_r=1.0, roll_r=165)
    pure = (lit[..., 1] > 0.99) & (lit[..., 0] < 0.01)
    assert pure.sum() > 20 and not ((dark[..., 1] > 0.99) & (dark[..., 0] < 0.01)).any()
    skins = paint_all(HandsPlan("rifle", "flat"), Brief("x"), tmp_path, None)
    calm, _ = draw("rifle", skins)
    shot, _ = draw("rifle", skins, flash=1.0)
    assert (shot[..., 3] > 0.5).sum() > (calm[..., 3] > 0.5).sum() + 50
    assert Glow(np.zeros(3), 1.0, np.ones(3)).spiky is False
    assert glow_colors(np.array([0, 1.0, 0]))[[0, 2]].tolist() == [[1, 1, 1], [0, 1, 0]]


def test_an_arm_of_one_colour_still_looks_round():
    skins = [[(view, np.full((*view.mask.shape, 4), 0.5)) for view in arm_views()]]
    frame, _ = draw("none", skins)
    tone = frame[frame[..., 3] > 0.5][:, :3].mean(axis=1)
    low, high = np.percentile(tone, [5, 95])
    assert high > 2 * low


def test_an_earlier_arm_takes_up_another_weapon(tmp_path):
    brief, comfy = Brief("an arm"), StubComfy()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    paint_all(HandsPlan("sword"), brief, tmp_path / "a", comfy)
    again = HandsPlan("club", arm_from=tmp_path / "a")
    paint_all(again, brief, tmp_path / "b", comfy)
    assert len(comfy.jobs) == 4  # two sides of one arm, and two weapons
    before, after = (Image.open(tmp_path / f / "arm.png").tobytes() for f in "ab")
    assert before == after
    with pytest.raises(ValueError, match="shows something else"):
        read_strip(tmp_path / "a", "weapon.png", weapon_views("pistol"))
    with pytest.raises(ValueError, match="missing"):
        read_strip(tmp_path, "arm.png", arm_views())


def test_run_writes_cropped_sprites_with_their_place_on_the_screen(tmp_path):
    folder = tmp_path / "runs" / "one"
    plan = HandsPlan("none", "flat", ("raise", "weave"), SMALL, colors=16)
    sprites = run_hands(plan, Brief("x"), folder, None)
    offsets = json.loads((folder / "sprites/offsets.json").read_text(encoding="utf-8"))
    assert len(sprites) == len(offsets) == 6 + WEAVE
    for s in sprites:
        with Image.open(folder / "sprites" / s.file) as image:
            place = offsets[s.file]
            assert place["screen"] == list(SMALL)
            assert place["x"] + image.width <= SMALL[0]
            assert place["y"] + image.height <= SMALL[1]
    assert offsets[sprites[-1].file]["loop"] and not offsets[sprites[0].file]["loop"]
    assert (folder / "weave.gif").is_file() and "weave" in (folder / "index.html").read_text()
    with pytest.raises(ValueError, match="there is no 'fire'"):
        run_hands(HandsPlan("none", "flat", ("fire",)), Brief("x"), folder, None)


def test_more_hand_comes_into_view_as_it_is_raised(tmp_path):
    plan = HandsPlan("sword", "flat", ("raise",), SMALL)
    sprites = make_hand_sprites(plan, paint_all(plan, Brief("x"), tmp_path, None))
    shown = [int((s.frame[..., 3] > 0.5).sum()) for s in sprites]
    assert shown[0] < shown[-1] / 2


def test_an_empty_frame_becomes_one_clear_pixel(tmp_path):
    blank = np.zeros((54, 96, 4))
    assert crop_box(blank) == (0, 0, 1, 1)
    blank[10:12, 20:25, 3] = 1
    assert crop_box(blank) == (20, 10, 25, 12)
    export_hands(HandsPlan(screen=SMALL), [HandSprite("x", "A0.png", blank, 50, False)], tmp_path)
    assert (tmp_path / "x-frames.png").is_file()


def test_paint_is_kept_to_the_guide():
    view = arm_views()[0]
    frame = np.ones((*view.mask.shape, 4))
    frame[view.mask, :3] = [0.6, 0.2, 0.1]
    fitted = fit_paint(frame, view)
    assert ((fitted[..., 3] > 0.5) == view.mask).all()
    assert fitted[view.mask][:, :3].mean(axis=0) == pytest.approx([0.6, 0.2, 0.1], abs=0.05)


def test_a_bright_painted_rim_does_not_reach_the_hand():
    view = arm_views()[0]
    frame = np.full((*view.mask.shape, 4), 0.3)
    frame[..., 3] = view.mask  # comes cut out
    frame[view.mask, :3] = [0.9, 0.95, 1.0]
    inner = ndimage.binary_erosion(view.mask, iterations=6)
    frame[inner, :3] = [0.6, 0.2, 0.1]
    assert (fit_paint(frame, view)[view.mask][:, 2] > 0.5).mean() > 0.05
    assert (fit_paint(frame, view, rim=9)[view.mask][:, 2] > 0.5).mean() < 0.001


def test_a_painters_light_is_taken_out_but_markings_stay():
    views = arm_views()
    frames = []
    for view, light, side in zip(views, (1.0, 0.45), (1, -1), strict=True):
        lit = light * np.exp(0.6 * side * view.normal[..., 0])[..., None]
        frame = np.ones((*view.mask.shape, 4))
        frame[..., :3] = np.array([0.5, 0.3, 0.2]) * lit
        frame[500:520, :, :3] *= 0.3  # a dirty band around the arm
        frames.append(frame)
    even = even_light(frames, views)
    tones = []
    for frame, view in zip(even, views, strict=True):
        clean = view.mask.copy()
        clean[500:520] = False
        tones.append(frame[clean][:, 0].mean())
        assert frame[clean][:, 0].std() < 0.05
        band = view.mask & ~clean
        assert frame[band][:, 0].mean() < 0.6 * tones[-1]
    assert tones[0] == pytest.approx(tones[1], abs=0.02)
    assert 0.25 < tones[0] < 0.5


def test_evening_the_light_does_not_bleach_the_paint():
    views, frames = arm_views(), []
    for view, tone in zip(views, (0.3, 0.5), strict=True):
        frame = np.zeros((*view.mask.shape, 4))
        frame[view.mask] = [tone, tone * 0.7, tone * 0.5, 1]
        frame[700:800, :, :3] = tone * 1.8  # a glossy muscle, as grey as the lamp
        frames.append(frame)
    for frame, view in zip(even_light(frames, views), views, strict=True):
        skin = frame[view.mask]
        assert np.median(skin[:, 0]) == pytest.approx(0.387, abs=0.03)  # between the two
        gloss = frame[700:800][view.mask[700:800]]
        assert gloss[:, 0].mean() < 1.4 * np.median(skin[:, 0])
        assert (gloss[:, 0] / gloss[:, 2]).mean() > 1.25  # it was 1


def test_paint_over_the_guide_is_cut_along_it_whatever_its_colour(tmp_path):
    """Tanned skin on a beige background was cut away with it."""
    views = arm_views()
    sheet = np.concatenate([np.full((*v.mask.shape, 3), 0.7) for v in views], axis=1)
    sheet += np.random.default_rng(0).uniform(-0.02, 0.02, sheet.shape)
    path = tmp_path / "arm-raw.png"
    Image.fromarray((sheet * 255).astype(np.uint8)).save(path)
    frame = fit_paint(sheet[:, : views[0].mask.shape[1]], views[0], 9, traced=True)
    assert np.abs(frame[views[0].mask][:, :3] - 0.7).max() < 0.03
    plan = HandsPlan(painter="import")
    (skin,) = paint_all(plan, Brief("x", imports=(path,)), tmp_path, None)
    assert all(f[v.mask][:, 0].mean() == pytest.approx(0.7, abs=0.02) for v, f in skin)


def test_the_weapons_own_words_win(tmp_path):
    brief = Brief("a scaly arm")
    assert all("a scaly arm" in side.sheet for side in arm_briefs(brief))
    assert "golden" in weapon_brief(brief, HandsPlan("sword", looks="golden")).sheet
    assert "steel" in weapon_brief(brief, HandsPlan("sword")).sheet
    assert weapon_brief(brief, HandsPlan()) == brief


def test_command_line(tmp_path, monkeypatch, capsys):
    options = ["--holding", "pistol", "--painter", "flat", "--animations", "fire"]
    assert cli.main(["hands", *options, "--screen", "128x72", "--out", "runs/gun"]) == 0
    model = read_library(tmp_path / "runs")[0]
    assert model["kind"] == "hands" and not model["reusable"]
    assert not (tmp_path / "runs/gun/paintings").exists()  # `flat` needs no AI
    assert [a["name"] for a in model["animations"]] == ["fire"] and len(model["painted"]) == 2
    assert cli.main(["hands", "--animations", "moonwalk"]) == 1
    assert cli.main(["hands", "--import-arm", "none.png"]) == 1
    assert "moonwalk" in capsys.readouterr().err
    snap = {"loop": False, "keys": [{"pose": {"index_r": 0.8}, "hold": 80, "frames": 1}]}
    monkeypatch.setattr(handscli, "compose_view", lambda *_: snap)
    whole = handscli.HandsPlan
    monkeypatch.setattr(handscli, "HandsPlan", lambda *a: whole(*a, screen=SMALL))
    words = ["motion", "--subject", "beckons", "--save-as", "beckon", "--holding", "none"]
    assert cli.main([*words, "--out", "runs/words"]) == 0
    assert (tmp_path / "runs/motions/view/none/beckon.json").is_file()
    assert (tmp_path / "runs/words/beckon.gif").is_file()


def test_options():
    assert screen_size("320x200") == (320, 200)
    for wrong in ("big", "10x10"):
        with pytest.raises(argparse.ArgumentTypeError):
            screen_size(wrong)
    assert share("0.5") == 0.5
    for wrong in ("2", "-1", "much"):
        with pytest.raises(argparse.ArgumentTypeError):
            share(wrong)
    assert move_list("all") == () and move_list("a,b,a") == ("a", "b")
    parser = argparse.ArgumentParser()
    add_hands(parser)
    assert parser.parse_args([]).holding == "none"
    assert parser.parse_args([]).style == ART  # a brief's own default is the creatures' style
    assert callable(hands_command) and callable(view_motion)
