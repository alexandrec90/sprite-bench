"""The animate command end to end, with SDXL replaced by a stub."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from sprite_bench import animate, cli
from sprite_bench.animate import (
    Plan,
    Sprite,
    draw_animation,
    draw_key,
    export_animations,
    frame_camera,
    frame_labels,
    make_sprites,
    preview,
    read_painting,
    run_animate,
)
from sprite_bench.bench import make_views
from sprite_bench.comfy import Settings
from sprite_bench.finish import on_backdrop
from sprite_bench.guides import render, render_all
from sprite_bench.library import read_record, write_record
from sprite_bench.motion import NAMES, Key, animations, key_shapes
from sprite_bench.painters import Brief, paint_flat
from sprite_bench.skin import make_skin
from sprite_bench.templates import TEMPLATES


class StubComfy:
    def __init__(self):
        self.settings = Settings()
        self.images = {}
        self.jobs = []

    def is_up(self):
        return True

    def put_image(self, image):
        self.images[str(len(self.images))] = image
        return str(len(self.images) - 1)

    def run(self, job):
        self.jobs.append(job)
        depth = np.asarray(self.images[job.guide])[..., 0]
        out = np.full((*depth.shape, 3), 220, np.uint8)
        out[depth > 0] = [150, 20, 20] if "gore" in job.prompt else [90, 90, 40]
        return Image.fromarray(out)


@pytest.fixture(autouse=True)
def small_cells(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    small = replace(TEMPLATES["humanoid"], cell=(80, 160))
    monkeypatch.setitem(TEMPLATES, "humanoid", small)


@pytest.fixture
def skins():
    shapes = key_shapes(TEMPLATES["humanoid"], Key())
    views = render_all(shapes, (80, 160))
    frames = paint_flat(views, Brief("x"), None)
    for frame, view in zip(frames, views, strict=True):
        frame[..., 3] = view.mask
    skin = make_skin(shapes, views, frames)
    return skin, skin


def test_frame_camera_holds_every_pose_at_the_painted_scale():
    poses = [
        key_shapes(TEMPLATES["humanoid"], k)
        for k in animations(TEMPLATES["humanoid"])["death"].keys
    ]
    camera = frame_camera(poses, 80)
    assert camera.scale == 80
    for shapes in poses:
        mask = render(shapes, camera, 60).mask
        assert mask.any()
        assert not any(m.any() for m in (mask[0], mask[-1], mask[:, 0], mask[:, -1]))


def test_draw_key_bleeds_only_when_told(skins):
    camera = frame_camera([skins[0].shapes], 80)
    clean = draw_key("humanoid", Key(), camera, 0, skins[0], (0, 0, 255))
    hurt = draw_key("humanoid", Key(bleed=0.2, pool=0.3), camera, 0, skins[0], (0, 0, 255))
    blue = [((f[..., 2] > 0.5) & (f[..., 0] < 0.1)).sum() for f in (clean, hurt)]
    assert blue[0] == 0
    assert blue[1] > 20


def test_draw_animation_gives_frames_by_key_then_angle(skins):
    known = animations(TEMPLATES["humanoid"])
    attack, ground = draw_animation(Plan(), known["attack"], skins, 0.4)
    assert [len(turned) for turned in attack] == [8] * 5
    assert 0 < ground <= attack[0][0].shape[0]
    assert (attack[0][0] != attack[2][0]).any()
    death, _ = draw_animation(Plan(), known["death"], skins, 0.4)
    assert [len(turned) for turned in death] == [1] * 6


def test_sprites_are_lettered_in_order_and_share_a_palette(skins, tmp_path):
    plan = Plan(names=("pain", "death"), colors=12, sprite="IMPX")
    sprites = make_sprites(plan, skins, 0.4)
    assert [s.file for s in sprites[:9]] == [f"IMPXA{i}.png" for i in range(1, 9)] + ["IMPXB0.png"]
    pixels = np.concatenate([s.frame[s.frame[..., 3] > 0][:, :3] for s in sprites])
    assert len(np.unique(pixels, axis=0)) <= 12
    export_animations(plan, sprites, tmp_path / "out")
    offsets = json.loads((tmp_path / "out/sprites/offsets.json").read_text(encoding="utf-8"))
    assert offsets["IMPXB0.png"]["animation"] == "death"
    assert len(list((tmp_path / "out/sprites").glob("*.png"))) == len(sprites) == 14
    with Image.open(tmp_path / "out/death.gif") as gif:
        assert gif.n_frames == 6


def test_the_built_in_set_keeps_one_letter_and_a_bigger_one_gets_two():
    for template in TEMPLATES.values():
        frames = sum(len(a.keys) for a in animations(template).values())
        assert {len(label) for label in frame_labels(frames)} == {1}, template.name
    labels = frame_labels(60)
    assert labels[:2] == ["AA", "AB"] and labels[26] == "BA"
    assert len(set(labels)) == 60 and {len(label) for label in labels} == {2}
    with pytest.raises(ValueError, match="too many"):
        frame_labels(677)


def test_a_gesture_joins_the_whole_built_in_set(skins, tmp_path):
    plan = Plan(names=(*NAMES, "wave"))
    sprites = make_sprites(plan, skins, 0.2)
    assert sprites[0].file == "MONSAA1.png" and sprites[-1].file == "MONSBD8.png"
    export_animations(plan, sprites, tmp_path)
    offsets = json.loads((tmp_path / "sprites/offsets.json").read_text(encoding="utf-8"))
    assert offsets["MONSBD8.png"]["animation"] == "wave" and offsets["MONSBD8.png"]["loop"]
    assert not offsets["MONSAI1.png"]["loop"]  # the attack
    assert (tmp_path / "wave.gif").is_file()


def test_an_unknown_animation_is_refused_before_painting(tmp_path):
    comfy = StubComfy()
    with pytest.raises(ValueError, match="no animation 'dance'"):
        run_animate(Plan(names=("walk", "dance")), Brief("x"), tmp_path / "a", comfy)
    assert comfy.jobs == [] and not (tmp_path / "a").exists()


def test_an_earlier_painting_is_used_again_without_painting(tmp_path, capsys):
    comfy = StubComfy()
    first, second = tmp_path / "a", tmp_path / "b"
    run_animate(Plan(names=("pain",), height=40), Brief("a newt"), first, comfy)
    write_record(first, {"subject": "a newt", "template": "humanoid", "seed": 9})
    asked = len(comfy.jobs)
    capsys.readouterr()
    command = ["animate", "--source", str(first), "--animations", "wave", "--height", "40"]
    assert cli.main([*command, "--template", "floater", "--out", str(second)]) == 0
    assert "painting ..." not in capsys.readouterr().out and len(comfy.jobs) == asked
    for name in ("whole.png", "torn.png"):
        assert (second / name).read_bytes() == (first / name).read_bytes()
    record = read_record(second)
    assert (record["subject"], record["template"], record["seed"]) == ("a newt", "humanoid", 9)


def test_a_painting_that_does_not_fit_is_refused(tmp_path):
    views = make_views("humanoid", "stand")
    with pytest.raises(ValueError, match="missing"):
        read_painting(tmp_path, views)
    Image.new("RGBA", (10, 10)).save(tmp_path / "whole.png")
    with pytest.raises(ValueError, match="another body"):
        read_painting(tmp_path, views)


def test_preview_and_offsets_keep_each_frame_for_its_own_time(tmp_path):
    keys = animations(TEMPLATES["humanoid"])["attack"].keys
    sprites = []
    for i, key in enumerate(keys):
        frame = np.zeros((10, 6, 4))
        frame[i + 1, 2:4] = 1
        sprites += [Sprite("attack", f"{i}{a}.png", frame, 9, key.hold) for a in range(8)]
    export_animations(Plan(names=("attack",)), sprites, tmp_path)
    offsets = json.loads((tmp_path / "sprites/offsets.json").read_text(encoding="utf-8"))
    assert [offsets[f"{i}0.png"]["ms"] for i in range(5)] == [k.hold for k in keys]
    with Image.open(tmp_path / "attack.gif") as gif:
        shown = []
        for i in range(gif.n_frames):
            gif.seek(i)
            shown.append(gif.info["duration"])
    assert shown == [k.hold for k in keys]


def test_preview_shows_several_angles_side_by_side():
    frame = np.zeros((10, 6, 4))
    sprites = [Sprite("pain", f"{i}.png", frame, 9) for i in range(8)]
    known = animations(TEMPLATES["humanoid"])
    images = preview(sprites, known["pain"])
    assert len(images) == 1
    assert images[0].size == on_backdrop(np.zeros((10, 24, 4))).size


def test_run_animate_paints_twice_and_reuses_it_for_every_frame(tmp_path):
    comfy = StubComfy()
    plan = Plan(names=("attack", "pain"), height=40)
    sprites = run_animate(plan, Brief("a newt"), tmp_path / "a", comfy)
    assert len(sprites) == 48
    prompts = [job.prompt for job in comfy.jobs]
    assert sum("gore" in p for p in prompts) == 1
    assert len(prompts) <= 3
    reds = {
        name: np.mean(
            [(s.frame[..., 0] > 3 * s.frame[..., 1])[s.frame[..., 3] > 0].mean() for s in group]
        )
        for name in plan.names
        if (group := [s for s in sprites if s.animation == name])
    }
    assert reds["attack"] < 0.05
    assert reds["pain"] > 0.5
    assert (tmp_path / "a" / "index.html").exists()


def test_wounding_without_comfy_is_refused(tmp_path):
    with pytest.raises(animate.ComfyError):
        run_animate(Plan(names=("pain",)), Brief("x"), tmp_path / "a", None)


def test_cli_animate(tmp_path, capsys):
    assert cli.animation_list("all") == NAMES
    command = ["animate", "--painter", "flat", "--animations", "gib", "--height", "30"]
    assert cli.main([*command, "--blood", "2faa20", "--out", str(tmp_path / "x")]) == 0
    assert "6 sprites" in capsys.readouterr().out
    assert cli.main([*command, "--blood", "green"]) == 1
    assert "960808" in capsys.readouterr().err
