"""The painterly test: one movement carried and repainted, with SDXL replaced by a stub."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from sprite_bench import cli
from sprite_bench.animate import frame_camera, read_strip, standing_height
from sprite_bench.bench import Options, Session, make_views
from sprite_bench.comfy import ComfyError, PaintJob, Settings
from sprite_bench.guides import render, render_all
from sprite_bench.library import read_record
from sprite_bench.motion import Key, animations, key_shapes
from sprite_bench.painterly import (
    LAST_HOLD,
    Beat,
    Keeper,
    Painted,
    Trial,
    blend_keys,
    build_scene,
    canvas,
    carry,
    draw_carried,
    draw_repainted,
    drift,
    paint_flat_picture,
    paint_standing,
    plan_beats,
    relight,
    repaint_key,
    run_painterly,
    save_film,
    stand_in,
    timeline,
    write_page,
)
from sprite_bench.painters import Brief, paint_flat
from sprite_bench.skin import make_skin
from sprite_bench.templates import TEMPLATES

RED, GREEN, BLUE = [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]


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

    def run(self, job, timeout=1800):
        self.jobs.append(job)
        out = np.full((job.size[1], job.size[0], 3), 220, np.uint8)
        if job.guide is not None:
            out[np.asarray(self.images[job.guide])[..., 0] > 0] = [120, 30, 90]
        return Image.fromarray(out)


@pytest.fixture(autouse=True)
def small_cells(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(TEMPLATES, "humanoid", replace(TEMPLATES["humanoid"], cell=(80, 160)))


@pytest.fixture
def skin():
    shapes = key_shapes(TEMPLATES["humanoid"], Key())
    views = render_all(shapes, (80, 160))
    frames = paint_flat(views, Brief("x"), None)
    for frame, view in zip(frames, views, strict=True):
        frame[..., 3] = view.mask
    return make_skin(shapes, views, frames)


def attack():
    return animations(TEMPLATES["humanoid"])["attack"].keys


def posed(key, color, angle=0):
    shapes = key_shapes(TEMPLATES["humanoid"], key)
    camera = frame_camera([key_shapes(TEMPLATES["humanoid"], k) for k in attack()], 80)
    view = render(shapes, camera, angle)
    frame = np.zeros((*view.mask.shape, 4))
    frame[view.mask] = [*color, 1]
    return Painted(shapes, view, frame)


def test_blended_keys_meet_both_ends():
    a, b = Key({"lean": 10, "arm_spread": 20}, lift=0), Key({"arm_spread_l": 40}, lift=0.2)
    half = blend_keys(a, b, 0.5)
    # The left arm of `a` has no angle of its own, so it starts from the shared one.
    assert half.pose == {"lean": 5, "arm_spread": 10, "arm_spread_l": 30}
    assert half.lift == pytest.approx(0.1)
    assert blend_keys(a, b, 0).pose["lean"] == 10


def test_timeline_keeps_the_strike_sharp_and_the_length_unchanged():
    beats = timeline(attack(), 2)
    assert sum(b.hold for b in beats) == pytest.approx(sum(k.hold for k in attack()), abs=4)
    keys = [i for i, b in enumerate(beats) if b.t == 0]
    # The third pose is the strike, held 60 ms, and the last one leads nowhere.
    assert np.diff([*keys, len(beats)]).tolist() == [3, 3, 1, 3, 1]
    assert len(timeline(attack(), 0)) == 5


def test_a_looping_timeline_leads_back_to_its_start():
    beats = timeline((Key(hold=200), Key(hold=200)), 1, loop=True)
    assert [(b.before, b.after) for b in beats] == [(0, 0), (0, 1), (1, 1), (1, 0)]


def test_relighting_brightens_the_side_that_faces_the_light():
    figure = posed(Key(), [0.5, 0.5, 0.5])
    lit = relight(figure.frame, figure.view)
    normal, mask = figure.view.normal, figure.view.mask
    left, right = lit[mask & (normal[..., 0] < -0.5)], lit[mask & (normal[..., 0] > 0.5)]
    assert left[:, 0].mean() > right[:, 0].mean() + 0.05
    assert (lit[..., 3] == figure.frame[..., 3]).all()
    empty = replace(figure.view, mask=np.zeros_like(mask))
    assert (relight(figure.frame, empty) == figure.frame).all()


@pytest.mark.parametrize("shape", [(700, 780), (300, 200), (2000, 400)])
def test_canvas_is_a_size_sdxl_accepts(shape):
    width, height = canvas(*shape)
    assert width % 64 == height % 64 == 0
    assert width * height == pytest.approx(1024 * 1024, rel=0.12)


def test_a_repainted_key_starts_from_the_carried_frame():
    comfy, figure = StubComfy(), posed(attack()[1], RED, 45)
    trial = Trial(change=0.4, likeness=0.3)
    out = repaint_key(figure, 45, figure.frame, trial, Brief("a newt", seed=7), comfy)
    job = comfy.jobs[0]
    assert (job.denoise, job.reference_weight, job.seed) == (0.4, 0.3, 7)
    assert "a newt" in job.prompt and "three-quarter front" in job.prompt
    assert trial.look in job.prompt and "sprite" not in job.prompt
    assert comfy.images[job.init].size == comfy.images[job.guide].size == job.size
    assert out.frame.shape == figure.frame.shape
    assert out.frame[figure.view.mask][:, 2].mean() > 0.3  # the stub's paint, not the red
    repaint_key(figure, 45, figure.frame, replace(trial, likeness=0), Brief("a newt"), comfy)
    assert comfy.jobs[1].reference is None
    # Healing changes less, and does not light the frame a second time.
    trial = replace(trial, heal=0.2)
    repaint_key(replace(figure, lit=True), 45, figure.frame, trial, Brief("a newt"), comfy)
    assert comfy.jobs[2].denoise == 0.2
    first, healing = (np.asarray(comfy.images[comfy.jobs[i].init], float) for i in (0, 2))
    assert np.abs(first - healing).max() > 20


def standing_session(tmp_path, comfy):
    views = make_views("humanoid", "stand")
    return Session(Options(painters=("sdxl-sheet",)), Brief("a newt"), tmp_path, views, comfy)


def test_a_standing_painting_that_misses_the_body_is_painted_again(tmp_path, monkeypatch):
    comfy, wrong = StubComfy(), []
    right = comfy.run

    def run(job):
        if wrong or job.init:
            return right(job)
        wrong.append(job)
        page = Image.new("RGB", job.size, (220, 220, 220))
        page.paste((120, 30, 90), (10, 60, 50, 90))
        return page

    monkeypatch.setattr(comfy, "run", run)
    frames = paint_standing(Trial(), Brief("a newt", seed=4), standing_session(tmp_path, comfy))
    assert len(frames) == 5
    assert [p.name for p in sorted(tmp_path.glob("painted-*"))] == [
        "painted-4.png",
        "painted-5.png",
    ]


def test_a_painter_that_never_fits_the_body_is_an_error(tmp_path, monkeypatch):
    comfy = StubComfy()
    monkeypatch.setattr(comfy, "run", lambda job: Image.new("RGB", job.size, (220, 220, 220)))
    with pytest.raises(ComfyError, match="fits the body"):
        paint_standing(Trial(), Brief("a newt"), standing_session(tmp_path, comfy))


def test_a_body_from_a_file_can_be_tried_too():
    """Its joints are its own, so the frames in between must keep to them."""
    beats = plan_beats(Trial(template="spider", animation="attack"))
    moved = [np.array([e.center for e in key_shapes(TEMPLATES["spider"], b.key)]) for b in beats]
    between = [i for i, beat in enumerate(beats) if beat.t > 0]
    assert between
    assert all(not np.allclose(moved[i], moved[i - 1]) for i in between)


def test_a_stopped_run_goes_on_without_painting_twice(tmp_path):
    comfy = StubComfy()
    job = PaintJob("a newt", "text", None, (64, 32), seed=1)
    first = Keeper(comfy, tmp_path / "kept").run(job)
    again = Keeper(comfy, tmp_path / "kept").run(job)
    assert len(comfy.jobs) == 1 and list(again.getdata()) == list(first.getdata())
    Keeper(comfy, tmp_path / "kept").run(replace(job, seed=2))
    assert len(comfy.jobs) == 2
    assert {p.suffix for p in (tmp_path / "kept").iterdir()} == {".png"}


def test_a_frame_between_keys_wears_the_nearer_one():
    first, second = attack()[0], attack()[1]
    middle = posed(blend_keys(first, second, 0.3), BLUE)
    out = carry(middle, posed(first, RED), posed(second, GREEN))
    body = out[middle.view.mask][:, :3]
    share = [np.isclose(body, c, atol=0.02).all(axis=1).mean() for c in (RED, GREEN, BLUE)]
    assert share[0] > 0.85 and share[0] > share[1] + share[2]
    # Never a mixture of the two paintings.
    assert ((body[:, 0] > 0.3) & (body[:, 1] > 0.3)).mean() < 0.02


def test_drift_is_zero_for_the_same_paint_and_grows_with_change():
    a, b = posed(attack()[0], RED), posed(attack()[1], RED)
    assert drift([a, b]) == pytest.approx(0, abs=0.2)
    assert drift([a, replace(b, frame=posed(attack()[1], GREEN).frame)]) > 30
    assert drift([a]) == 0


def test_only_keys_are_repainted(skin):
    beats = timeline(attack(), 1)
    camera = frame_camera([key_shapes(TEMPLATES["humanoid"], b.key) for b in beats], 80)
    carried = draw_carried("humanoid", beats, camera, 0, skin)
    asked = []

    def paint(key):
        asked.append(key)
        frame = key.frame.copy()
        frame[..., :3] = RED
        return replace(key, frame=frame)

    out = draw_repainted(beats, carried, paint)
    healed = []
    draw_repainted(beats, carried, paint, lambda f: healed.append(f) or f)
    assert len(healed) == 3 and all(f.lit for f in healed)
    del asked[5:]
    assert len(asked) == 5 and len(out) == len(beats) == 8
    for figure in out:
        assert np.isclose(figure.frame[figure.view.mask][:, :3], RED, atol=0.02).mean() > 0.8


def test_a_flat_picture_shares_the_look_but_has_no_guide():
    comfy = StubComfy()
    paint_flat_picture("a window", Trial(look="thick oils"), Brief("x", seed=3), comfy)
    job = comfy.jobs[0]
    assert job.guide is None and job.seed == 3
    assert "a window" in job.prompt and "thick oils" in job.prompt


def test_the_scene_keeps_figures_clear_of_the_pictures():
    wall, flat = Image.new("RGB", (140, 70), "grey"), Image.new("RGB", (40, 60), "blue")
    scene, spots = build_scene(wall, [flat, flat], 100, [50, 50])
    assert len(spots) == 2 and spots[-1] + 50 <= scene.width
    figure = Image.new("RGBA", (50, 110))
    figure.paste((255, 0, 0, 255), (10, 10, 40, 100))
    shot = np.asarray(stand_in(scene, [figure, figure], spots, 100))
    red = np.flatnonzero((shot == [255, 0, 0]).all(axis=-1).any(axis=0))
    assert red.size == 60
    before, after = np.asarray(scene), shot
    blue = (before == [0, 0, 255]).all(axis=-1)
    assert blue.any() and (after[blue] == [0, 0, 255]).all()
    bare, none = build_scene(wall, [], 100, [50])
    assert len(none) == 1 and bare.width > 50


def test_a_film_keeps_its_timing(tmp_path):
    images = [Image.new("RGB", (20, 20), c) for c in ("red", "green", "blue")]
    save_film(images, [20, 60, 700], tmp_path / "a.webp")
    with Image.open(tmp_path / "a.webp") as film:
        found = []
        for i in range(film.n_frames):
            film.seek(i)
            film.load()
            found.append(film.info["duration"])
    assert found == [20, 60, 700]


def test_the_page_escapes_words_and_names_both_methods(tmp_path):
    scores = {"carried": {"45": 1.0}, "repainted": {"45": 2.5}}
    write_page(Trial(angles=(45,)), Brief("a <b> newt"), scores, tmp_path)
    page = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "a &lt;b&gt; newt" in page and "scene-repainted.webp" in page and "2.5" in page


def test_the_command_makes_both_versions_and_can_reuse_a_painting(tmp_path, monkeypatch, capsys):
    comfy = StubComfy()
    monkeypatch.setattr(cli, "Comfy", lambda settings: comfy)
    first, second = tmp_path / "a", tmp_path / "b"
    common = ["painterly", "--subject", "a newt", "--height", "120", "--flat", "a window"]
    assert cli.main([*common, "--angles", "45,135", "--out", str(first)]) == 0
    assert "paint drift" in capsys.readouterr().out
    keys = [job for job in comfy.jobs if job.reference is not None]
    assert len(keys) == 2 * len(timeline(attack(), 2))
    assert all("1990s" not in job.prompt for job in comfy.jobs)
    made = json.loads((first / "drift.json").read_text(encoding="utf-8"))
    assert set(made) == {"carried", "repainted"} and set(made["carried"]) == {"45", "135"}
    frames = len(timeline(attack(), 2))
    assert len(list((first / "frames").glob("*.png"))) == frames * 4
    for name in ("scene-carried", "scene-repainted", "carried-45", "repainted-135"):
        assert (first / f"{name}.webp").is_file()
    assert (first / "flat-1.png").is_file() and read_record(first)["kind"] == "painterly"
    with Image.open(first / "frames" / "carried-45-01.png") as sprite:
        alpha = np.asarray(sprite)[..., 3]
    assert ((alpha > 0) & (alpha < 255)).any()

    comfy.jobs.clear()
    again = ["--angles", "0", "--heal", "0", "--source", str(first), "--out", str(second)]
    assert cli.main([*common, *again]) == 0
    assert len(comfy.jobs) == 5 + 1 + 1  # keys, picture, wall
    assert (second / "whole.png").read_bytes() == (first / "whole.png").read_bytes()
    views = make_views("humanoid", "stand")
    assert len(read_strip(second / "whole.png", views)) == 5


def test_requests_that_cannot_work_are_refused_before_painting(tmp_path, capsys):
    comfy = StubComfy()
    for trial, reason in (
        (Trial(angles=(30,)), "angles"),
        (Trial(angles=()), "angles"),
        (Trial(animation="gib"), "apart"),
        (Trial(animation="dance"), "no animation"),
    ):
        with pytest.raises(ValueError, match=reason):
            run_painterly(trial, Brief("x"), tmp_path / "a", comfy)
    assert comfy.jobs == [] and not (tmp_path / "a").exists()
    with pytest.raises(SystemExit):
        cli.main(["painterly", "--angles", "left"])
    assert "comma list" in capsys.readouterr().err


def test_the_last_pose_is_held_unless_the_movement_loops():
    last = plan_beats(Trial())[-1]
    assert last == Beat(attack()[-1], 4, 4, 0, LAST_HOLD)
    assert plan_beats(Trial(animation="walk"))[-1].hold < LAST_HOLD


def test_angles_are_read_once_each_in_order():
    assert cli.angle_list("135,0,135") == (135, 0)


def test_standing_height_is_that_of_the_tallest_view():
    views = make_views("humanoid", "stand")
    rows = [np.flatnonzero(v.mask.any(axis=1)) for v in views]
    assert standing_height(views) == max(r[-1] - r[0] + 1 for r in rows)
