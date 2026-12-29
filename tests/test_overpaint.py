"""Frames painted whole, with SDXL replaced by a stub."""

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from sprite_bench.carry import HELD, LEFT, RIGHT, PaintBank, Spots, find_spots
from sprite_bench.comfy import ComfyError, Settings
from sprite_bench.eyeview import AHEAD, FLASH, add_light, draw_surfaces, eye_camera
from sprite_bench.firstperson import HandsPlan, run_hands
from sprite_bench.grasp import pose_scene, rest_pose
from sprite_bench.guides import render
from sprite_bench.overpaint import (
    FIRE,
    PAPER,
    TOUCH,
    Brush,
    Sketch,
    cut_from_paper,
    frame_prompt,
    paint_over,
    paint_plate,
    painting_size,
    window_around,
)
from sprite_bench.painters import Brief
from sprite_bench.playback import Frame, thinned
from sprite_bench.studio import Stage, Studio, paint_frames, underpaint
from sprite_bench.weapons import WEAPONS, ball

SCREEN = (192, 108)
CAMERA = eye_camera(*SCREEN)
CLOSE = (768, 432)  # on a smaller screen every spot is near an outline
BLANK = np.full((CLOSE[1], CLOSE[0], 4), 0.5)
SKIN = np.array([0.7, 0.4, 0.25])


class StubComfy:
    """Paints whatever may be painted in one colour, and leaves the rest."""

    def __init__(self, color=(200, 40, 30)):
        self.settings = Settings()
        self.color, self.images, self.jobs = color, [], []

    def is_up(self):
        return True

    def put_image(self, image):
        self.images.append(image)
        return str(len(self.images) - 1)

    def run(self, job):
        self.jobs.append(job)
        if job.init is None:
            return Image.new("RGB", job.size, self.color)
        out = np.asarray(self.images[int(job.init)]).copy()
        out[np.asarray(self.images[int(job.mask)])[..., 0] > 128] = self.color
        return Image.fromarray(out)


def sketch(known=False):
    """A ball in the middle of the screen."""
    view = render([ball("x", (0, 0, 0.5), (0.1, 0.1, 0.1))], CAMERA, AHEAD)
    frame = np.dstack([np.where(view.mask[..., None], SKIN, 0), view.mask.astype(float)])
    return Sketch(frame, view, view.mask & known, np.zeros_like(view.mask))


def test_the_window_holds_everything_at_any_scale():
    small = np.zeros((54, 96), bool)
    small[30:54, 40:60] = True
    left, top, right, bottom = window_around([small, np.zeros_like(small)], (960, 540))
    assert left <= 400 and right >= 600 and top <= 300 and bottom == 540
    assert left > 200 and top > 100  # and little else
    assert window_around([np.zeros((54, 96), bool)], (960, 540)) == (0, 0, 960, 540)


@pytest.mark.parametrize("window", [(0, 0, 960, 540), (100, 50, 400, 400)])
def test_paintings_have_a_size_the_painter_is_good_at(window):
    wide, tall = painting_size(window)
    assert wide % 64 == tall % 64 == 0
    assert 0.8 < wide * tall / 1024**2 < 1.25
    assert wide / tall == pytest.approx((window[2] - window[0]) / (window[3] - window[1]), rel=0.1)


def test_paint_is_told_from_paper():
    sketched = np.zeros((400, 400), bool)
    sketched[100:300, 100:300] = True
    painting = np.tile(PAPER, (400, 400, 1))
    painting[100:301, 100:301] = SKIN  # one pixel beyond the sketch
    painting[150:200, 98:102] = PAPER  # the edge moved in a little
    painting[200, 200] = PAPER  # the same colour, but in the middle of the arm
    painting[80:90, 150:250] = SKIN  # a halo, well outside
    alpha = cut_from_paper(painting, sketched)[..., 3] > 0.5
    assert alpha[300, 200] and alpha[200, 200]
    assert not alpha[175, 100] and not alpha[85, 200] and not alpha[0, 0]


def test_known_paint_gets_a_light_touch_and_new_surfaces_a_free_one(tmp_path):
    brush, window = Brush("a", "b", freedom=0.8, steps=20), (0, 0, *SCREEN)
    comfy, kept = StubComfy(), tmp_path / "kept.png"
    fresh, seen = sketch(), sketch(known=True)
    image = paint_over(fresh, window, brush, kept, comfy)
    assert Image.open(kept).size == painting_size(window)
    paint_over(seen, window, brush, kept, comfy)
    half = replace(fresh, known=fresh.view.mask & (np.arange(SCREEN[0]) < 96))
    paint_over(half, window, brush, kept, comfy)
    first, again, mixed = comfy.jobs
    assert (first.denoise, first.steps) == (0.8, 20)
    assert (again.denoise, again.steps) == (TOUCH, round(20 * TOUCH / 0.8))
    assert first.seed != again.seed  # the same noise twice burns the picture in
    mask = np.asarray(comfy.images[int(mixed.mask)])[..., 0] / 255
    middle = mask.shape[0] // 2, mask.shape[1] // 2
    assert mixed.denoise == 0.8 and mask[middle[0], middle[1] + 60] == 1
    assert mask[middle[0], middle[1] - 60] == pytest.approx(TOUCH / 0.8, abs=0.01)
    inside = image[fresh.view.mask]
    assert inside[:, 3].mean() > 0.95 and inside[:, 0].mean() > 0.7
    nothing = replace(seen, frame=np.zeros_like(fresh.frame))
    assert not paint_over(nothing, window, brush, kept, comfy).any() and len(comfy.jobs) == 3
    burning = replace(seen, fire=seen.view.mask & (np.arange(SCREEN[0]) > 100))
    paint_over(burning, window, brush, kept, comfy)
    assert comfy.jobs[-1].denoise == FIRE


def test_a_run_that_was_cut_off_goes_on_where_it_stopped(tmp_path):
    brush, window, kept = Brush("a", "b"), (0, 0, *SCREEN), tmp_path / "kept.png"
    first = paint_over(sketch(), window, brush, kept, StubComfy())
    later = StubComfy(color=(10, 10, 200))
    assert (paint_over(sketch(), window, brush, kept, later) == first).all()
    assert not later.jobs
    paint_over(sketch(), window, replace(brush, prompt="another"), kept, later)
    assert len(later.jobs) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["kept.png"]


def test_words_name_the_fire():
    pose = rest_pose(None)
    assert "flames" not in frame_prompt("an arm", "", pose, "oils")
    assert "magic flames" in frame_prompt("an arm", "", {**pose, "glow_r": 1}, "oils")
    shot = frame_prompt("an arm", "a rusty gun", {"flash": 1.0}, "oils")
    assert all(words in shot for words in ("a rusty gun", "muzzle", "oils"))


def spots_of(weapon=None, **joints):
    scene = pose_scene(weapon, {**rest_pose(weapon), **joints})
    return find_spots(scene, eye_camera(*CLOSE), AHEAD)


def test_paint_stays_on_its_spot_when_the_hand_moves():
    before, after = spots_of(), spots_of(out_r=0.12, up_r=-0.12, roll_r=40)

    def stripes(spots):
        frame = np.ones((*spots.kind.shape, 4))
        frame[..., :3] = (np.sin(spots.place[..., 1:2] * 60) > 0) * 0.8 + 0.1
        return frame

    bank, plain = PaintBank(), BLANK
    bare, known = bank.dress(plain, after)
    assert not known.any() and (bare == plain).all()
    bank.add(stripes(before), plain, before, np.zeros(before.kind.shape, bool))
    dressed, known = bank.dress(plain, after)
    # Paint along outlines is not trusted, nor where it fades into what was never seen.
    assert known[after.kind == RIGHT].mean() > 0.5
    assert not known[after.kind < 0].any()
    assert np.abs(dressed - stripes(after))[known][:, 0].mean() < 0.1


def test_known_paint_fades_out_where_it_ends():
    spots = spots_of()
    rows, cols = np.nonzero(spots.kind == RIGHT)
    beyond = np.arange(CLOSE[0]) > np.median(cols)
    skip = np.broadcast_to(beyond, spots.kind.shape) | (spots.kind == LEFT)
    striped = np.ones_like(BLANK)
    striped[..., 0] = np.where(np.arange(CLOSE[1])[:, None] % 40 < 20, 0.9, 0.1)
    bank = PaintBank()
    bank.add(striped, BLANK, spots, skip)
    dressed, known = bank.dress(BLANK, spots)
    # No sudden step along any row of the arm, from carried paint to none.
    arm = spots.inner[:, 1:] & spots.inner[:, :-1] & (spots.kind[:, 1:] == RIGHT)
    assert known[spots.kind == RIGHT].any() and not known[rows, cols].all()
    assert np.quantile(np.abs(np.diff(dressed[..., 0], axis=1))[arm], 0.99) < 0.2


def test_one_arms_paint_serves_the_other_until_it_has_its_own():
    spots, plain = spots_of(), BLANK
    red, blue = plain.copy(), plain.copy()
    red[:] = [0.8, 0.1, 0.1, 1]
    blue[:] = [0.1, 0.1, 0.8, 1]
    bank = PaintBank()
    bank.add(red, plain, spots, spots.kind == LEFT)
    dressed, known = bank.dress(plain, spots)
    left = (spots.kind == LEFT) & known
    assert left.any() and dressed[left][:, 0].min() > 0.7
    # What no paint is known for yet is at least brought to its tone.
    unknown = (spots.kind >= 0) & ~known
    assert dressed[unknown][:, 0].min() > 0.7
    bank.add(blue, plain, spots, spots.kind == RIGHT)
    dressed, _ = bank.dress(plain, spots)
    own = (spots.kind == LEFT) & spots.inner
    assert dressed[own][:, 2].mean() > 0.7


def test_weapon_and_arm_do_not_share_paint():
    spots, plain = spots_of(WEAPONS["pistol"]), BLANK
    assert {RIGHT, HELD} <= set(np.unique(spots.kind))
    bank = PaintBank()
    bank.add(np.ones_like(plain), plain, spots, spots.kind != HELD)
    _, known = bank.dress(plain, spots)
    assert known[spots.kind == HELD].any() and not known[spots.kind == RIGHT].any()


def test_thinning_keeps_every_pose_and_the_time_it_takes():
    keys = [True, False, False, False, True, True, False, True]
    frames = [Frame({"n": i}, 10 + i, key) for i, key in enumerate(keys)]
    few = thinned(frames)
    assert [f.pose["n"] for f in few] == [0, 2, 4, 5, 7]
    assert sum(f.hold for f in few) == sum(f.hold for f in frames)
    assert thinned([]) == []


def test_a_whole_run_paints_each_pose_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plan = HandsPlan("pistol", "flat", ("raise", "lower"), (96, 54), freedom=0.7)
    comfy = StubComfy()
    sprites = run_hands(plan, Brief("an arm"), tmp_path / "a", comfy)
    plate, rest, *others = comfy.jobs
    assert plate.init is None and rest.denoise == 0.7
    assert all(job.reference and job.style_only for job in (rest, *others))
    # Both movements touch the rest pose, and share its one painting.
    assert len(others) < len(sprites)
    ends = [[s.frame for s in sprites if s.move == name] for name in ("raise", "lower")]
    assert (ends[0][-1] == ends[1][0]).all()
    assert (tmp_path / "a/paintings/rest.png").is_file()
    again = StubComfy()
    follow = HandsPlan(**{**vars(plan), "names": ("raise",), "plate": tmp_path / "a/style.png"})
    run_hands(follow, Brief("an arm"), tmp_path / "b", again)
    assert all(job.init is not None for job in again.jobs)
    with pytest.raises(ComfyError, match="needs ComfyUI"):
        run_hands(plan, Brief("x"), tmp_path / "c", None)


def test_light_is_added_over_the_surfaces_and_only_flames_hide_them():
    scene = pose_scene(None, {**rest_pose(None), "glow": 1.0})
    view, plain = draw_surfaces(scene, CAMERA, [])
    before = plain.copy()
    lit, hidden = add_light(plain, view, scene, FLASH)
    assert (plain == before).all()
    assert hidden.any() and (lit[hidden][:, 3] == 1).all()
    skin = view.mask & ~hidden
    assert (lit[skin] >= np.clip(plain[skin], 0, 1)).all() and (lit[skin] > plain[skin]).any()
    dark = pose_scene(None, rest_pose(None))
    assert not add_light(plain, view, dark, FLASH)[1].any()


def test_a_spot_lost_near_an_outline_is_not_remembered():
    shape = (4, 4)
    places = np.arange(48, dtype=float).reshape(*shape, 3)
    spots = Spots(places, np.zeros(shape, int), np.arange(16).reshape(shape) >= 8)
    paint, bank = np.full((*shape, 4), 0.9), PaintBank()
    bank.add(paint, np.full((*shape, 4), 0.5), spots, np.zeros(shape, bool))
    _, known = bank.dress(np.full((*shape, 4), 0.5), spots)
    assert (known == spots.inner).all()


def test_underpainting_leaves_no_marks_and_does_not_fade_at_the_edge():
    ball_view = sketch()
    marked = ball_view.frame.copy()
    marked[:, ::4, :3] *= 0.3
    [(view, even)] = underpaint([(ball_view.view, marked)])
    inside = view.mask
    assert (even[..., 3] == marked[..., 3]).all()
    assert even[inside][:, 0].std() < 0.1 * marked[inside][:, 0].std()
    assert even[inside][:, 0].max() < marked[inside][:, 0].mean()


def test_frames_with_the_same_pose_share_a_painting(tmp_path):
    comfy, stage = StubComfy(), Stage(None, [], FLASH)
    rest = Frame(rest_pose(None), 50, True)
    moved = Frame({**rest.pose, "up_r": rest.pose["up_r"] + 0.02}, 50, True)
    assert stage.show(rest, 0, SCREEN).shape == (SCREEN[1], SCREEN[0], 4)
    studio = Studio(comfy, Brief("an arm"), tmp_path, 0.6, screen=SCREEN)
    images = paint_frames(stage, {"a": [rest, moved], "b": [moved, rest]}, studio)
    assert len(comfy.jobs) == 3  # the style, the rest pose, the other pose
    assert images["a"][0].shape == (SCREEN[1], SCREEN[0], 4)
    assert images["a"][1] is images["b"][0] and images["a"][0] is images["b"][1]
    assert not np.array_equal(images["a"][0], images["a"][1])


def test_the_style_comes_from_words_alone(tmp_path):
    comfy = StubComfy()
    assert paint_plate("in oils", 3, 20, comfy).size == comfy.jobs[0].size
    assert "in oils" in comfy.jobs[0].prompt and comfy.jobs[0].control_strength == 0
    studio = Studio(comfy, Brief("x", style="in chalk"), tmp_path, 0.5)
    assert studio.brush().freedom == 0.5 and "in chalk" in comfy.jobs[1].prompt
