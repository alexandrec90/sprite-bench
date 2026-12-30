"""Removing painted backdrops: gradients, shadows, trapped gaps and matching skin."""

import numpy as np
import pytest

from sprite_bench.bench import make_views
from sprite_bench.cutout import cut_out, find_background, near_guide, opaque

SKIN = [0.5, 0.2, 0.1]


@pytest.fixture(scope="module")
def guide():
    return make_views("humanoid", "stand")[0].mask


def figure(height=100, width=60, box=(20, 80, 15, 45)):
    frame = np.full((height, width, 4), 0.8)
    frame[..., 3] = 1
    top, bottom, left, right = box
    frame[top:bottom, left:right, :3] = SKIN
    return frame


def paint(guide, backdrop):
    """Textured skin inside the guide, over a backdrop given as an H x W brightness."""
    frame = np.ones((*guide.shape, 4))
    frame[..., :3] = backdrop[..., None]
    texture = np.random.default_rng(0).uniform(0.7, 1.3, guide.shape)[..., None]
    frame[guide, :3] = (np.array(SKIN) * texture)[guide]
    return frame


def leftovers(frame, guide):
    """Backdrop pixels left behind, as a share of the figure."""
    return ((cut_out(frame, guide)[..., 3] > 0.5) & ~guide).sum() / guide.sum()


def test_without_a_guide_enclosed_backdrop_colour_stays():
    frame = figure()
    frame[42:58, 22:38, :3] = 0.8
    alpha = cut_out(frame)[..., 3]
    assert alpha[50, 30] == 1
    assert alpha[0, 0] == 0
    assert alpha.sum() == pytest.approx(60 * 30, rel=0.05)


def test_gaps_between_the_limbs_are_cleared(guide):
    # Crotch and armpits: narrow wedges an earlier version filled in.
    frame = paint(guide, np.full(guide.shape, 0.6))
    assert leftovers(frame, guide) < 0.002
    assert (cut_out(frame, guide)[..., 3] > 0.5)[guide].mean() > 0.99


def test_backdrop_trapped_by_a_closed_loop_is_cleared(guide):
    frame = paint(guide, np.full(guide.shape, 0.6))
    rows = np.flatnonzero(guide.any(axis=1))
    # Join the feet, so the gap between the legs has no way out.
    frame[rows[-1] - 14 : rows[-1] + 1, 90:230, :3] = SKIN
    gap = (slice(rows[-1] - 150, rows[-1] - 40), slice(156, 164))
    assert not guide[gap].any()
    assert not cut_out(frame, guide)[gap][..., 3].any()


def test_a_glowing_backdrop_leaves_no_halo(guide):
    y, x = np.mgrid[: guide.shape[0], : guide.shape[1]]
    glow = np.exp(-(((x - 160) / 130) ** 2) - ((y - 320) / 260) ** 2)
    assert leftovers(paint(guide, 0.2 + 0.4 * glow), guide) < 0.01


def test_a_floor_shadow_is_cleared(guide):
    y, x = np.mgrid[: guide.shape[0], : guide.shape[1]]
    ground = np.flatnonzero(guide.any(axis=1))[-1]
    pool = np.exp(-(((x - 160) / 90) ** 2) - ((y - ground) / 16) ** 2)
    assert leftovers(paint(guide, 0.7 - 0.55 * pool), guide) < 0.02


def test_skin_the_colour_of_the_backdrop_is_kept_where_the_guide_vouches_for_it():
    frame = figure()
    frame[40:60, 30:45, :3] = 0.8
    guide = np.zeros((100, 60), bool)
    guide[20:80, 15:45] = True
    assert cut_out(frame, guide)[42:58, 30:42, 3].all()


def test_horns_outside_the_guide_are_kept(guide):
    frame = paint(guide, np.full(guide.shape, 0.6))
    top = np.flatnonzero(guide.any(axis=1))[0]
    frame[top - 25 : top + 10, 150:158, :3] = [0.8, 0.1, 0.1]
    assert cut_out(frame, guide)[top - 20 : top, 152:156, 3].all()


def test_transparency_is_respected_and_the_guide_limits_it():
    frame = figure()
    frame[..., 3] = 0
    frame[20:80, 15:45, 3] = 1
    assert (cut_out(frame)[..., 3] == frame[..., 3]).all()
    guide = np.zeros((100, 60), bool)
    guide[60:80, 15:45] = True
    limited = cut_out(frame, guide)[..., 3]
    assert limited[70, 30] == 1
    assert limited[25, 30] == 0


def test_paint_far_from_the_guide_or_loose_from_the_body_is_dropped(guide):
    solid = guide.copy()
    solid[2:12, 2:12] = True
    assert (near_guide(solid, guide) == guide).all()


def test_noise_to_the_edge_has_no_background():
    noise = np.random.default_rng(0).random((60, 60, 3))
    assert not find_background(noise).any()


def test_opaque_restores_the_backdrop_but_not_over_real_transparency():
    original = figure()
    cut = cut_out(original)
    again = opaque(cut, original)
    assert again[..., 3].all()
    assert again[0, 0, :3] == pytest.approx([0.8] * 3)
    assert again[50, 30, :3] == pytest.approx(SKIN)
    clear = original.copy()
    clear[..., 3] = 0
    assert opaque(cut, clear) is cut
