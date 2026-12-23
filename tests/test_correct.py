"""Cutting out, aligning and projecting painted frames."""

import numpy as np
import pytest

from sprite_bench.bench import make_views
from sprite_bench.correct import (
    align,
    bleed,
    cut_out,
    disagreement,
    fit_by_height,
    place,
    project,
    share_paint,
    split_sheet,
    to_array,
    to_image,
)


@pytest.fixture(scope="module")
def views():
    return make_views("humanoid", "stand")


def painted_by_position(view):
    """Colour every pixel by where it is on the body: perfectly consistent paint."""
    frame = np.zeros((*view.mask.shape, 4))
    frame[view.mask, :3] = 0.5 + 0.2 * np.sin(view.position[view.mask] * 3)
    frame[view.mask, 3] = 1
    return frame


def figure(height=100, width=60, box=(20, 80, 15, 45)):
    frame = np.full((height, width, 4), 0.8)
    frame[..., 3] = 1
    top, bottom, left, right = box
    frame[top:bottom, left:right, :3] = [0.5, 0.2, 0.1]
    return frame


def overlap(a, b):
    return (a & b).sum() / (a | b).sum()


def test_image_round_trip():
    frame = figure()
    assert to_array(to_image(frame)) == pytest.approx(frame, abs=0.003)


def test_cut_out_keeps_enclosed_background_colour():
    frame = figure()
    frame[45:55, 25:35, :3] = 0.8
    alpha = cut_out(frame)[..., 3]
    assert alpha[50, 30] == 1
    assert alpha[0, 0] == 0
    assert alpha.sum() == pytest.approx(60 * 30, rel=0.02)


def test_cut_out_respects_existing_transparency_and_the_guide():
    frame = figure()
    frame[..., 3] = 0
    frame[20:80, 15:45, 3] = 1
    assert (cut_out(frame)[..., 3] == frame[..., 3]).all()
    near = np.zeros((100, 60), bool)
    near[60:80, 15:45] = True
    limited = cut_out(frame, near)[..., 3]
    assert limited[70, 30] == 1
    assert limited[25, 30] == 0


def test_cut_out_keeps_background_coloured_skin_the_guide_vouches_for():
    # Grey skin on a grey backdrop, open to it at the edge: seen on the first real sheet.
    frame = figure()
    frame[40:60, 30:45, :3] = 0.8
    guide = np.zeros((100, 60), bool)
    guide[20:80, 15:45] = True
    assert cut_out(frame)[50, 38, 3] == 0
    assert cut_out(frame, guide)[42:58, 30:42, 3].all()


def test_bleed_extends_edge_colours_and_leaves_the_figure():
    frame = figure()
    frame[..., 3] = 0
    frame[20:80, 15:45, 3] = 1
    out = bleed(frame)
    assert out[..., 3].all()
    assert out[0, 0, :3] == pytest.approx([0.5, 0.2, 0.1])
    assert out[50, 30] == pytest.approx(frame[50, 30])


def test_split_sheet_uses_gaps_and_joins_loose_bits():
    sheet = np.zeros((50, 200, 4))
    for left, right in ((5, 30), (33, 38), (80, 110), (150, 190)):
        sheet[10:40, left:right, 3] = 1
    assert [p.shape[1] for p in split_sheet(sheet, 3)] == [33, 30, 40]


def test_split_sheet_falls_back_to_equal_columns():
    sheet = np.ones((50, 200, 4))
    assert [p.shape[1] for p in split_sheet(sheet, 4)] == [50] * 4


def test_place_moves_and_scales():
    out = place(cut_out(figure()), (200, 120), 2, 0, 0)
    solid = out[..., 3] > 0.5
    assert solid.sum() == pytest.approx(4 * 60 * 30, rel=0.05)
    assert out[100, 60, :3] == pytest.approx([0.5, 0.2, 0.1], abs=0.01)


@pytest.mark.parametrize("fit", [fit_by_height, align])
def test_fitting_recovers_a_scaled_and_shifted_figure(views, fit):
    view = views[0]
    moved = place(painted_by_position(view), view.mask.shape, 0.9, 40, 10)
    assert overlap(moved[..., 3] > 0.5, view.mask) < 0.7
    assert overlap(fit(moved, view.mask)[..., 3] > 0.5, view.mask) > 0.93


@pytest.mark.parametrize("fit", [fit_by_height, align])
def test_fitting_an_empty_frame_says_why(views, fit):
    with pytest.raises(ValueError, match="background"):
        fit(np.zeros((*views[0].mask.shape, 4)), views[0].mask)


def test_projection_reproduces_consistent_paint(views):
    color, trust = project(views[0], painted_by_position(views[0]), views[1])
    seen = trust > 0
    assert seen.sum() > 0.4 * views[1].mask.sum()
    truth = painted_by_position(views[1])[..., :3]
    assert np.abs(color - truth)[seen].mean() < 0.01


def test_projection_never_reaches_the_far_side(views):
    _, trust = project(views[0], painted_by_position(views[0]), views[4])
    assert (trust > 0).mean() < 0.002


def test_share_paint_removes_disagreement(views):
    frames = []
    for i, view in enumerate(views):
        frame = painted_by_position(view)
        frame[..., :3] *= 1 - 0.12 * i
        frames.append(frame)
    fixed, holes = share_paint(views, frames, (0, 90, 180))
    assert disagreement(views, fixed) < 0.35 * disagreement(views, frames)
    for view, hole, frame, new in zip(views, holes, frames, fixed, strict=True):
        assert not (hole & ~view.mask).any()
        assert new[hole] == pytest.approx(frame[hole])


def test_share_paint_needs_an_authority(views):
    frames = [painted_by_position(v) for v in views]
    with pytest.raises(ValueError, match="authority"):
        share_paint(views, frames, (30,))


def test_consistent_paint_has_almost_no_disagreement(views):
    assert disagreement(views, [painted_by_position(v) for v in views]) < 1
