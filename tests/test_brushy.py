"""Cutting figures from brushed backdrops, also when the painter drew them off the guide."""

import numpy as np
import pytest
from scipy import ndimage

from sprite_bench.bench import make_views
from sprite_bench.brushy import cut_painting, find_backdrop, settle, silhouette_match
from sprite_bench.correct import find_fit, place

SKIN = [0.55, 0.3, 0.16]
GREY = np.array([0.52, 0.48, 0.43])


@pytest.fixture(scope="module")
def guide():
    return make_views("humanoid", "stand")[0].mask


def brushed(mask):
    """Textured skin over a grey backdrop of broad, uneven strokes that darkens downwards."""
    rng = np.random.default_rng(3)
    strokes = ndimage.gaussian_filter(rng.normal(size=mask.shape), (2, 14))
    fall = np.linspace(0.08, -0.08, mask.shape[0])[:, None]
    back = GREY + (0.02 * strokes / strokes.std() + fall)[..., None]
    skin = np.array(SKIN) * rng.uniform(0.7, 1.3, mask.shape)[..., None]
    return np.dstack([np.where(mask[..., None], skin, back), np.ones(mask.shape)])


def smaller(guide):
    """The guide's figure at four fifths of its size, a little to the side."""
    drawn = np.dstack([np.ones((*guide.shape, 3)), guide.astype(float)])
    return place(drawn, guide.shape, 0.84, 40, 20)[..., 3] > 0.5


def test_a_brushed_backdrop_is_removed(guide):
    frame = brushed(guide)
    assert find_backdrop(frame[..., :3])[~guide].mean() > 0.9
    cut = cut_painting(frame, guide)
    assert silhouette_match(cut, guide) > 0.95


def test_a_figure_drawn_too_small_brings_no_backdrop_along(guide):
    # The guide used to vouch for the backdrop beside a small figure, as grey slabs.
    frame = brushed(smaller(guide))
    cut = cut_painting(settle(frame, guide), guide)
    solid = cut[..., 3] > 0.5
    assert silhouette_match(cut, guide) > 0.88
    grey = np.abs(cut[..., :3] - cut[..., :3].mean(axis=-1, keepdims=True)).max(axis=-1) < 0.06
    inner = ndimage.binary_erosion(solid, iterations=3)
    assert grey[inner].mean() < 0.01


def test_backdrop_shut_in_between_the_legs_is_removed(guide):
    frame = brushed(guide)
    rows = np.flatnonzero(guide.any(axis=1))
    frame[rows[-1] - 14 : rows[-1] + 1, 90:230, :3] = SKIN
    gap = (slice(rows[-1] - 150, rows[-1] - 40), slice(156, 164))
    assert not guide[gap].any()
    assert (cut_painting(frame, guide)[gap][..., 3] > 0).mean() < 0.05


def test_horns_outside_the_guide_are_kept(guide):
    frame = brushed(guide)
    top = np.flatnonzero(guide.any(axis=1))[0]
    frame[top - 25 : top + 10, 150:160, :3] = [0.15, 0.08, 0.05]
    assert cut_painting(frame, guide)[top - 20 : top, 153:157, 3].all()


def test_an_empty_picture_is_reported(guide):
    with pytest.raises(ValueError, match="nothing was left"):
        settle(brushed(np.zeros_like(guide)), guide)


def test_the_fit_undoes_a_known_change(guide):
    zoom, _, _ = find_fit(smaller(guide), guide)
    assert zoom == pytest.approx(1 / 0.84, abs=0.03)


def test_match_is_one_for_the_guide_and_falls_with_a_slab(guide):
    frame = np.dstack([np.zeros((*guide.shape, 3)), guide.astype(float)])
    assert silhouette_match(frame, guide) == 1
    frame[100:400, :100, 3] = 1
    assert silhouette_match(frame, guide) < 0.8
