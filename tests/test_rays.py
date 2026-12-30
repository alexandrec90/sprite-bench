"""Boxes, rods and the eye's perspective."""

import numpy as np
import pytest

from sprite_bench.eyeview import eye_camera
from sprite_bench.guides import Camera, render
from sprite_bench.rays import hit_ball, hit_box, hit_rod
from sprite_bench.templates import Ellipsoid, half_extent


def shape(kind, center=(0, 0, 0), radii=(0.5, 0.5, 0.5), axes=None):
    axes = np.eye(3) if axes is None else axes
    return Ellipsoid(kind, np.array(center, float), axes, np.array(radii, float), kind)


@pytest.mark.parametrize(
    ("hit", "aside", "misses"),
    [
        (hit_ball, (0.6, 0.0), (0.8, 0.8)),
        (hit_box, (0.9, 0.9), (1.1, 0)),
        (hit_rod, (0.6, 0.95), (1.1, 0)),
    ],
)
def test_rays_meet_the_near_surface_or_nothing(hit, aside, misses):
    q = np.array([[*aside, 0.0], [*misses, 0.0]])
    found, t, out = hit(q, np.array([0, 0, 1.0]))
    assert found.tolist() == [True, False]
    assert t[0] == pytest.approx(1 if hit is hit_box else 0.8)
    assert out[0, 2] > 0


def test_a_rod_shows_its_flat_end():
    found, t, out = hit_rod(np.array([[0.3, 0.0, 0.3]]), np.array([0, 1.0, 0]))
    assert found[0] and t[0] == pytest.approx(1)
    assert out[0] == pytest.approx([0, 1, 0])


@pytest.mark.parametrize("kind", ["ball", "box", "rod"])
def test_half_extent_is_what_gets_drawn(kind):
    c, s = np.cos(0.5), np.sin(0.5)
    tilted = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    e = shape(kind, radii=(0.2, 0.5, 0.1), axes=tilted)
    mask = render([e], Camera(200, 200, 100, 100), 0).mask
    size = [np.ptp(np.flatnonzero(mask.any(axis=a))) + 1 for a in (0, 1)]
    assert size == pytest.approx(2 * 100 * half_extent(e)[:2], abs=3)


def test_the_eye_sees_near_things_larger_and_nothing_behind_it():
    camera = eye_camera(200, 200)
    near, far = (render([shape("ball", (0, 0, z), (0.1,) * 3)], camera, 180) for z in (1, 2))
    assert near.mask.sum() == pytest.approx(4 * far.mask.sum(), rel=0.08)
    assert not render([shape("box", (0, 0, -1))], camera, 180).mask.any()
    # An arm reaching past the eye must not turn the screen into the inside of an arm.
    assert np.isfinite(render([shape("rod")], camera, 180).position).all()


@pytest.mark.parametrize("kind", ["ball", "box", "rod"])
def test_the_eyes_positions_map_back_to_their_pixels(kind):
    view = render([shape(kind, (0.2, -0.1, 1.5))], eye_camera(120, 90), 180)
    x, y = view.camera.to_pixels(view.position[view.mask] @ view.turn.T)
    rows, cols = np.nonzero(view.mask)
    assert x == pytest.approx(cols) and y == pytest.approx(rows)
    # Every surface seen faces the eye.
    toward = -(view.position[view.mask] @ view.turn.T)
    assert ((view.normal[view.mask] * toward).sum(-1) > -1e-6).all()
