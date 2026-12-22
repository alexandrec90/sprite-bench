"""Templates and guide rendering."""

import numpy as np
import pytest

from sprite_bench.guides import (
    Camera,
    View,
    depth_image,
    fit_camera,
    join,
    render,
    render_all,
    rotation,
    shaded_image,
)
from sprite_bench.templates import (
    TEMPLATES,
    Build,
    Ellipsoid,
    Limb,
    Template,
    build_limbs,
    half_extent,
    to_ellipsoids,
)


def ball(x=0.0, y=1.0, z=0.0, r=0.5):
    return Ellipsoid("ball", np.array([x, y, z]), np.eye(3), np.array([r, r, r]))


@pytest.mark.parametrize(
    ("name", "pose"), [(t.name, p) for t in TEMPLATES.values() for p in t.poses]
)
def test_every_pose_stands_on_the_ground_and_fits_its_cell(name, pose):
    template = TEMPLATES[name]
    shapes = to_ellipsoids(build_limbs(template, pose))
    assert min(e.center[1] - half_extent(e)[1] for e in shapes) == pytest.approx(0)
    camera = fit_camera(shapes, template.cell)
    view = render(shapes, camera, 45)
    assert view.mask.any()
    edges = [view.mask[0], view.mask[-1], view.mask[:, 0], view.mask[:, -1]]
    assert not any(edge.any() for edge in edges)


def test_unknown_pose_names_the_choices():
    with pytest.raises(ValueError, match="stand"):
        build_limbs(TEMPLATES["floater"], "moonwalk")


def test_build_changes_the_body():
    thin = Template("t", (64, 64), {"stand": {}}, Build(shoulder=0.1))
    wide = Template("t", (64, 64), {"stand": {}}, Build(shoulder=0.5))
    reach = [max(e.center[0] for e in to_ellipsoids(build_limbs(t, "stand"))) for t in (thin, wide)]
    assert reach[1] > reach[0] + 0.3


def test_tube_tapers_and_keeps_its_elliptic_section():
    limb = Limb("arm", (0, 1, 0), (0, 0, 0), (0.2, 0.1), (0.1, 0.05))
    shapes = to_ellipsoids([limb])
    first, last = shapes[0].radii, shapes[-1].radii
    assert first[[0, 2]] == pytest.approx([0.2, 0.1])
    assert last[[0, 2]] == pytest.approx([0.1, 0.05])
    assert np.abs(shapes[0].axes[:, 0]) == pytest.approx([1, 0, 0])


def test_rotation_turns_the_face_to_screen_left():
    assert rotation(90) @ np.array([0, 0, 1]) == pytest.approx([-1, 0, 0])
    assert rotation(180) @ np.array([0, 0, 1]) == pytest.approx([0, 0, -1])


def test_a_ball_renders_as_a_disc_with_exact_depth():
    camera = Camera(101, 101, 50, 100.5)
    view = render([ball()], camera, 0)
    assert view.mask.sum() == pytest.approx(np.pi * 25**2, rel=0.02)
    assert view.depth[50, 50] == pytest.approx(0.5, abs=0.001)
    assert view.normal[50, 50] == pytest.approx([0, 0, 1], abs=0.03)


def test_nearer_surface_wins_and_positions_are_in_object_space():
    camera = Camera(101, 101, 50, 100.5)
    shapes = [ball(z=-1), ball(z=1)]
    assert render(shapes, camera, 0).position[50, 50] == pytest.approx([0, 1, 1.5], abs=0.03)
    assert render(shapes, camera, 180).position[50, 50] == pytest.approx([0, 1, -1.5], abs=0.03)


def test_positions_map_back_to_their_own_pixels():
    view = render([ball(x=0.2, z=0.3)], Camera(80, 80, 40, 70), 45)
    x, y = view.camera.to_pixels(view.position[view.mask] @ rotation(45).T)
    rows, cols = np.nonzero(view.mask)
    assert x == pytest.approx(cols)
    assert y == pytest.approx(rows)


def test_guide_images():
    views = render_all([ball()], (60, 80), (0, 90))
    assert all(isinstance(v, View) for v in views)
    assert [v.angle for v in views] == [0, 90]
    depth = np.asarray(depth_image(views[0]))
    assert depth.max() == 255
    assert depth[0, 0].tolist() == [0, 0, 0]
    assert depth[views[0].mask].min() >= 70
    assert shaded_image(views[0]).size == (60, 80)
    assert join([depth_image(v) for v in views]).size == (120, 80)
