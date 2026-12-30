"""Key poses, bursting, carried paint and blood."""

import numpy as np
import pytest

from sprite_bench.correct import blend
from sprite_bench.gore import add_blood, parse_color, sources, spray
from sprite_bench.guides import Camera, render, render_all
from sprite_bench.motion import NAMES, Animation, Key, animations, burst, chunk, chunks, key_shapes
from sprite_bench.skin import Skin, dress, flesh, make_skin, rest_view, wound
from sprite_bench.templates import TEMPLATES, half_extent, pose_limbs

HUMAN = TEMPLATES["humanoid"]


def lowest(shapes):
    return min(e.center[1] - half_extent(e)[1] for e in shapes)


def by_position(view):
    """Paint every point by where it is on the standing body, the same from any angle."""
    frame = np.zeros((*view.mask.shape, 4))
    spot = np.abs(view.position[view.mask] * [1, 1, 1])
    frame[view.mask, :3] = 0.5 + 0.2 * np.sin(spot * 3)
    frame[view.mask, 3] = 1
    return frame


@pytest.fixture(scope="module")
def skin():
    shapes = key_shapes(HUMAN, Key())
    views = render_all(shapes, (160, 320))
    return make_skin(shapes, views, [by_position(v) for v in views])


@pytest.mark.parametrize("template", TEMPLATES.values(), ids=TEMPLATES)
def test_every_animation_moves_the_same_parts_and_stays_above_ground(template):
    parts = [e.part for e in key_shapes(template, Key())]
    known = animations(template)
    assert tuple(known) == NAMES
    for animation in known.values():
        assert isinstance(animation, Animation)
        for key in animation.keys:
            shapes = key_shapes(template, key)
            assert [e.part for e in shapes] == parts
            assert lowest(shapes) > -1e-6


def test_pose_limbs_keep_their_order():
    limbs = [pose_limbs(HUMAN, HUMAN.poses[p]) for p in ("stand", "attack1")]
    assert [x.part for x in limbs[0]] == [x.part for x in limbs[1]]


def test_the_dead_lie_down():
    for template in (HUMAN, TEMPLATES["quadruped"]):
        tops = [
            max(e.center[1] for e in key_shapes(template, key))
            for key in animations(template)["death"].keys
        ]
        assert tops[-1] < 0.5 * tops[0]


def test_chunks_cover_every_shape_once():
    assert chunk("upper_arm_l") != chunk("hand_l") == chunk("forearm_l")
    assert chunk("shoulder_r") == chunk("torso") == "core"
    shapes = key_shapes(HUMAN, Key())
    members = [i for group in chunks(shapes).values() for i in group]
    assert sorted(members) == list(range(len(shapes)))


def test_burst_spreads_the_parts_then_lays_them_flat():
    shapes = key_shapes(HUMAN, Key())
    spread = [np.ptp([e.center[0] for e in burst(shapes, t)]) for t in (0.01, 0.3)]
    assert spread[1] > 1.3 * spread[0]
    landed = burst(shapes, 5)
    assert lowest(landed) == pytest.approx(0, abs=1e-6)
    for name, members in chunks(shapes).items():
        if name != "core":
            # A bent piece, shin and foot, still has its two ends level.
            ends = [landed[i].center[1] for i in (members[0], members[-1])]
            assert ends[0] == pytest.approx(ends[1], abs=1e-6), name


def test_burst_pieces_keep_their_shape():
    shapes = key_shapes(HUMAN, Key())
    after = burst(shapes, 5)
    for members in chunks(shapes).values():
        a, b = members[0], members[-1]
        before = np.linalg.norm(shapes[a].center - shapes[b].center)
        assert np.linalg.norm(after[a].center - after[b].center) == pytest.approx(before)


def test_rest_view_of_the_rest_pose_changes_nothing(skin):
    view = render(skin.shapes, Camera(160, 320, 100, 300), 45)
    rest = rest_view(view, skin.shapes, skin.shapes)
    assert rest.position[view.mask] == pytest.approx(view.position[view.mask], abs=1e-6)
    assert rest.normal[view.mask] == pytest.approx(view.normal[view.mask], abs=1e-6)


def test_paint_follows_the_limbs(skin):
    assert isinstance(skin, Skin)
    assert sorted(skin.painted) == list(range(0, 360, 45))
    shapes = key_shapes(HUMAN, animations(HUMAN)["attack"].keys[1])
    view = render(shapes, Camera(260, 320, 140, 300), 90)
    rest = rest_view(view, shapes, skin.shapes)
    color, covered = blend([skin.painted[a] for a in skin.authority], rest)
    truth = by_position(rest)[..., :3]
    assert covered.sum() > 0.7 * view.mask.sum()
    assert np.abs(color - truth)[covered].mean() < 0.02
    frame = dress(view, shapes, skin)
    assert frame[view.mask, 3].all()


def test_horns_travel_with_the_head(skin):
    view, frame = skin.painted[0]
    top = np.flatnonzero(view.mask.any(axis=1))[0]
    horned = frame.copy()
    horned[top - 8 : top + 2, 78:82] = [0, 1, 0, 1]
    painted = {**skin.painted, 0: (view, horned)}
    leaning = key_shapes(HUMAN, Key({"lean": 0}, roll=40))
    camera = Camera(500, 400, view.camera.scale, 380)
    out = dress(render(leaning, camera, 0), leaning, Skin(skin.shapes, painted))
    green = np.argwhere((out[..., 1] > 0.9) & (out[..., 0] < 0.1) & (out[..., 3] > 0))
    assert len(green) >= 20
    head = next(e.center for e in leaning if e.part == "head")
    x, y = camera.to_pixels(head)
    away = green.mean(axis=0) - [y, x]
    # Still just past the crown, and leaning the way the head does.
    assert np.hypot(*away) < 0.25 * camera.scale
    assert away[1] > 5
    assert away[0] < -5


def test_fingers_beside_the_thigh_follow_the_hand(skin):
    view, frame = skin.painted[90]
    parts = np.array([e.part for e in skin.shapes])
    hand = np.isin(view.shape, np.flatnonzero(parts == "hand_l"))
    rows, cols = np.nonzero(hand)
    # A finger reaching down from the hand, just in front of the thigh and nearer to it.
    row = rows.max()
    thigh = np.flatnonzero(view.mask[row + 3])[0]
    assert thigh > cols[rows == row].max()
    fingers = frame.copy()
    fingers[row - 2 : row + 7, thigh - 4 : thigh] = [0, 1, 0, 1]
    painted = {**skin.painted, 90: (view, fingers)}
    raised = key_shapes(HUMAN, Key({**HUMAN.poses["stand"], "arm_l": 80}))
    camera = Camera(400, view.camera.height, view.camera.scale, view.camera.ground)
    out = dress(render(raised, camera, 90), raised, Skin(skin.shapes, painted))
    green = np.argwhere((out[..., 1] > 0.9) & (out[..., 0] < 0.1) & (out[..., 3] > 0))
    assert len(green)
    assert green[:, 0].max() < rows.min()


def test_a_sliver_of_trouser_below_the_hand_stays_on_the_leg(skin):
    """A merchant's trouser edge once rose with his hand when he waved."""
    view = skin.painted[90][0]
    parts = np.array([e.part for e in skin.shapes])
    hand = np.isin(view.shape, np.flatnonzero(parts == "hand_l"))
    # Skin on the hand, grey on all the rest.
    frame = np.zeros((*view.mask.shape, 4))
    frame[view.mask] = [0.4, 0.4, 0.4, 1]
    frame[hand] = [0.9, 0.6, 0.5, 1]
    row = np.nonzero(hand)[0].max()
    thigh = np.flatnonzero(view.mask[row + 3])[0]
    frame[row + 1 : row + 8, thigh - 3 : thigh] = [0.36, 0.42, 0.4, 1]
    grey = np.array([0.4, 0.4, 0.4, 1])
    painted = {a: (v, v.mask[..., None] * grey) for a, (v, _) in skin.painted.items()}
    painted[90] = (view, frame)
    raised = key_shapes(HUMAN, Key({**HUMAN.poses["stand"], "arm_l": 170}))
    camera = Camera(400, 420, view.camera.scale, 400)
    seen = render(raised, camera, 90)
    out = dress(seen, raised, Skin(skin.shapes, painted))
    sliver = np.abs(out[..., :3] - [0.36, 0.42, 0.4]).max(axis=-1) < 0.01
    loose = np.argwhere(sliver & (out[..., 3] > 0) & ~seen.mask)
    assert len(loose)
    top = np.nonzero(np.isin(seen.shape, np.flatnonzero(parts == "torso")))[0].min()
    assert loose[:, 0].min() > top


def test_paint_that_comes_away_from_the_body_is_dropped(skin):
    view, frame = skin.painted[0]
    stray = frame.copy()
    stray[10:14, 4:8] = [0, 1, 0, 1]
    assert not view.mask[8:16, 2:10].any()
    painted = {**skin.painted, 0: (view, stray)}
    out = dress(view, skin.shapes, Skin(skin.shapes, painted))
    assert not ((out[..., 1] > 0.9) & (out[..., 3] > 0)).any()


def test_torn_pieces_show_flesh(skin):
    shapes = burst(skin.shapes, 0.3)
    view = render(shapes, Camera(400, 400, 140, 360), 0)
    whole, torn = (dress(view, shapes, skin, torn=t)[view.mask, :3] for t in (False, True))
    red = [(p[:, 0] > 3 * p[:, 1]).mean() for p in (whole, torn)]
    assert red[1] > red[0] + 0.02


def test_wounds_sit_on_the_same_spots_in_every_view(skin):
    view, frame = skin.painted[0]
    changed = np.abs(wound(view, frame) - frame).max(axis=-1) > 0
    assert 0.02 < changed.sum() / view.mask.sum() < 0.6
    assert not changed[~view.mask].any()
    point = np.array([[0.1, 0.2, 0.3]])
    assert (flesh(point) == flesh(point)).all()


def test_spray_repeats_falls_and_lands():
    origin = np.array([[0, 1.0, 0]])
    early, radii = spray(origin, 0.1)
    assert (early == spray(origin, 0.1)[0]).all()
    assert len(early) == len(radii)
    late, _ = spray(origin, 5)
    assert (late[:, 1] == 0).all()
    assert np.ptp(late[:, 0]) > np.ptp(early[:, 0])


def test_blood_has_a_source_per_piece_only_when_bursting(skin):
    assert len(sources(skin.shapes, everywhere=False)) == 1
    assert len(sources(skin.shapes, everywhere=True)) == len(chunks(skin.shapes))


def test_blood_is_drawn_in_its_colour_and_the_pool_goes_behind(skin):
    view, frame = skin.painted[0]
    origins = sources(skin.shapes, everywhere=False)
    pooled = add_blood(frame, view, Key(pool=0.5), origins, (0, 200, 0))
    assert pooled[view.mask] == pytest.approx(frame[view.mask], abs=0.01)
    added = (pooled[..., 3] > 0.5) & (frame[..., 3] < 0.5)
    assert added.any()
    assert (pooled[added][:, 1] > 0.4).all()
    sprayed = add_blood(frame, view, Key(bleed=0.2), origins, (0, 200, 0))
    assert (np.abs(sprayed - frame).max(axis=-1) > 0.1)[view.mask].any()


def test_parse_color():
    assert parse_color("#2fAa20") == (47, 170, 32)
    for bad in ("red", "12345", "gggggg"):
        with pytest.raises(ValueError, match="960808"):
            parse_color(bad)
