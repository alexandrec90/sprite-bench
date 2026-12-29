"""Carry the paint of finished first-person frames on to the next ones.

Frames painted one by one each invent their own scars and rivets. So every painted pixel is
remembered by the spot of the arm or weapon it lies on, and the next frame starts from it.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from sprite_bench.grasp import Scene
from sprite_bench.guides import Camera, View, render
from sprite_bench.meshes import draw_skin, in_front
from sprite_bench.skin import rest_view

RIGHT, LEFT, HELD = 0, 1, 2
NEAR_ENOUGH = 0.003  # metres between two spots that share their paint
APART = 10.0  # keeps the spots of either arm and the weapon away from one another
RIM = 3  # pixels along every outline whose paint may belong to what is beside it
STEP = 0.009  # metres of depth that make an outline
FADE = 0.012  # share of the picture's width over which known paint gives way to none


@dataclass(frozen=True)
class Spots:
    """Which spot of what every pixel shows, however the scene is posed."""

    place: np.ndarray  # H x W x 3, as the arm or the weapon was built, plus APART for each kind
    kind: np.ndarray  # RIGHT, LEFT or HELD; -1 where nothing is
    inner: np.ndarray  # away from every outline


def find_spots(scene: Scene, camera: Camera, angle: float) -> Spots:
    half = len(scene.arms.points) // 2
    rest = scene.arms.rest.copy()
    rest[half:, 2] += APART
    arms, painted = draw_skin(replace(scene.arms, rest=rest), camera, angle)
    both, is_arm = in_front(arms, render(scene.shapes, camera, angle))
    held = both.mask & ~is_arm
    place = np.where(is_arm[..., None], painted.position, 0.0)
    if held.any():
        there = rest_view(replace(both, mask=held), scene.shapes, scene.rest).position
        place[held] = there[held] + [0, 0, HELD * APART]
    kind = np.where(is_arm, np.where(place[..., 2] > APART / 2, LEFT, RIGHT), -1)
    kind[held] = HELD
    return Spots(place, kind, _inner(both, kind))


def _inner(view: View, kind: np.ndarray) -> np.ndarray:
    depth = np.where(view.mask, view.depth, -10.0)
    jump = ndimage.maximum_filter(depth, 3) - ndimage.minimum_filter(depth, 3) > STEP
    border = ndimage.maximum_filter(kind, 3) != ndimage.minimum_filter(kind, 3)
    return (kind >= 0) & ~ndimage.binary_dilation(jump | border, iterations=RIM)


def _look(tree: cKDTree, paint: np.ndarray, places: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mean of the three nearest remembered colours, by how near they are."""
    away, which = tree.query(places, k=3, distance_upper_bound=NEAR_ENOUGH, workers=-1)
    found = np.isfinite(away)
    weight = np.where(found, 1 / (np.where(found, away, 0) + 1e-4), 0)
    color = (paint[np.where(found, which, 0)] * weight[..., None]).sum(axis=1)
    return color / np.maximum(weight.sum(axis=1), 1e-9)[:, None], found[:, 0]


@dataclass
class PaintBank:
    """What was painted freely so far. The first painting of a spot is the one that counts."""

    known: list[tuple[cKDTree, np.ndarray]] = field(default_factory=list)
    # How much lighter or redder arms and weapon were painted than sketched.
    tones: dict[bool, np.ndarray] = field(default_factory=dict)

    def add(self, painted: np.ndarray, sketch: np.ndarray, spots: Spots, skip: np.ndarray) -> None:
        """`skip` is what was known before, and where a glow covers the surface."""
        good = spots.inner & ~skip & (painted[..., 3] > 0.5)
        if not good.any():
            return
        self.known.append((cKDTree(spots.place[good]), painted[good][:, :3]))
        for held in (False, True):
            mine = good & ((spots.kind == HELD) == held)
            if held not in self.tones and mine.any():
                before = np.maximum(sketch[mine][:, :3].mean(axis=0), 0.02)
                self.tones[held] = painted[mine][:, :3].mean(axis=0) / before

    def dress(self, sketch: np.ndarray, spots: Spots) -> tuple[np.ndarray, np.ndarray]:
        """The sketch in remembered paint, and where that is. The rest is brought to the same
        tone."""
        out = sketch.copy()
        shown = spots.kind >= 0
        if not self.known or not shown.any():
            return out, np.zeros_like(shown)
        for held, tone in self.tones.items():
            mine = shown & ((spots.kind == HELD) == held)
            out[mine, :3] = np.clip(out[mine, :3] * tone, 0, 1)
        toned, left = out.copy(), shown.copy()
        # The other arm's paint is better than none: they are mirror images.
        swapped = spots.place.copy()
        swapped[..., 2] += np.select([spots.kind == LEFT, spots.kind == RIGHT], [-APART, APART], 0)
        for places in (spots.place, swapped):
            for tree, paint in self.known:
                if not left.any():
                    break
                color, found = _look(tree, paint, places[left])
                at = np.flatnonzero(left)[found]
                out.reshape(-1, out.shape[-1])[at, :3] = color[found]
                left.flat[at] = False
        return _feather(out, toned, shown, left)


def _feather(
    out: np.ndarray, toned: np.ndarray, shown: np.ndarray, left: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Let known paint fade where it ends. A ragged edge there gets painted as a crack."""
    # Lone gaps are no edge, nor is the band beside an outline that is never remembered.
    missing = ndimage.binary_opening(left, iterations=RIM + 2)
    known = shown & ~left
    if missing.any():
        within = ndimage.distance_transform_edt(~missing) / (shown.shape[1] * FADE)
        share = np.where(known, np.clip(within, 0, 1), 0)[..., None]
        out[..., :3] = share * out[..., :3] + (1 - share) * toned[..., :3]
        known &= within >= 1
    return out, known
