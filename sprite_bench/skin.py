"""Dress any pose in the paint of one painted pose.

Paint inside the guide is looked up through the ellipsoid each pixel lies on. Paint outside
it, such as horns and spikes, is stuck to the nearest ellipsoid and moves with it.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from sprite_bench.correct import blend
from sprite_bench.guides import View, render, rotation
from sprite_bench.templates import Ellipsoid

FLESH = np.array([0.46, 0.05, 0.04])
# Loose paint this much nearer than the body, in template units, is drawn over it.
IN_FRONT = 0.05
# Fingers hang beside the thigh but belong to the hand, so loose paint prefers these parts
# even when another is nearer by up to this many template units.
TIPS = ("hand", "foot", "head", "horn")
TIP_REACH = 0.09
# ... unless its colour is this much nearer to the other part's, judged over a small patch.
CLEARLY = 0.6
TONE = 0.02


@dataclass(frozen=True)
class Skin:
    shapes: list[Ellipsoid]  # the pose that was painted
    painted: dict[int, tuple[View, np.ndarray]]  # by angle, all the way round
    authority: tuple[int, ...] = (0, 90, 180, 270)


def make_skin(shapes: list[Ellipsoid], views: list[View], frames: list[np.ndarray]) -> Skin:
    """Complete the circle by mirroring: the painted pose must be left-right symmetric."""
    painted = {int(v.angle): (v, f) for v, f in zip(views, frames, strict=True)}
    for view, frame in zip(views, frames, strict=True):
        other = int(-view.angle % 360)
        if other not in painted:
            painted[other] = (render(shapes, view.camera, other), frame[:, ::-1])
    return Skin(shapes, painted)


def _stack(shapes: list[Ellipsoid]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([e.center for e in shapes]),
        np.array([e.axes for e in shapes]),
        np.array([e.radii for e in shapes]),
    )


def rest_view(view: View, shapes: list[Ellipsoid], rest: list[Ellipsoid]) -> View:
    """The same pixels, with each surface point moved to where it was in the rest pose."""
    ids = view.shape[view.mask]
    centers, axes, radii = (a[ids] for a in _stack(shapes))
    r_centers, r_axes, r_radii = (a[ids] for a in _stack(rest))
    unit = np.einsum("nji,nj->ni", axes, view.position[view.mask] - centers) / radii
    facing = np.einsum("nji,nj->ni", axes, view.normal[view.mask] @ view.turn) * radii
    normals = np.einsum("nij,nj->ni", r_axes, facing / r_radii)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    position, normal = np.zeros_like(view.position), np.zeros_like(view.normal)
    position[view.mask] = r_centers + np.einsum("nij,nj->ni", r_axes, unit * r_radii)
    normal[view.mask] = normals @ view.turn.T
    return replace(view, position=position, normal=normal)


def flesh(position: np.ndarray) -> np.ndarray:
    """Raw meat, mottled by where it is on the body so that it holds still."""
    x, y, z = np.moveaxis(position * 34, -1, 0)
    mottle = np.sin(x + 1.7 * np.sin(y)) * np.sin(y + 1.3 * np.sin(z)) * np.sin(z + 1.1 * x)
    out = FLESH * (1 + 0.45 * mottle[..., None])
    out[mottle > 0.55] = [0.78, 0.55, 0.42]
    return np.clip(out, 0, 1)


def wound(view: View, frame: np.ndarray) -> np.ndarray:
    """Open gashes in a painted frame without AI, at the same body spots in every view."""
    x, y, z = np.moveaxis(view.position * 9, -1, 0)
    field = np.sin(x * 1.3 + np.sin(y * 1.9)) + np.sin(y * 1.1 + np.sin(z * 2.3)) + np.sin(z + x)
    out = frame.copy()
    rim, inside = view.mask & (field > 1.15), view.mask & (field > 1.45)
    out[rim, :3] = out[rim, :3] * 0.35 + np.array([0.2, 0.0, 0.0])
    out[inside, :3] = flesh(view.position)[inside]
    return out


def _unlike(frame: np.ndarray, area: np.ndarray, owner: np.ndarray, scale: float) -> np.ndarray:
    """How far each pixel's colour is from that of `area` around the pixel's owner in it."""
    spread = TONE * scale
    weight = ndimage.gaussian_filter(area.astype(float), spread) + 1e-9
    tone = np.stack(
        [ndimage.gaussian_filter(frame[..., c] * area, spread) / weight for c in range(3)], axis=-1
    )
    return np.linalg.norm(frame[..., :3] - tone[owner[0], owner[1]], axis=-1)


def _loose(skin: Skin, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Paint outside the guide at the nearest painted angle: object points, owner, colour."""
    near = min(skin.painted, key=lambda a: abs((a - angle + 180) % 360 - 180))
    view, frame = skin.painted[near]
    outside = (frame[..., 3] > 0.5) & ~view.mask
    row, col = np.nonzero(outside)
    camera = view.camera
    gap, owner = ndimage.distance_transform_edt(~view.mask, return_indices=True)
    tips = [i for i, e in enumerate(skin.shapes) if e.part.startswith(TIPS)]
    at_tip = np.isin(view.shape, tips)
    if at_tip.any():
        tip_gap, tip_owner = ndimage.distance_transform_edt(~at_tip, return_indices=True)
        # A trouser edge below the hand is as near to it as a finger, so colour decides.
        tip_like = _unlike(frame, at_tip, tip_owner, camera.scale)
        own_like = _unlike(frame, view.mask & ~at_tip, owner, camera.scale)
        claimed = (tip_gap < gap + TIP_REACH * camera.scale) & (own_like >= CLEARLY * tip_like)
        owner = np.where(claimed, tip_owner, owner)
    o_row, o_col = owner[0][outside], owner[1][outside]
    seen = np.stack(
        [
            (col + 0.5 - camera.width / 2) / camera.scale,
            (camera.ground - 0.5 - row) / camera.scale,
            view.depth[o_row, o_col],
        ],
        axis=-1,
    )
    return seen @ rotation(near), view.shape[o_row, o_col], frame[outside, :3]


def _add_loose(frame: np.ndarray, view: View, shapes: list[Ellipsoid], skin: Skin) -> None:
    points, owner, color = _loose(skin, view.angle)
    if not len(points):
        return
    centers, axes, _ = (a[owner] for a in _stack(shapes))
    r_centers, r_axes, _ = (a[owner] for a in _stack(skin.shapes))
    local = np.einsum("nji,nj->ni", r_axes, points - r_centers)
    seen = (centers + np.einsum("nij,nj->ni", axes, local)) @ rotation(view.angle).T
    x, y = view.camera.to_pixels(seen)
    height, width = view.mask.shape
    order = np.argsort(seen[:, 2])
    added = np.zeros(view.mask.shape, bool)
    # Each speck covers the four pixels around it, so that turning leaves few pinholes.
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        row, col = np.floor(y).astype(int) + dy, np.floor(x).astype(int) + dx
        keep = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        keep[keep] &= seen[keep, 2] > view.depth[row[keep], col[keep]] + IN_FRONT
        chosen = order[keep[order]]
        frame[row[chosen], col[chosen], :3] = color[chosen]
        frame[row[chosen], col[chosen], 3] = 1
        added[row[chosen], col[chosen]] = True
    solid = frame[..., 3] > 0.5
    pinholes = ndimage.binary_closing(solid, iterations=1) & ~solid
    if pinholes.any():
        at = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
        frame[pinholes] = frame[at[0][pinholes], at[1][pinholes]]
    # Specks that came away from the body would hover beside it.
    labels, _ = ndimage.label(frame[..., 3] > 0.5)
    frame[~np.isin(labels, np.unique(labels[view.mask]))] = 0


def dress(view: View, shapes: list[Ellipsoid], skin: Skin, torn: bool = False) -> np.ndarray:
    """Paint one view of `shapes`. `torn` shows raw flesh where the paint never reached,
    which after a burst is the inside of each piece."""
    rest = rest_view(view, shapes, skin.shapes)
    color, covered = blend([skin.painted[a] for a in skin.authority], rest)
    frame = np.zeros((*view.mask.shape, 4))
    frame[covered, :3] = color[covered]
    bare = view.mask & ~covered
    if torn or not covered.any():
        frame[bare, :3] = flesh(rest.position)[bare]
    elif bare.any():
        at = ndimage.distance_transform_edt(~covered, return_distances=False, return_indices=True)
        # Unpainted spots are creases and undersides, so a little darker than their edge.
        frame[bare, :3] = frame[at[0][bare], at[1][bare], :3] * 0.8
    frame[view.mask, 3] = 1
    _add_loose(frame, view, shapes, skin)
    return frame
