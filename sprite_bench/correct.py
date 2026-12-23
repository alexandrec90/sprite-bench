"""Pull painted frames back onto the guide: cut out, align, and share paint between views.

Frames are float RGBA arrays in 0..1, one per guide view and the same size as it.
"""

from itertools import pairwise

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.signal import fftconvolve

from sprite_bench.guides import View, rotation

KEY_TOLERANCE = 0.08
# How far two surfaces may sit apart, in template units, and still be the same point.
SAME_SURFACE = 0.035
# Surfaces turned further from a source camera than this carry stretched, useless paint.
MIN_FACING = 0.2
SHARPNESS = 6


def to_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGBA"), float) / 255


def to_image(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(np.round(np.clip(frame, 0, 1) * 255).astype(np.uint8), "RGBA")


def cut_out(frame: np.ndarray, near: np.ndarray | None = None) -> np.ndarray:
    """Make the background transparent, keeping any transparency the image came with.

    Background is whatever resembles the border colour and connects to the border.
    `near` is a guide silhouette: its inside is kept, and anything far from it dropped.
    """
    out = frame.copy()
    if frame[..., 3].min() > 0.5:
        rgb = frame[..., :3]
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        alike = np.abs(rgb - np.median(border, axis=0)).max(axis=-1) < KEY_TOLERANCE
        labels, _ = ndimage.label(alike)
        edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        solid = ~np.isin(labels, np.unique(edge[edge > 0]))
        solid = ndimage.binary_opening(solid, iterations=1)
        if near is not None:
            # Well inside the guide is figure, even where skin matches the backdrop.
            inset = max(1, round(near.shape[0] * 0.01))
            solid |= ndimage.distance_transform_edt(near) > inset
            solid = ndimage.binary_closing(solid, iterations=inset) | solid
        out[..., 3] = solid
    if near is not None:
        reach = max(4, round(near.shape[0] * 0.09))
        out[..., 3] *= ndimage.distance_transform_edt(~near) <= reach
    return out


def bleed(frame: np.ndarray) -> np.ndarray:
    """Fill the background with the nearest figure colour, so a repaint near the edge
    picks up skin instead of backdrop."""
    solid = frame[..., 3] > 0.5
    if not solid.any():
        return frame.copy()
    row, col = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    out = frame[row, col]
    out[..., 3] = 1
    return out


def _runs(occupied: np.ndarray) -> list[tuple[int, int]]:
    edges = np.flatnonzero(np.diff(np.concatenate([[0], occupied.astype(int), [0]])))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def split_sheet(sheet: np.ndarray, count: int) -> list[np.ndarray]:
    """Cut a cut-out sheet into `count` figures at its widest empty gaps.

    Falls back to equal columns when figures touch and there are too few gaps.
    """
    columns = (sheet[..., 3] > 0.5).sum(axis=0) > 2
    runs = _runs(columns)
    if len(runs) < count:
        edges = np.linspace(0, sheet.shape[1], count + 1).round().astype(int)
        return [sheet[:, a:b] for a, b in pairwise(edges)]
    while len(runs) > count:
        gaps = [runs[i + 1][0] - runs[i][1] for i in range(len(runs) - 1)]
        i = int(np.argmin(gaps))
        runs[i : i + 2] = [(runs[i][0], runs[i + 1][1])]
    return [sheet[:, a:b] for a, b in runs]


def _bounds(mask: np.ndarray) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def place(frame: np.ndarray, shape: tuple[int, ...], zoom: float, dy: float, dx: float):
    """Scale a frame about its top-left corner, then shift it, onto a canvas of `shape`."""
    flat = frame.copy()
    flat[..., :3] *= frame[..., 3:]
    if zoom < 1:
        blur = 0.4 * (1 / zoom - 1)
        flat = ndimage.gaussian_filter(flat, (blur, blur, 0))
    out = np.stack(
        [
            ndimage.affine_transform(
                flat[..., c], [1 / zoom] * 2, (-dy / zoom, -dx / zoom), tuple(shape[:2]), order=1
            )
            for c in range(4)
        ],
        axis=-1,
    )
    out[..., :3] = np.where(out[..., 3:] > 1e-6, out[..., :3] / np.maximum(out[..., 3:], 1e-6), 0)
    return np.clip(out, 0, 1)


def fit_by_height(frame: np.ndarray, target: np.ndarray, zoom: float | None = None) -> np.ndarray:
    """Match height, centre and feet to the guide: the least an imported figure needs."""
    solid = frame[..., 3] > 0.5
    if not solid.any():
        raise ValueError("nothing was left after removing the background")
    top, bottom, left, right = _bounds(solid)
    g_top, g_bottom, g_left, g_right = _bounds(target)
    zoom = zoom or (g_bottom - g_top) / (bottom - top)
    dx = (g_left + g_right) / 2 - zoom * (left + right) / 2
    return place(frame, target.shape, zoom, g_bottom - zoom * bottom, dx)


def align(frame: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Find the scale and shift that best overlap the figure with the guide silhouette."""
    solid = frame[..., 3] > 0.5
    if not solid.any():
        raise ValueError("nothing was left after removing the background")
    step = max(1, target.shape[0] // 160)
    goal = target[::step, ::step].astype(float)
    best = (-1.0, 1.0, 0.0, 0.0)
    for zoom in np.linspace(0.8, 1.25, 19):
        rows = np.arange(0, solid.shape[0], step / zoom).round().astype(int)
        cols = np.arange(0, solid.shape[1], step / zoom).round().astype(int)
        rows, cols = rows[rows < solid.shape[0]], cols[cols < solid.shape[1]]
        shape = solid[np.ix_(rows, cols)].astype(float)
        overlap = fftconvolve(goal, shape[::-1, ::-1])
        score = overlap / (goal.sum() + shape.sum() - overlap)
        r, c = np.unravel_index(int(np.argmax(score)), score.shape)
        if score[r, c] > best[0]:
            dy, dx = (r - shape.shape[0] + 1) * step, (c - shape.shape[1] + 1) * step
            best = (float(score[r, c]), float(zoom), float(dy), float(dx))
    return place(frame, target.shape, *best[1:])


def project(source: View, paint: np.ndarray, target: View) -> tuple[np.ndarray, np.ndarray]:
    """Carry paint from one view to another through the guide's surface.

    Returns colour (H x W x 3) and confidence (H x W): zero where the source camera
    cannot see that point, highest where it faces the point squarely.
    """
    turn = rotation(source.angle)
    points = target.position[target.mask] @ turn.T
    normals = target.normal[target.mask] @ rotation(target.angle) @ turn.T
    x, y = source.camera.to_pixels(points)
    spot = np.stack([y, x])
    flat = np.concatenate([paint[..., :3] * paint[..., 3:], paint[..., 3:]], axis=-1)
    taken = np.stack([ndimage.map_coordinates(flat[..., c], spot, order=1) for c in range(4)], -1)
    row = np.clip(np.round(y).astype(int), 0, source.camera.height - 1)
    col = np.clip(np.round(x).astype(int), 0, source.camera.width - 1)
    # Depth changes quickly on slanted surfaces, so allow for a pixel of slope there.
    facing = np.clip(normals[:, 2], 0, 1)
    slack = SAME_SURFACE + 1 / (source.camera.scale * np.maximum(facing, MIN_FACING))
    visible = np.abs(source.depth[row, col] - points[:, 2]) < slack
    usable = visible & (facing > MIN_FACING) & (taken[:, 3] > 0.5)
    color = np.zeros((*target.mask.shape, 3))
    trust = np.zeros(target.mask.shape)
    color[target.mask] = taken[:, :3] / np.maximum(taken[:, 3:], 1e-6)
    trust[target.mask] = np.where(usable, facing, 0)
    return color, trust


def share_paint(
    views: list[View], frames: list[np.ndarray], authority: tuple[int, ...]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Repaint every view from the authority views only.

    The blend depends on the surface point, not on the view being filled, so one point
    gets one colour everywhere. Returns the frames and, per view, the mask of guide pixels
    no authority view could see; those, and anything outside the guide such as horns,
    keep the frame's own paint.
    """
    sources = [(v, f) for v, f in zip(views, frames, strict=True) if v.angle in authority]
    if not sources:
        raise ValueError(f"none of the views are at the authority angles {authority}")
    out, holes = [], []
    for view, frame in zip(views, frames, strict=True):
        total, weight = np.zeros((*view.mask.shape, 3)), np.zeros(view.mask.shape)
        for source, paint in sources:
            color, trust = project(source, paint, view)
            total += color * (trust**SHARPNESS)[..., None]
            weight += trust**SHARPNESS
        covered = weight > 0
        new = frame.copy()
        new[covered, :3] = total[covered] / weight[covered][:, None]
        new[covered, 3] = 1
        out.append(new)
        holes.append(view.mask & ~covered)
    return out, holes


def disagreement(views: list[View], frames: list[np.ndarray]) -> float:
    """Average colour difference, 0-100, at surface points two neighbouring views share."""
    gaps = []
    for i in range(len(views) - 1):
        color, trust = project(views[i], frames[i], views[i + 1])
        both = (trust > 0) & (frames[i + 1][..., 3] > 0.5)
        gaps.append(np.abs(color - frames[i + 1][..., :3])[both].mean(axis=-1))
    joined = np.concatenate(gaps) if gaps else np.zeros(0)
    return float(joined.mean() * 100) if joined.size else 0.0
