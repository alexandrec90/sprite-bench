"""Draw a skin of triangles, and tell for every pixel which spot of the skin it shows."""

from dataclasses import dataclass, replace

import numpy as np

from sprite_bench.guides import NEAR, Camera, View, rotation


@dataclass(frozen=True)
class Skin:
    """Triangles, now and as they were painted: two places for each of the same points."""

    faces: np.ndarray
    points: np.ndarray
    normals: np.ndarray
    rest: np.ndarray
    rest_normals: np.ndarray


def point_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Out of the surface at every point, the mean of the faces around it by their size."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    across = np.cross(b - a, c - a)
    corners = faces.ravel("F")
    out = np.stack(
        [np.bincount(corners, np.tile(across[:, k], 3), len(points)) for k in range(3)], axis=1
    )
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def _candidates(corners: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, ...]:
    """Every pixel in the box around every triangle: which triangle, column and row."""
    limit = np.array([size[1] - 1, size[0] - 1])
    low = np.maximum(np.ceil(corners.min(axis=1)), 0).astype(int)
    high = np.minimum(np.floor(corners.max(axis=1)), limit).astype(int)
    wide, tall = np.maximum(high - low + 1, 0).T
    count = wide * tall
    which = np.repeat(np.arange(len(corners)), count)
    step = np.arange(len(which)) - np.repeat(np.cumsum(count) - count, count)
    return which, low[which, 0] + step % wide[which], low[which, 1] + step // wide[which]


def _shares(corners: np.ndarray, col: np.ndarray, row: np.ndarray) -> np.ndarray:
    """How near a pixel is to each corner of its triangle: all within 0 to 1 inside it."""
    (ax, ay), (bx, by), (cx, cy) = (corners[:, k].T for k in range(3))
    area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
    area = np.where(np.abs(area) < 1e-12, np.inf, area)
    b = ((col - ax) * (cy - ay) - (cx - ax) * (row - ay)) / area
    c = ((bx - ax) * (row - ay) - (col - ax) * (by - ay)) / area
    return np.stack([1 - b - c, b, c], axis=1)


def draw_skin(skin: Skin, camera: Camera, angle: float) -> tuple[View, View]:
    """What is seen, and the same pixels moved to where the skin was when painted."""
    turn = rotation(angle)
    size = (camera.height, camera.width)
    seen = skin.points @ turn.T
    faces = skin.faces
    if camera.eye:
        faces = faces[(seen[faces][:, :, 2] < -NEAR).all(axis=1)]
    corners = np.stack(camera.to_pixels(seen), axis=1)[faces]
    which, col, row = _candidates(corners, size)
    share = _shares(corners[which], col, row)
    inside = (share >= -1e-9).all(axis=1)
    which, col, row, share = which[inside], col[inside], row[inside], share[inside]
    z = seen[faces[which], 2]
    if camera.eye:
        # Even steps across the screen are not even steps along a surface that leads away.
        share = share / z
        share /= share.sum(axis=1, keepdims=True)
    depth = (share * z).sum(axis=1)
    # The nearest is written last, and stays.
    order = np.argsort(depth, kind="stable")
    top = np.full(size, -1)
    top[row[order], col[order]] = order
    mask = top >= 0
    chosen = top[mask]
    owner, share = faces[which[chosen]], share[chosen][:, :, None]

    def spread(values: np.ndarray) -> np.ndarray:
        out = np.zeros((*size, 3))
        out[mask] = (values[owner] * share).sum(axis=1)
        return out

    def directions(values: np.ndarray) -> np.ndarray:
        out = spread(values @ turn.T)
        return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)

    deep = np.full(size, -np.inf)
    deep[mask] = depth[chosen]
    now = directions(skin.normals)
    view = View(angle, camera, mask, deep, now, spread(skin.points), np.where(mask, 0, -1))
    return view, replace(view, position=spread(skin.rest), normal=directions(skin.rest_normals))


def in_front(a: View, b: View) -> tuple[View, np.ndarray]:
    """Two things in one view, and where the first is the nearer."""
    first = a.mask & (a.depth > b.depth)
    pick = first[..., None]
    both = replace(
        a,
        mask=a.mask | b.mask,
        depth=np.where(first, a.depth, b.depth),
        normal=np.where(pick, a.normal, b.normal),
        position=np.where(pick, a.position, b.position),
        shape=np.where(first, a.shape, b.shape),
    )
    return both, first
