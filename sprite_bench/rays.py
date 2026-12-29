"""Where a ray first meets a primitive, in the primitive's own frame.

There it spans -1 to 1 along each axis. Every ray is `q + t * d` with larger `t` nearer to the
viewer, so the first surface met is the one with the largest `t`. All functions return whether
the ray hits, `t`, and the direction out of the surface, still in the primitive's frame.
"""

from collections.abc import Callable

import numpy as np

Hits = tuple[np.ndarray, np.ndarray, np.ndarray]
TINY = 1e-12


def _safe(d: np.ndarray) -> np.ndarray:
    return np.where(np.abs(d) < TINY, TINY, d)


def hit_ball(q: np.ndarray, d: np.ndarray) -> Hits:
    a, b = (d * d).sum(-1), q @ d if d.ndim == 1 else np.einsum("...i,...i->...", q, d)
    c = (q * q).sum(-1) - 1
    disc = b**2 - a * c
    t = (-b + np.sqrt(np.maximum(disc, 0))) / a
    return disc >= 0, t, q + t[..., None] * d


def hit_box(q: np.ndarray, d: np.ndarray) -> Hits:
    d = np.broadcast_to(_safe(d), q.shape)
    one, two = (-1 - q) / d, (1 - q) / d
    enter, leave = np.maximum(one, two), np.minimum(one, two)
    face = enter.argmin(axis=-1)
    t = np.take_along_axis(enter, face[..., None], -1)[..., 0]
    out = np.eye(3)[face] * np.sign(d)
    return t >= leave.max(axis=-1), t, out


def hit_rod(q: np.ndarray, d: np.ndarray) -> Hits:
    """A cylinder along its second axis, with flat ends."""
    d = np.broadcast_to(_safe(d), q.shape)
    a = d[..., 0] ** 2 + d[..., 2] ** 2
    b = q[..., 0] * d[..., 0] + q[..., 2] * d[..., 2]
    c = q[..., 0] ** 2 + q[..., 2] ** 2 - 1
    disc = b**2 - a * c
    root = np.sqrt(np.maximum(disc, 0))
    one, two = (-1 - q[..., 1]) / d[..., 1], (1 - q[..., 1]) / d[..., 1]
    wall, end = (-b + root) / a, np.maximum(one, two)
    t = np.minimum(wall, end)
    leave = np.maximum((-b - root) / a, np.minimum(one, two))
    around = (q + t[..., None] * d) * np.array([1.0, 0, 1.0])
    cap = np.sign(d) * np.array([0, 1.0, 0])
    return (disc >= 0) & (t >= leave), t, np.where((end < wall)[..., None], cap, around)


HIT: dict[str, Callable[[np.ndarray, np.ndarray], Hits]] = {
    "ball": hit_ball,
    "box": hit_box,
    "rod": hit_rod,
}
