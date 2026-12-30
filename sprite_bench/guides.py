"""Render a template to depth, normals and surface positions from any angle.

The camera is orthographic, unless it is an eye, as for first-person arms. An angle of 90 shows the creature facing screen-left, the
order classic eight-way sprites are numbered in: 0, 45, 90, 135, 180 are rotations 1-5,
and rotations 6-8 are mirrors of 4-2.
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image

from sprite_bench.rays import HIT
from sprite_bench.templates import Ellipsoid, half_extent

ANGLES = (0, 45, 90, 135, 180)
MARGIN = 0.05
# An eye sees nothing closer than this.
NEAR = 0.06


@dataclass(frozen=True)
class Camera:
    width: int
    height: int
    scale: float  # pixels per unit; for an eye, at one unit away
    ground: float  # pixel row of y = 0; for an eye, of the horizon
    eye: bool = False  # sees with perspective, from the origin

    def to_pixels(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Fractional (column, row) of view-space points; pixel centres are integers."""
        scale = self.scale / np.maximum(-points[..., 2], NEAR) if self.eye else self.scale
        return (
            self.width / 2 - 0.5 + points[..., 0] * scale,
            self.ground - 0.5 - points[..., 1] * scale,
        )


@dataclass(frozen=True)
class View:
    angle: float
    camera: Camera
    mask: np.ndarray  # bool, H x W
    depth: np.ndarray  # view-space z towards the viewer; -inf outside the mask
    normal: np.ndarray  # view-space unit normals
    position: np.ndarray  # object-space surface point under each pixel
    shape: np.ndarray  # index of the ellipsoid under each pixel; -1 outside the mask
    look: np.ndarray | None = None  # object to view space, where a turn by `angle` is not enough

    @property
    def turn(self) -> np.ndarray:
        """Object space to view space."""
        return rotation(self.angle) if self.look is None else self.look


def rotation(angle: float) -> np.ndarray:
    """Object space to view space."""
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def fit_camera(shapes: list[Ellipsoid], cell: tuple[int, int]) -> Camera:
    """One camera that holds the creature at every angle, so its size never changes."""
    width, height = cell
    reach = max(float(np.hypot(e.center[0], e.center[2]) + e.radii.max()) for e in shapes)
    top = max(float(e.center[1] + half_extent(e)[1]) for e in shapes)
    usable = 1 - 2 * MARGIN
    scale = min(width * usable / (2 * reach), height * usable / top)
    return Camera(width, height, scale, height / 2 + top * scale / 2)


def _span(center: np.ndarray, half: np.ndarray, eye: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Lowest and highest x and y a shape can cover, or None when it is behind the eye."""
    if not eye:
        return center[:2] - half[:2], center[:2] + half[:2]
    if center[2] - half[2] > -NEAR:
        return None
    corners = center + half * np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    )
    flat = corners[:, :2] / np.maximum(-corners[:, 2:], NEAR)
    return flat.min(axis=0), flat.max(axis=0)


def render(
    shapes: list[Ellipsoid], camera: Camera, angle: float, look: np.ndarray | None = None
) -> View:
    turn = rotation(angle) if look is None else look
    size = (camera.height, camera.width)
    depth = np.full(size, -np.inf)
    normal = np.zeros((*size, 3))
    shape = np.full(size, -1)
    # For an eye these are slopes: how far aside a ray is, one unit away.
    xs = (np.arange(camera.width) + 0.5 - camera.width / 2) / camera.scale
    ys = (camera.ground - np.arange(camera.height) - 0.5) / camera.scale
    for index, e in enumerate(shapes):
        center, axes = turn @ e.center, turn @ e.axes
        half = half_extent(Ellipsoid(e.part, center, axes, e.radii, e.kind))
        span = _span(center, half, camera.eye)
        if span is None:
            continue
        cols = np.flatnonzero((xs >= span[0][0]) & (xs <= span[1][0]))
        rows = np.flatnonzero((ys >= span[0][1]) & (ys <= span[1][1]))
        if not cols.size or not rows.size:
            continue
        box = np.s_[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
        # In the shape's own frame it is a unit sphere, cube or cylinder. Rays start level
        # with its centre, and one unit along them is one unit of depth.
        to_unit = (axes / e.radii).T
        gx, gy = np.meshgrid(xs[cols], ys[rows])
        if camera.eye:
            ray = np.stack([-gx, -gy, np.ones_like(gx)], axis=-1)
            q, d = (ray * center[2] - center) @ to_unit.T, ray @ to_unit.T
        else:
            gx, gy = gx - center[0], gy - center[1]
            q = gx[..., None] * to_unit[:, 0] + gy[..., None] * to_unit[:, 1]
            d = to_unit[:, 2]
        hit, z, outward = HIT[e.kind](q, d)
        nearer = hit & (z + center[2] > depth[box])
        if camera.eye:
            nearer &= z + center[2] < -NEAR
        outward = outward @ to_unit
        outward /= np.linalg.norm(outward, axis=-1, keepdims=True) + 1e-12
        depth[box] = np.where(nearer, z + center[2], depth[box])
        normal[box] = np.where(nearer[..., None], outward, normal[box])
        shape[box] = np.where(nearer, index, shape[box])
    mask = np.isfinite(depth)
    gx, gy = np.meshgrid(xs, ys)
    z = np.where(mask, depth, 0)
    seen = np.stack([-gx * z, -gy * z, z] if camera.eye else [gx, gy, z], axis=-1)
    return View(angle, camera, mask, depth, normal, seen @ turn, shape, look)


def render_all(
    shapes: list[Ellipsoid], cell: tuple[int, int], angles: tuple[int, ...] = ANGLES
) -> list[View]:
    camera = fit_camera(shapes, cell)
    return [render(shapes, camera, angle) for angle in angles]


def depth_image(view: View) -> Image.Image:
    """Near is white, far is dark grey, background is black: what depth ControlNets expect."""
    out = np.zeros(view.mask.shape, np.uint8)
    if view.mask.any():
        z = view.depth[view.mask]
        span = max(float(np.ptp(z)), 1e-9)
        out[view.mask] = np.round(70 + 185 * (z - z.min()) / span)
    return Image.fromarray(out).convert("RGB")


def shaded_image(view: View) -> Image.Image:
    """A clay-like render: the guide a person, or a chat image model, can read."""
    light = np.array([-0.4, 0.6, 0.7])
    shade = 0.35 + 0.65 * np.clip(view.normal @ (light / np.linalg.norm(light)), 0, 1)
    out = np.full((*view.mask.shape, 3), 225, np.uint8)
    out[view.mask] = np.round(190 * shade[view.mask])[:, None]
    return Image.fromarray(out)


def join(images: list[Image.Image]) -> Image.Image:
    """Lay equal-height images side by side."""
    sheet = Image.new(images[0].mode, (sum(i.width for i in images), images[0].height))
    x = 0
    for image in images:
        sheet.paste(image, (x, 0))
        x += image.width
    return sheet
