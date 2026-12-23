"""Blood: spray that arcs and falls, and a pool that spreads. Seeded, so it repeats."""

import numpy as np
from PIL import Image, ImageDraw

from sprite_bench.correct import to_array, to_image
from sprite_bench.guides import View, rotation
from sprite_bench.motion import GRAVITY, Key, chunks
from sprite_bench.templates import Ellipsoid

DROPS = 70
RED = (150, 8, 8)


def parse_color(text: str) -> tuple[int, int, int]:
    digits = text.lstrip("#")
    if len(digits) != 6 or any(c not in "0123456789abcdefABCDEF" for c in digits):
        raise ValueError(f"not a colour like 960808: {text!r}")
    return int(digits[:2], 16), int(digits[2:4], 16), int(digits[4:], 16)


def sources(shapes: list[Ellipsoid], everywhere: bool) -> np.ndarray:
    """Where blood comes from: the chest, or every joint when the body bursts."""
    pieces = chunks(shapes)
    names = list(pieces) if everywhere else ["core"]
    return np.array([np.mean([shapes[i].center for i in pieces[n]], axis=0) for n in names])


def spray(origins: np.ndarray, seconds: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Positions and radii of the drops, in template units; landed drops lie flat at y = 0."""
    rng = np.random.default_rng(seed)
    start = np.repeat(origins, DROPS // len(origins) + 1, axis=0)
    count = len(start)
    speed = rng.normal(0, 0.75, (count, 3)) + np.array([0, 0.9, 0])
    points = start + rng.normal(0, 0.05, (count, 3)) + speed * seconds
    points[:, 1] -= GRAVITY * seconds**2 / 2
    points[:, 1] = np.maximum(points[:, 1], 0)
    return points, rng.uniform(0.01, 0.034, count)


def _shade(color: tuple[int, int, int], factor: float) -> tuple[int, int, int, int]:
    red, green, blue = (min(255, round(c * factor)) for c in color)
    return red, green, blue, 255


def _dot(draw: ImageDraw.ImageDraw, at: tuple[float, float], size: tuple[float, float], fill):
    (x, y), (rx, ry) = at, size
    draw.ellipse((x - rx, y - ry, x + rx, y + ry), fill=fill)


def add_blood(
    frame: np.ndarray,
    view: View,
    key: Key,
    origins: np.ndarray,
    color: tuple[int, int, int] = RED,
) -> np.ndarray:
    """Pool behind the body, drops in front of or behind it by depth."""
    camera = view.camera
    height, width = view.mask.shape
    back = Image.new("RGBA", (width, height))
    front = Image.new("RGBA", (width, height))
    if key.pool:
        middle, floor = width / 2, camera.ground - 1
        for grow, factor in ((1.0, 0.6), (0.7, 0.85)):
            size = (key.pool * grow * camera.scale, key.pool * grow * camera.scale * 0.09)
            _dot(ImageDraw.Draw(back), (middle, floor), size, _shade(color, factor))
    if key.bleed:
        points, radii = spray(origins, key.bleed)
        seen = points @ rotation(view.angle).T
        x, y = camera.to_pixels(seen)
        shades = np.random.default_rng(1).choice([0.6, 1.0, 1.25], len(points))
        for i in range(len(points)):
            row, col = round(float(y[i])), round(float(x[i]))
            if not (0 <= row < height and 0 <= col < width):
                continue
            layer = front if seen[i, 2] > view.depth[row, col] else back
            radius = float(radii[i]) * camera.scale
            flat = 0.4 if points[i, 1] <= 0 else 1.0
            _dot(
                ImageDraw.Draw(layer), (col, row), (radius, radius * flat), _shade(color, shades[i])
            )
    back.alpha_composite(to_image(frame))
    back.alpha_composite(front)
    return to_array(back)
