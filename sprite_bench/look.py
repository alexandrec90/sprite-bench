"""Draw a bare body and its movements, large, to judge them before anything is painted.

Its left side is tinted blue and its right side orange, so that crossed limbs can be told
apart.
"""

from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

from sprite_bench.animate import ROTATIONS, frame_camera
from sprite_bench.gestures import find_animations
from sprite_bench.guides import View, join, render, shaded_image
from sprite_bench.keys import Animation, Key
from sprite_bench.motion import key_shapes
from sprite_bench.templates import TEMPLATES, Ellipsoid, Template

TINTS = {"l": (0.72, 0.9, 1.2), "r": (1.2, 0.95, 0.7)}
# Pixels across the body's own width or height, whichever is more.
STANDING, MOVING = 260, 150
ANGLES = (0, 45, 90, 180)


def tinted(view: View, shapes: list[Ellipsoid]) -> Image.Image:
    pixels = np.asarray(shaded_image(view)).astype(float)
    sides = np.array([TINTS.get(e.part.rpartition("_")[2], (1.0, 1.0, 1.0)) for e in shapes])
    pixels[view.mask] *= sides[view.shape[view.mask]]
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _scale(template: Template, pixels: int) -> float:
    shapes = key_shapes(template, Key())
    points = np.array([e.center for e in shapes])
    return pixels / float(max(np.ptp(points, axis=0).max(), 0.5))


def standing(template: Template) -> Image.Image:
    """All eight angles in a row, from the front round to its left."""
    shapes = key_shapes(template, Key())
    camera = frame_camera([shapes], _scale(template, STANDING))
    return join([tinted(render(shapes, camera, a), shapes) for a in ROTATIONS])


def moving(template: Template, animation: Animation) -> list[Image.Image]:
    """One picture per key pose, with the angles side by side."""
    poses = [key_shapes(template, key) for key in animation.keys]
    camera = frame_camera(poses, _scale(template, MOVING))
    angles = ANGLES if animation.rotations else (0,)
    return [
        join([tinted(render(shapes, camera, a + key.turn), shapes) for a in angles])
        for key, shapes in zip(animation.keys, poses, strict=True)
    ]


def draw_body(name: str, names: Iterable[str], folder: Path) -> list[Path]:
    """`stand.png`, and for each movement a strip of its poses, top to bottom, and a GIF."""
    template = TEMPLATES[name]
    wanted = find_animations(template, names)
    folder.mkdir(parents=True, exist_ok=True)
    standing(template).save(folder / "stand.png")
    made = [folder / "stand.png"]
    for title, animation in wanted.items():
        frames = moving(template, animation)
        strip = Image.new("RGB", (frames[0].width, sum(f.height for f in frames)))
        for i, frame in enumerate(frames):
            strip.paste(frame, (0, i * frame.height))
        strip.save(folder / f"{title}.png")
        frames[0].save(
            folder / f"{title}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=[key.hold for key in animation.keys],
            loop=0,
        )
        made += [folder / f"{title}.png", folder / f"{title}.gif"]
    return made
