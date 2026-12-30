"""Paint a creature once, then export every frame of its animations.

It is painted standing, and once more wounded. Both paintings are then carried through the
key poses, so nothing changes between frames but the pose.
"""

import contextlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from sprite_bench.bench import Options, Session, correct, make_views
from sprite_bench.comfy import Comfy, ComfyError, running
from sprite_bench.correct import align, to_image
from sprite_bench.cutout import cut_out
from sprite_bench.finish import on_backdrop, share_palette, shrink
from sprite_bench.gestures import find_animations
from sprite_bench.gore import RED, add_blood, sources
from sprite_bench.guides import Camera, View, render
from sprite_bench.motion import NAMES, Animation, Key, key_shapes
from sprite_bench.painters import PAINTERS, Brief, repaint
from sprite_bench.skin import Skin, dress, make_skin, wound
from sprite_bench.templates import TEMPLATES, Ellipsoid, half_extent

ROTATIONS = tuple(range(0, 360, 45))
# Room around the shapes for horns and blood, in template units.
ROOM = 0.22
# Each frame being drawn holds a few hundred megabytes, so not one per core.
WORKERS = 4
PREVIEW = (0, 1, 2, 4)
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WOUNDS = (
    "mortally wounded, drenched in blood, deep open gashes, torn skin, exposed ribs and "
    "raw red muscle, gore"
)


@dataclass(frozen=True)
class Plan:
    template: str = "humanoid"
    painter: str = "sdxl-sheet"
    names: tuple[str, ...] = NAMES
    height: int = 64
    colors: int = 48
    sprite: str = "MONS"
    wounds: str = WOUNDS
    wound_strength: float = 0.55
    blood: tuple[int, int, int] = RED
    source: Path | None = None  # an earlier result whose painting to use again


@dataclass(frozen=True)
class Sprite:
    animation: str
    file: str
    frame: np.ndarray
    ground: int
    hold: int = 150  # milliseconds


def frame_camera(poses: list[list[Ellipsoid]], scale: float) -> Camera:
    """One canvas for a whole animation, at the scale the creature was painted."""
    every = [e for shapes in poses for e in shapes]
    reach = max(float(np.hypot(e.center[0], e.center[2]) + e.radii.max()) for e in every)
    top = max(float(e.center[1] + half_extent(e)[1]) for e in every)
    width = 2 * int(np.ceil((reach + ROOM) * scale))
    height = int(np.ceil((top + 2 * ROOM) * scale))
    return Camera(width, height, scale, height - ROOM * scale)


def _painted(session: Session) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The creature whole, and wounded."""
    painter = PAINTERS[session.options.painters[0]]
    frames = painter.paint(session.views, session.brief, session.comfy)
    clean = [cut_out(f, v.mask) for f, v in zip(frames, session.views, strict=True)]
    whole = correct(session, clean, "project-inpaint" if session.comfy else "project")
    return whole, [wound(v, f) for v, f in zip(session.views, whole, strict=True)]


def _wounded(session: Session, whole: list[np.ndarray], plan: Plan) -> list[np.ndarray]:
    """Have SDXL paint wounds over the finished creature, then make the angles agree."""
    if session.comfy is None:
        raise ComfyError("painting wounds needs ComfyUI")
    brief = replace(
        session.brief,
        subject=f"{session.brief.subject}, {plan.wounds}",
        refine=plan.wound_strength,
        reference=None,
    )
    frames = repaint(session.views, whole, None, brief, session.comfy)
    clean = [cut_out(f, v.mask) for f, v in zip(frames, session.views, strict=True)]
    aligned = [align(f, v.mask) for f, v in zip(clean, session.views, strict=True)]
    painted = correct(replace(session, brief=brief), aligned, "project")
    # SDXL is shy about injuries and mostly adds blood, so open the gashes here.
    return [wound(v, f) for v, f in zip(session.views, painted, strict=True)]


def draw_key(
    template: str, key: Key, camera: Camera, angle: float, skin: Skin, blood: tuple[int, int, int]
) -> np.ndarray:
    chosen = TEMPLATES[template]
    shapes = key_shapes(chosen, key)
    view = render(shapes, camera, angle + key.turn)
    frame = dress(view, shapes, skin, torn=key.burst > 0)
    if not (key.bleed or key.pool):
        return frame
    whole = key_shapes(chosen, replace(key, burst=0))
    return add_blood(frame, view, key, sources(whole, key.burst > 0), blood)


def draw_animation(
    plan: Plan, animation: Animation, skins: tuple[Skin, Skin], factor: float
) -> tuple[list[list[np.ndarray]], int]:
    """Small frames by key, then angle, and the pixel row of the ground."""
    chosen = TEMPLATES[plan.template]
    scale = skins[0].painted[0][0].camera.scale
    camera = frame_camera([key_shapes(chosen, k) for k in animation.keys], scale)
    angles = ROTATIONS if animation.rotations else (0,)

    def draw(job: tuple[Key, int]) -> np.ndarray:
        key, angle = job
        frame = draw_key(plan.template, key, camera, angle, skins[key.torn], plan.blood)
        return shrink(frame, factor)

    # Nearly all the time is spent inside numpy and scipy, which let threads overlap.
    with ThreadPoolExecutor(WORKERS) as pool:
        flat = list(pool.map(draw, [(key, a) for key in animation.keys for a in angles]))
    step = len(angles)
    out = [flat[i : i + step] for i in range(0, len(flat), step)]
    return out, round(camera.ground * factor)


def frame_labels(count: int) -> list[str]:
    """A to Z, or AA to ZZ for every frame of a set too big for one letter."""
    if count <= len(LETTERS):
        return list(LETTERS[:count])
    if count > len(LETTERS) ** 2:
        raise ValueError(f"{count} frames are too many for one set; ask for fewer animations")
    return [a + b for a in LETTERS for b in LETTERS][:count]


def make_sprites(plan: Plan, skins: tuple[Skin, Skin], factor: float) -> list[Sprite]:
    known = find_animations(TEMPLATES[plan.template], plan.names)
    sprites: list[Sprite] = []
    letters = iter(frame_labels(sum(len(known[name].keys) for name in plan.names)))
    for name in plan.names:
        print(f"{name} ...", flush=True)
        frames, ground = draw_animation(plan, known[name], skins, factor)
        for key, turned in zip(known[name].keys, frames, strict=True):
            letter = next(letters)
            for number, frame in enumerate(turned, start=1):
                # Rotation 0 means the frame is used whatever the viewing angle.
                rotation = number if len(turned) > 1 else 0
                file = f"{plan.sprite}{letter}{rotation}.png"
                sprites.append(Sprite(name, file, frame, ground, key.hold))
    small = share_palette([s.frame for s in sprites], plan.colors)
    return [replace(s, frame=f) for s, f in zip(sprites, small, strict=True)]


def preview(sprites: list[Sprite], animation: Animation) -> list[Image.Image]:
    """Frames of a GIF: several angles side by side, or the only one."""
    per_key = len(ROTATIONS) if animation.rotations else 1
    shown = PREVIEW if animation.rotations else (0,)
    return [
        on_backdrop(np.concatenate([sprites[i + a].frame for a in shown], axis=1))
        for i in range(0, len(sprites), per_key)
    ]


def export_animations(plan: Plan, sprites: list[Sprite], folder: Path) -> None:
    known = find_animations(TEMPLATES[plan.template], plan.names)
    (folder / "sprites").mkdir(parents=True, exist_ok=True)
    offsets = {}
    for s in sprites:
        to_image(s.frame).save(folder / "sprites" / s.file)
        offsets[s.file] = {
            "animation": s.animation,
            "x": s.frame.shape[1] // 2,
            "y": s.ground,
            "ms": s.hold,
            "loop": known[s.animation].loop,
        }
    text = json.dumps(offsets, indent=2) + "\n"
    (folder / "sprites" / "offsets.json").write_text(text, encoding="utf-8")
    cards = []
    for name in plan.names:
        images = preview([s for s in sprites if s.animation == name], known[name])
        delays = [key.hold for key in known[name].keys]
        if not known[name].rotations:
            delays[-1] = 1500
        images[0].save(
            folder / f"{name}.gif",
            save_all=True,
            append_images=images[1:],
            duration=delays,
            loop=0,
        )
        strip = Image.new("RGB", (images[0].width, images[0].height * len(images)))
        for i, image in enumerate(images):
            strip.paste(image, (0, i * image.height))
        strip.save(folder / f"{name}-frames.png")
        cards.append(
            f'<h2>{name}</h2><a href="{name}-frames.png"><img src="{name}.gif" alt="{name}"></a>'
        )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Animations</title><style>
body {{ font: 15px/1.5 system-ui; background: #1d1d22; color: #e6e6ea; margin: 24px; }}
img {{ image-rendering: pixelated; max-width: 100%; }} p {{ color: #b4b4bd; }}
</style></head><body>
<p>{len(sprites)} sprites, {plan.height} px tall, in <code>sprites/</code>.
Click an animation to see its frames.</p>
{"".join(cards)}
<h2>Painted</h2><img src="whole.png" alt="painted creature"><br><img src="torn.png" alt="wounded">
</body></html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")


def standing_height(views: list[View]) -> int:
    return max(int(np.ptp(np.flatnonzero(v.mask.any(axis=1)))) + 1 for v in views)


def read_painting(folder: Path, views: list[View]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The creature whole and wounded, as an earlier run painted it."""
    return read_strip(folder / "whole.png", views), read_strip(folder / "torn.png", views)


def read_strip(path: Path, views: list[View]) -> list[np.ndarray]:
    """One saved painting, cut back into a frame for each view."""
    height, width = views[0].mask.shape
    if not path.is_file():
        raise ValueError(f"no painting to use again: {path} is missing")
    with Image.open(path) as image:
        strip = np.asarray(image.convert("RGBA")) / 255
    if strip.shape[:2] != (height, width * len(views)):
        raise ValueError(f"{path} was painted on another body, or by another version")
    return np.split(strip, len(views), axis=1)


def _paint(
    plan: Plan, brief: Brief, folder: Path, comfy: Comfy | None, views: list[View]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    options = Options(template=plan.template, painters=(plan.painter,))
    session = Session(options, brief, folder, views)
    with contextlib.ExitStack() as stack:
        if PAINTERS[plan.painter].uses_comfy and comfy is not None:
            session.comfy = stack.enter_context(running(comfy, Path("logs/comfyui.log")))
        print("painting ...", flush=True)
        whole, torn = _painted(session)
        if session.comfy is not None:
            print("wounding ...", flush=True)
            torn = _wounded(session, whole, plan)
    return whole, torn


def run_animate(plan: Plan, brief: Brief, folder: Path, comfy: Comfy | None) -> list[Sprite]:
    # A misspelt or broken movement should be known before minutes of painting, not after.
    known = find_animations(TEMPLATES[plan.template], plan.names)
    frame_labels(sum(len(a.keys) for a in known.values()))
    views = make_views(plan.template, "stand")
    folder.mkdir(parents=True, exist_ok=True)
    if plan.source is None:
        whole, torn = _paint(plan, brief, folder, comfy, views)
    else:
        whole, torn = read_painting(plan.source, views)
    to_image(np.concatenate(whole, axis=1)).save(folder / "whole.png")
    to_image(np.concatenate(torn, axis=1)).save(folder / "torn.png")
    shapes = key_shapes(TEMPLATES[plan.template], Key())
    skins = make_skin(shapes, views, whole), make_skin(shapes, views, torn)
    sprites = make_sprites(plan, skins, plan.height / standing_height(views))
    export_animations(plan, sprites, folder)
    return sprites
