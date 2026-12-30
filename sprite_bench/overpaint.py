"""Paint whole first-person frames, using the posed 3D scene only as the sketch underneath.

Paint carried on a model shows the model: hard edges, one texture stretched over every pose.
Here a painter goes over each finished frame, hand and weapon together, and the outline is
whatever was painted.
"""

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from scipy import ndimage

from sprite_bench.comfy import Comfy, PaintJob
from sprite_bench.guides import View, depth_image

# Muted green, which neither skin, fire nor steel is: colour then tells paint from paper. On
# pale paper SDXL draws clean illustrations instead of painting in oils.
PAPER = np.array([0.36, 0.45, 0.43])
UNLIKE = 0.13  # colour difference from the paper that counts as paint
PIXELS = 1024 * 1024  # what SDXL paints best
PLATE = (1024, 1024)
BLOCK = 64
LOOSE = 0.012  # share of the painting's width around the sketch that is painted too
STRAY = 0.003  # and how much of that is kept: further out lies a halo, not brushwork
SURE = 0.005  # and how far inside the sketch it is certainly paint
PAD = 0.06
# The freedom left where a frame starts from earlier paint. More would let every frame invent
# its own scars, less would leave the joins to be seen.
TOUCH = 0.42
# The guide says nothing of fire, so more freedom paints a glass ball in one frame and a puff of
# smoke in the next.
FIRE = 0.55
FRESH = 4  # pixels across, at least, of a patch worth painting freely

MADE_FROM = "sprite-bench job"  # the note in a kept painting

Window = tuple[int, int, int, int]  # left, top, right, bottom


@dataclass(frozen=True)
class Brush:
    prompt: str
    negative: str
    freedom: float = 0.6  # 0 leaves the sketch as it is, 1 ignores its colours
    seed: int = 1
    steps: int = 28
    control_strength: float = 0.6
    control_end: float = 0.7
    plate: str | None = None  # a painting whose brushwork to follow, as ComfyUI names it
    plate_weight: float = 0.6  # more turns skin to polished wood


@dataclass(frozen=True)
class Sketch:
    """What a painting starts from, the size of the screen or some multiple of it."""

    frame: np.ndarray  # RGBA
    view: View
    known: np.ndarray  # already in paint from an earlier frame
    fire: np.ndarray  # hidden by something that glows


def paint_plate(style: str, seed: int, steps: int, comfy: Comfy) -> Image.Image:
    """One painting in the style, from words alone. Every frame then follows it: words by
    themselves give each frame its own idea of the style, and a tidy one."""
    side = PLATE[0]
    job = PaintJob(
        prompt=f"{style}, close-up of a muscular barbarian's arm and fist gripping an axe",
        negative="photo, 3d render, smooth, digital art, comic, line art, text, signature, border",
        guide=comfy.put_image(Image.new("RGB", (side, side))),
        size=PLATE,
        seed=seed,
        steps=steps,
        control_strength=0.0,
        control_end=0.0,
        checkpoint=comfy.settings.checkpoint,
    )
    return comfy.run(job)


def window_around(masks: list[np.ndarray], screen: tuple[int, int]) -> Window:
    """What holds every mask, on a screen of this size. All frames share it, so brushstrokes
    stay the same size. The masks may be smaller pictures of the same screen."""
    seen = np.any(masks, axis=0)
    width, height = screen
    if not seen.any():
        return 0, 0, width, height
    scale = width / seen.shape[1]
    rows, cols = np.flatnonzero(seen.any(axis=1)), np.flatnonzero(seen.any(axis=0))
    pad = PAD * width
    left, right = cols[0] * scale - pad, (cols[-1] + 1) * scale + pad
    top, bottom = rows[0] * scale - pad, (rows[-1] + 1) * scale + pad
    # Neither a slot nor a tower: SDXL repeats its subject in those.
    middle, wide = (left + right) / 2, max(right - left, 0.75 * (bottom - top))
    top = min(top, bottom - wide / 1.9)
    left, right = middle - wide / 2, middle + wide / 2
    return (
        max(0, round(left)),
        max(0, round(top)),
        min(width, round(right)),
        min(height, round(bottom)),
    )


def painting_size(window: Window) -> tuple[int, int]:
    wide, tall = window[2] - window[0], window[3] - window[1]
    grow = (PIXELS / (wide * tall)) ** 0.5
    across, down = (max(BLOCK, round(side * grow / BLOCK) * BLOCK) for side in (wide, tall))
    return across, down


def _picture(values: np.ndarray, size: tuple[int, int]) -> Image.Image:
    pixels = np.round(np.clip(values, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS).convert("RGB")


def cut_from_paper(painting: np.ndarray, sketched: np.ndarray) -> np.ndarray:
    """The painting with alpha: painted wherever the sketch surely is, and around its outline
    wherever the colour is not the paper's."""
    width = sketched.shape[1]
    inside = ndimage.distance_transform_edt(sketched)
    outside = ndimage.distance_transform_edt(~sketched)
    paint = np.abs(painting - PAPER).max(axis=-1) > UNLIKE
    sure = inside > max(1.0, width * SURE)
    solid = sure | (paint & (outside <= width * STRAY))
    solid = ndimage.binary_opening(solid) | sure
    # Spatter that touches nothing would flicker from frame to frame.
    labels, _ = ndimage.label(solid)
    solid = np.isin(labels, np.setdiff1d(np.unique(labels[sketched & solid]), [0]))
    return np.dstack([painting, solid.astype(float)])


def _wet(sketch: Sketch, box: tuple[slice, slice], freedom: float) -> tuple[np.ndarray, float]:
    """How freely each pixel is painted, as a share of the most that any is, which is second."""
    sketched, fire = sketch.frame[box][..., 3] > 0.5, sketch.fire[box]
    loose = ndimage.distance_transform_edt(~sketched) <= sketched.shape[1] * LOOSE
    wet = np.where(loose, min(TOUCH, freedom), 0.0)
    # Specks left over between known paint are not worth painting the frame freely for.
    fresh = ndimage.binary_opening(sketched & ~sketch.known[box] & ~fire, iterations=FRESH)
    for patch, much in ((fire, min(FIRE, freedom)), (fresh, freedom)):
        if patch.any():
            wet[ndimage.binary_dilation(patch, iterations=2 * FRESH) & loose] = much
    most = max(float(wet.max()), 1e-6)
    return wet / most, most


def paint_over(
    sketch: Sketch, window: Window, brush: Brush, kept: Path, comfy: Comfy
) -> np.ndarray:
    """The frame painted anew. The painting itself, larger and still on its paper, is `kept`."""
    left, top, right, bottom = window
    box = np.s_[top:bottom, left:right]
    frame, view = sketch.frame[box], sketch.view
    sketched = frame[..., 3] > 0.5
    if not sketched.any():
        return sketch.frame
    size = painting_size(window)
    near = replace(view, mask=view.mask[box], depth=view.depth[box])
    wet, freedom = _wet(sketch, box, brush.freedom)
    start = frame[..., :3] * frame[..., 3:] + PAPER * (1 - frame[..., 3:])
    job = PaintJob(
        prompt=brush.prompt,
        negative=brush.negative,
        guide=comfy.put_image(depth_image(near).resize(size, Image.Resampling.BICUBIC)),
        size=size,
        # The noise a painting came from, put on it again, burns it in.
        seed=brush.seed + int(sketch.known.any()),
        # ComfyUI spends every step on what little a light touch changes.
        steps=max(1, round(brush.steps * freedom / max(brush.freedom, 1e-6))),
        control_strength=brush.control_strength,
        control_end=brush.control_end,
        reference=brush.plate,
        reference_weight=brush.plate_weight,
        style_only=True,
        init=comfy.put_image(_picture(start, size)),
        mask=comfy.put_image(_picture(wet, size)),
        graded=True,
        denoise=freedom,
        checkpoint=comfy.settings.checkpoint,
    )
    painting = _painted(job, kept, comfy)
    small = painting.resize((right - left, bottom - top), Image.Resampling.LANCZOS)
    out = np.zeros_like(sketch.frame)
    out[box] = cut_from_paper(np.asarray(small, float) / 255, sketched)
    return out


def _painted(job: PaintJob, kept: Path, comfy: Comfy) -> Image.Image:
    """The painting of this very job when `kept` is one, so a run that was cut off goes on
    where it stopped. Images go by names made from their content, so the job names them all."""
    made_from = hashlib.sha256(json.dumps(vars(job), sort_keys=True).encode()).hexdigest()
    if kept.is_file():
        with Image.open(kept) as image:
            if image.info.get(MADE_FROM) == made_from:
                return image.convert("RGB")
    painting = comfy.run(job)
    note = PngInfo()
    note.add_text(MADE_FROM, made_from)
    # Never leave half a file under the name.
    part = kept.with_suffix(".part")
    painting.save(part, "PNG", pnginfo=note)
    part.replace(kept)
    return painting


def frame_prompt(subject: str, weapon: str, pose: dict[str, float], style: str) -> str:
    """What this one frame shows. A flame that goes unnamed is painted as something else."""
    held = f"{subject}, hand gripping {weapon}, seen from behind, pointing away into the distance"
    scene = [held if weapon else f"{subject}, hands"]
    if any(pose.get(name, 0) > 0 for name in ("glow", "glow_r", "glow_l")):
        scene.append("conjuring roaring magic flames between the hands")
    if pose.get("flash", 0) > 0:
        scene.append("burst of fire from the muzzle")
    return f"{', '.join(scene)}, seen from the player's own eyes, {style}, plain background"
