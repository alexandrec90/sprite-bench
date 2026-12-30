"""Interchangeable ways to get five painted frames for a set of guide views.

Every painter returns opaque or transparent RGBA frames the size of the guide cells.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

from sprite_bench.comfy import Comfy, ComfyError, PaintJob
from sprite_bench.correct import fit_by_height, split_sheet, to_array, to_image
from sprite_bench.cutout import cut_out, opaque
from sprite_bench.finish import load_frames
from sprite_bench.guides import View, depth_image, join, shaded_image

DEFAULT_SUBJECT = (
    "demon creature with brown leathery hide, bone spikes on its shoulders, "
    "red eyes, long claws and a ragged loincloth"
)
# How first-person arms and weapons are painted.
ART = (
    "oil painting by Frank Frazetta, savage 1970s fantasy book cover, bold loose brushstrokes, "
    "dramatic light, deep umber shadows, muted earthy colors"
)
STYLE = (
    "1990s first-person shooter monster sprite, hand-painted miniature, detailed texture, "
    "strong top light, full body, plain light gray background"
)
# Rendering faults only, never subject matter: what to draw is the user's `--subject`.
NEGATIVE = (
    "text, watermark, frame, border, multiple characters, cropped, blurry, smooth plastic, "
    "mannequin, scenery, cast shadow"
)
VIEW_NAMES = {
    0: "front view, facing the viewer",
    45: "three-quarter front view, turned to the left",
    90: "side view, left-facing profile",
    135: "three-quarter back view, facing away to the left",
    180: "back view, seen from behind, back of the head, no face visible",
}
# SDXL works best near one megapixel; single views are painted larger, then reduced.
SINGLE_VIEW_ZOOM = 2


class MissingInput(ValueError):
    """The painter needs an image the user has not supplied; not a failure."""


@dataclass(frozen=True)
class Brief:
    """What to paint, shared by every painter so their results can be compared."""

    subject: str
    seed: int = 1
    steps: int = 28
    control_strength: float = 0.6
    control_end: float = 0.6
    reference: Path | None = None
    reference_weight: float = 0.7
    imports: tuple[Path, ...] = ()
    refine: float = 0.45
    sheet: str = ""  # the whole prompt for a sheet, when it does not show a creature turning
    negative: str = NEGATIVE
    style: str = STYLE  # the `hands` command asks for ART instead


def _sheet_words(brief: Brief) -> str:
    return brief.sheet or sheet_prompt(brief.subject, brief.style)


def sheet_prompt(subject: str, style: str = STYLE) -> str:
    return (
        f"{subject}, character turnaround sheet, the same creature five times in a row: front, "
        f"three-quarter front, side, three-quarter back, back, {style}"
    )


def view_prompt(subject: str, angle: float, style: str = STYLE) -> str:
    return f"{subject}, {VIEW_NAMES[int(angle)]}, single character, {style}"


def chat_prompt(subject: str) -> str:
    """Text to paste, with the guide sheet attached, into a chat image model."""
    return f"""Use the attached image as an exact pose and layout guide.

Paint the same creature five times, once over each grey figure, in one wide image:
{subject}.

- Left to right: front, three-quarter front, left-facing side, three-quarter back, back.
- Keep each figure's pose, size, position and direction exactly as in the guide.
- It is one creature turned on the spot: same colours, markings and gear in all five.
- Replace the smooth shapes with real anatomy and texture.
- Style: 1990s first-person shooter monster sprite, like a photographed clay miniature.
- Plain light grey background. No text, borders, floor or shadows. Leave gaps between figures.
"""


def _cells(sheet: Image.Image, views: list[View]) -> list[np.ndarray]:
    width = views[0].camera.width
    data = to_array(sheet)
    return [data[:, i * width : (i + 1) * width] for i in range(len(views))]


def _job(comfy: Comfy, brief: Brief, prompt: str, guide: Image.Image) -> PaintJob:
    return PaintJob(
        prompt=prompt,
        negative=brief.negative,
        guide=comfy.put_image(guide),
        size=guide.size,
        seed=brief.seed,
        steps=brief.steps,
        control_strength=brief.control_strength,
        control_end=brief.control_end,
        checkpoint=comfy.settings.checkpoint,
    )


def _with_reference(comfy: Comfy, brief: Brief, job: PaintJob) -> PaintJob:
    if brief.reference is None:
        raise MissingInput("needs a concept image: --reference FILE")
    with Image.open(brief.reference) as image:
        name = comfy.put_image(square(image.convert("RGB")))
    return replace(job, reference=name, reference_weight=brief.reference_weight)


def square(image: Image.Image) -> Image.Image:
    """Pad to a square with the corner colour: the reference encoder crops anything else."""
    side = max(image.size)
    out = Image.new("RGB", (side, side), image.getpixel((0, 0)))
    out.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return out


def paint_flat(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    """No AI: a banded clay render whose hue drifts per view, to exercise the later steps."""
    frames = []
    for i, view in enumerate(views):
        base = np.asarray(shaded_image(view), float) / 255
        bands = 0.8 + 0.2 * np.sign(np.sin(view.position[..., 1] * 40))
        tint = np.array([0.95 - 0.05 * i, 0.55 + 0.05 * i, 0.4])
        base[view.mask] = (base * bands[..., None] * tint * 1.3)[view.mask]
        frames.append(np.dstack([np.clip(base, 0, 1), np.ones(view.mask.shape)]))
    return frames


def paint_sheet(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    comfy = _need(comfy)
    guide = join([depth_image(v) for v in views])
    return _cells(comfy.run(_job(comfy, brief, _sheet_words(brief), guide)), views)


def paint_sheet_reference(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    comfy = _need(comfy)
    guide = join([depth_image(v) for v in views])
    job = _job(comfy, brief, _sheet_words(brief), guide)
    return _cells(comfy.run(_with_reference(comfy, brief, job)), views)


def _single(view: View, brief: Brief, comfy: Comfy, reference: bool) -> np.ndarray:
    small = (view.camera.width, view.camera.height)
    large = (small[0] * SINGLE_VIEW_ZOOM, small[1] * SINGLE_VIEW_ZOOM)
    guide = depth_image(view).resize(large, Image.Resampling.BICUBIC)
    job = _job(comfy, brief, view_prompt(brief.subject, view.angle, brief.style), guide)
    if reference:
        job = _with_reference(comfy, brief, job)
    return to_array(comfy.run(job).resize(small, Image.Resampling.LANCZOS))


def paint_views(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    comfy = _need(comfy)
    return [_single(v, brief, comfy, reference=False) for v in views]


def paint_views_reference(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    comfy = _need(comfy)
    return [_single(v, brief, comfy, reference=True) for v in views]


def paint_import(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    """Images made elsewhere: one sheet of five figures, or five images in angle order."""
    if not brief.imports:
        raise MissingInput("needs images made elsewhere: --import FILE (one sheet, or five files)")
    if len(brief.imports) not in (1, len(views)):
        raise ValueError(f"give 1 sheet or {len(views)} images, not {len(brief.imports)}")
    originals = load_frames(list(brief.imports))
    figures = [cut_out(f) for f in originals]
    if len(figures) == 1:
        figures = split_sheet(figures[0], len(views))
        originals *= len(views)
    # Cut only roughly here, to find each figure; the guide makes the proper cut later.
    placed = [fit_by_height(f, v.mask) for f, v in zip(figures, views, strict=True)]
    return [opaque(p, o) for p, o in zip(placed, originals, strict=True)]


def paint_import_refined(views: list[View], brief: Brief, comfy: Comfy | None) -> list[np.ndarray]:
    """Imported images lightly repainted by SDXL under the depth guide."""
    frames = paint_import(views, brief, None)
    comfy = _need(comfy)
    return repaint(views, frames, None, brief, comfy)


def repaint(
    views: list[View],
    frames: list[np.ndarray],
    holes: list[np.ndarray] | None,
    brief: Brief,
    comfy: Comfy,
) -> list[np.ndarray]:
    """Repaint a whole sheet lightly or, given `holes`, only those pixels strongly."""
    guide = join([depth_image(v) for v in views])
    job = _job(comfy, brief, _sheet_words(brief), guide)
    start = comfy.put_image(join([on_grey(f) for f in frames]))
    job = replace(job, init=start, denoise=brief.refine)
    if holes is not None:
        mask = Image.fromarray((np.concatenate(holes, axis=1) * 255).astype(np.uint8))
        job = replace(job, mask=comfy.put_image(mask.convert("RGB")), denoise=0.75)
    if brief.reference is not None:
        job = _with_reference(comfy, brief, job)
    return _cells(comfy.run(job), views)


def on_grey(frame: np.ndarray) -> Image.Image:
    base = Image.new("RGBA", (frame.shape[1], frame.shape[0]), (225, 225, 225, 255))
    base.alpha_composite(to_image(frame))
    return base.convert("RGB")


def _need(comfy: Comfy | None) -> Comfy:
    if comfy is None:
        raise ComfyError("this painter needs ComfyUI")
    return comfy


@dataclass(frozen=True)
class Painter:
    paint: Callable[[list[View], Brief, Comfy | None], list[np.ndarray]]
    about: str
    uses_comfy: bool = True
    needs_image: bool = False


PAINTERS: dict[str, Painter] = {
    "flat": Painter(paint_flat, "no AI, a coloured clay render; checks the plumbing", False),
    "sdxl-sheet": Painter(paint_sheet, "SDXL paints all five angles in one image"),
    "sdxl-sheet-ref": Painter(
        paint_sheet_reference, "the same, steered by a concept image", needs_image=True
    ),
    "sdxl-views": Painter(paint_views, "SDXL paints each angle alone, larger"),
    "sdxl-views-ref": Painter(
        paint_views_reference, "the same, steered by a concept image", needs_image=True
    ),
    "import": Painter(
        paint_import, "images you made elsewhere, such as in a chat model", False, needs_image=True
    ),
    "import-refined": Painter(
        paint_import_refined, "imported images, lightly redone by SDXL", needs_image=True
    ),
}
