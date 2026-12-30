"""Can a painted look survive motion? One movement, large and in full colour, made two ways.

`carried` is what `animate` does: one standing painting bent into every frame. `repainted`
paints every key pose again, starting from the carried frame so that it stays the same
creature, and carries that paint only across the short gap to the next key. Flat pictures
in the same style hang beside them, since a game would show both at once.
"""

import contextlib
import hashlib
import html
import itertools
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from sprite_bench.animate import frame_camera, read_strip, standing_height
from sprite_bench.bench import Options, Session, correct, make_views
from sprite_bench.brushy import cut_painting, settle, silhouette_match
from sprite_bench.comfy import Comfy, ComfyError, PaintJob, running
from sprite_bench.correct import project, to_array, to_image
from sprite_bench.finish import BACKDROP, resize_soft
from sprite_bench.gestures import find_animations
from sprite_bench.guides import ANGLES, Camera, View, depth_image, render
from sprite_bench.motion import Key, key_shapes
from sprite_bench.painters import NEGATIVE, PAINTERS, VIEW_NAMES, Brief, on_grey, square
from sprite_bench.skin import Skin, dress, make_skin, rest_view
from sprite_bench.templates import TEMPLATES, Ellipsoid

LOOK = (
    "oil painting, 1970s heroic fantasy paperback cover art, bold visible brushstrokes, "
    "earthy ochre and umber palette, deep warm shadows, one strong light from the upper left"
)
FIGURE = "powerful anatomy, full body, plain light gray background"
FLATS = (
    "stained glass window of a winged knight slaying a serpent",
    "old portrait of a horned king in a carved wooden frame",
)
WALL = "empty ancient stone crypt wall above a bare stone floor, torchlight and mist"
FLAT_NEGATIVE = "text, watermark, signature, photograph, blurry, 3d render"
ACTIONS = {
    "attack": "attacking, violent overhead claw swipe",
    "walk": "striding forward",
    "pain": "reeling back in pain",
}
METHODS = {
    "carried": "One standing painting, bent into every frame.",
    "repainted": "Every key pose painted again, then carried only to its neighbours.",
}
# SDXL paints best near this many pixels, with sides that divide by 64.
PIXELS = 1024 * 1024
STEP = 64
FLAT_SIZE = (832, 1216)
WALL_SIZE = (1408, 704)
# A pose held shorter than this is a strike: frames in between would only soften it.
STRIKE = 100
SHORTEST = 20
LAST_HOLD = 700
LIGHT = np.array([-0.6, 0.65, 0.47])
# A standing painting whose worst view covers less of the guide than GOOD is painted again
# with another seed; below USABLE, nothing made from it would be worth looking at.
GOOD = 0.72
USABLE = 0.55
TRIES = 3


@dataclass(frozen=True)
class Trial:
    template: str = "humanoid"
    painter: str = "sdxl-sheet"
    animation: str = "attack"
    angles: tuple[int, ...] = (45, 135)
    height: int = 500
    tweens: int = 2
    change: float = 0.5  # how far a repainted key may leave the carried one, 0-1
    heal: float = 0.3  # the same for the frames in between, to paint over their seams
    likeness: float = 0.75  # how hard the standing painting steers both
    look: str = LOOK
    flats: tuple[str, ...] = FLATS
    wall: str = WALL
    source: Path | None = None  # an earlier result whose standing painting to use again


@dataclass(frozen=True)
class Beat:
    """One frame: at `t` of the way from key `before` to key `after`."""

    key: Key
    before: int
    after: int
    t: float
    hold: int


@dataclass(frozen=True)
class Painted:
    """A pose seen from one angle, and its paint."""

    shapes: list[Ellipsoid]
    view: View
    frame: np.ndarray
    lit: bool = False  # carried from a repainted key, so the light is already right


def _joint(pose: dict[str, float], name: str) -> float:
    """A side without an angle of its own takes the one given for both sides."""
    both = pose.get(name[:-2], 0) if name.endswith(("_l", "_r")) else 0
    return pose.get(name, both)


def blend_keys(a: Key, b: Key, t: float) -> Key:
    names = sorted({*a.pose, *b.pose})
    pose = {n: (1 - t) * _joint(a.pose, n) + t * _joint(b.pose, n) for n in names}
    body = {
        n: (1 - t) * getattr(a, n) + t * getattr(b, n) for n in ("turn", "tilt", "roll", "lift")
    }
    return replace(a, pose=pose, **body)


def timeline(keys: tuple[Key, ...], tweens: int, loop: bool = False) -> list[Beat]:
    """The keys with `tweens` frames after each, taking half of its time between them."""
    beats = []
    for i, key in enumerate(keys):
        after = (i + 1) % len(keys)
        between = tweens if key.hold >= STRIKE and (loop or after) else 0
        share = max(SHORTEST, round(key.hold / 2 / between)) if between else 0
        beats.append(Beat(key, i, i, 0, max(SHORTEST, key.hold - share * between)))
        for step in range(1, between + 1):
            t = step / (between + 1)
            beats.append(Beat(blend_keys(key, keys[after], t), i, after, t, share))
    return beats


def relight(frame: np.ndarray, view: View) -> np.ndarray:
    """Light the pose from one fixed side. Carried paint brings its old light along with
    the limb, so without this a raised arm stays lit as when it hung down."""
    if not view.mask.any():
        return frame.copy()
    gain = 0.6 + 0.65 * np.clip(view.normal @ (LIGHT / np.linalg.norm(LIGHT)), 0, 1)
    row, col = ndimage.distance_transform_edt(
        ~view.mask, return_distances=False, return_indices=True
    )
    # Blurred, or the seams between ellipsoids would be painted in as creases.
    gain = ndimage.gaussian_filter(gain[row, col], view.camera.scale / 60)
    out = frame.copy()
    out[..., :3] = np.clip(out[..., :3] * gain[..., None], 0, 1)
    return out


def canvas(width: int, height: int) -> tuple[int, int]:
    """The size to paint a frame at: near one megapixel, in steps SDXL accepts."""
    zoom = float(np.sqrt(PIXELS / (width * height)))
    across, down = (max(STEP, round(side * zoom / STEP) * STEP) for side in (width, height))
    return across, down


def _job(brief: Brief, comfy: Comfy, prompt: str, negative: str, size: tuple[int, int]) -> PaintJob:
    return PaintJob(
        prompt=prompt,
        negative=negative,
        guide=None,
        size=size,
        seed=brief.seed,
        steps=brief.steps,
        control_strength=brief.control_strength,
        control_end=brief.control_end,
        checkpoint=comfy.settings.checkpoint,
    )


class Keeper(Comfy):
    """A ComfyUI that keeps every painting in a folder, and never paints the same one twice.

    A run takes many minutes and may be stopped halfway; asked again, it goes on from there.
    """

    def __init__(self, comfy: Comfy, folder: Path):
        super().__init__(comfy.settings)
        self.comfy = comfy
        self.folder = folder

    def put_image(self, image: Image.Image) -> str:
        return self.comfy.put_image(image)

    def run(self, job: PaintJob, timeout: float = 1800) -> Image.Image:
        # Input images are named by their content, so the job says all there is to say.
        wanted = json.dumps(vars(job), sort_keys=True).encode()
        path = self.folder / f"{hashlib.sha256(wanted).hexdigest()[:20]}.png"
        if path.is_file():
            with Image.open(path) as image:
                return image.convert("RGB")
        painted = self.comfy.run(job, timeout)
        self.folder.mkdir(parents=True, exist_ok=True)
        # Renamed into place, so that being stopped while writing leaves no broken picture.
        partial_file = path.with_suffix(".part")
        painted.save(partial_file, "PNG")
        partial_file.replace(path)
        return painted


def repaint_key(
    carried: Painted, angle: int, likeness: np.ndarray, trial: Trial, brief: Brief, comfy: Comfy
) -> Painted:
    """Paint one pose over its carried frame, steered by the standing painting.

    A frame that is already `lit` lies between two keys and is only healed.
    """
    view = carried.view
    size = canvas(view.camera.width, view.camera.height)
    lit = carried.frame if carried.lit else relight(carried.frame, view)
    start = on_grey(lit).resize(size, Image.Resampling.LANCZOS)
    guide = depth_image(view).resize(size, Image.Resampling.BICUBIC)
    action = ACTIONS.get(trial.animation, trial.animation)
    prompt = f"{brief.subject}, {action}, {VIEW_NAMES[angle]}, {trial.look}, {FIGURE}"
    job = replace(
        _job(brief, comfy, prompt, NEGATIVE, size),
        guide=comfy.put_image(guide),
        init=comfy.put_image(start),
        denoise=trial.heal if carried.lit else trial.change,
    )
    if trial.likeness > 0:
        reference = comfy.put_image(square(on_grey(likeness)))
        job = replace(job, reference=reference, reference_weight=trial.likeness)
    painted = comfy.run(job).resize(
        (view.camera.width, view.camera.height), Image.Resampling.LANCZOS
    )
    return replace(carried, frame=cut_painting(to_array(painted), view.mask))


def carry(target: Painted, near: Painted, far: Painted) -> np.ndarray:
    """Paint a frame between two keys from the nearer one.

    What that key does not show comes from the other key, then from `target`'s own paint.
    The two are never mixed: their brushstrokes differ, and an average is a blur.
    """
    angle = int(near.view.angle)
    skin = Skin(near.shapes, {angle: (near.view, near.frame)}, (angle,))
    out = dress(target.view, target.shapes, skin)
    _, trust = project(near.view, near.frame, rest_view(target.view, target.shapes, near.shapes))
    # Single specks along the outlines would show as a dotted seam; `dress` filled those.
    bare = ndimage.binary_opening(target.view.mask & (trust <= 0), iterations=1)
    out[bare] = target.frame[bare]
    color, trust = project(far.view, far.frame, rest_view(target.view, target.shapes, far.shapes))
    seen = bare & (trust > 0)
    out[seen, :3] = color[seen]
    return out


def drift(frames: list[Painted]) -> float:
    """How much the paint on one spot of the body changes from frame to frame, 0-100."""
    gaps = []
    for a, b in itertools.pairwise(frames):
        color, trust = project(a.view, a.frame, rest_view(b.view, b.shapes, a.shapes))
        both = (trust > 0) & (b.frame[..., 3] > 0.5)
        gaps.append(np.abs(color - b.frame[..., :3])[both].mean(axis=-1))
    joined = np.concatenate(gaps) if gaps else np.zeros(0)
    return round(float(joined.mean() * 100), 1) if joined.size else 0.0


def draw_carried(
    template: str, beats: list[Beat], camera: Camera, angle: int, skin: Skin
) -> list[Painted]:
    out = []
    for beat in beats:
        shapes = key_shapes(TEMPLATES[template], beat.key)
        view = render(shapes, camera, angle + beat.key.turn)
        out.append(Painted(shapes, view, dress(view, shapes, skin)))
    return out


def draw_repainted(
    beats: list[Beat],
    carried: list[Painted],
    paint: Callable[[Painted], Painted],
    heal: Callable[[Painted], Painted] | None = None,
) -> list[Painted]:
    """`paint` makes the keys; `heal`, if any, goes over the frames carried between them."""
    keys = {}
    for beat, frame in zip(beats, carried, strict=True):
        if beat.t == 0:
            keys[beat.before] = paint(frame)
    out = []
    for beat, frame in zip(beats, carried, strict=True):
        near, far = keys[beat.before], keys[beat.after]
        if beat.t == 0:
            out.append(near)
            continue
        if beat.t > 0.5:
            near, far = far, near
        between = replace(frame, frame=carry(frame, near, far), lit=True)
        out.append(heal(between) if heal else between)
    return out


def paint_flat_picture(
    text: str, trial: Trial, brief: Brief, comfy: Comfy, size: tuple[int, int] = FLAT_SIZE
) -> Image.Image:
    """Something flat in the world: no template, but the same painter, seed and look."""
    prompt = f"{text}, seen straight on, {trial.look}"
    return comfy.run(_job(brief, comfy, prompt, FLAT_NEGATIVE, size))


def _shadow(figure: Image.Image, ground: int) -> Image.Image:
    """A soft pool of dark under the feet, without which a figure seems to float."""
    box = figure.getchannel("A").crop((0, max(0, ground - 60), figure.width, ground + 1)).getbbox()
    out = Image.new("L", figure.size)
    if box:
        flat = Image.new("L", (box[2] - box[0] + 40, 26), 150)
        out.paste(flat, (box[0] - 20, ground - 13))
    return out.filter(ImageFilter.GaussianBlur(9))


def build_scene(wall: Image.Image, flats: list[Image.Image], height: int, widths: list[int]):
    """The wall with its pictures, and the left edge of the spot kept for each figure."""
    tall = round(height * 0.85)
    pictures = [f.resize((round(f.width * tall / f.height), tall)) for f in flats]
    gap = height // 12
    spots, hung, x = [], [], gap
    for i in range(max(len(widths), len(pictures))):
        if i < len(pictures):
            hung.append((pictures[i], x))
            x += pictures[i].width + gap
        if i < len(widths):
            spots.append(x)
            x += widths[i] + gap
    size = (x, round(height * 1.6))
    zoom = max(size[0] / wall.width, size[1] / wall.height)
    large = wall.resize((int(np.ceil(wall.width * zoom)), int(np.ceil(wall.height * zoom))))
    # Keep the bottom of the wall, where its floor is.
    left, top = (large.width - size[0]) // 2, large.height - size[1]
    scene = large.crop((left, top, left + size[0], top + size[1])).convert("RGB")
    for picture, at in hung:
        spot = (at, round(height * 0.2))
        shade = Image.new("L", scene.size)
        shade.paste(
            170, (spot[0] - 4, spot[1] - 2, spot[0] + picture.width + 10, spot[1] + tall + 14)
        )
        scene.paste((8, 5, 4), mask=shade.filter(ImageFilter.GaussianBlur(9)))
        scene.paste(picture, spot)
    return scene, spots


def stand_in(scene: Image.Image, figures: list[Image.Image], spots: list[int], ground: int):
    """The scene with a figure on each spot, all with their feet on the floor."""
    out = scene.copy()
    top = round(scene.height * 0.94) - ground
    for figure, x in zip(figures, spots, strict=True):
        out.paste((6, 4, 3), (x, top), _shadow(figure, ground))
        out.paste(figure, (x, top), figure)
    return out


def save_film(images: list[Image.Image], holds: list[int], path: Path) -> None:
    """WebP, because GIF's 256 colours would hide what this test is about."""
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=holds, loop=0, quality=90
    )


def _on_plain(figure: Image.Image) -> Image.Image:
    base = Image.new("RGBA", figure.size, (*BACKDROP, 255))
    base.alpha_composite(figure)
    return base.convert("RGB")


def _strip(images: list[Image.Image]) -> Image.Image:
    out = Image.new("RGB", (sum(i.width for i in images), images[0].height))
    x = 0
    for image in images:
        out.paste(image, (x, 0))
        x += image.width
    return out


def paint_standing(trial: Trial, brief: Brief, session: Session) -> list[np.ndarray]:
    """The creature from every view, painted again until its outline fits the guide."""
    best: tuple[float, list[np.ndarray]] = (-1.0, [])
    for turn in range(TRIES):
        print("painting ...", flush=True)
        tried = replace(brief, seed=brief.seed + turn)
        frames = PAINTERS[trial.painter].paint(session.views, tried, session.comfy)
        raw = np.concatenate(frames, axis=1)
        to_image(raw).save(session.folder / f"painted-{tried.seed}.png")
        masks = [v.mask for v in session.views]
        try:
            clean = [cut_painting(settle(f, m), m) for f, m in zip(frames, masks, strict=True)]
        except ValueError as error:
            print(f"seed {tried.seed}: {error}", flush=True)
            continue
        fit = min(silhouette_match(f, m) for f, m in zip(clean, masks, strict=True))
        print(f"seed {tried.seed}: worst view fits {fit:.2f}", flush=True)
        if fit > best[0]:
            best = (fit, clean)
        if fit >= GOOD:
            break
    if best[0] < USABLE:
        raise ComfyError(f"no painting of {TRIES} fits the body; see painted-*.png, or try --seed")
    return correct(session, best[1], "project-inpaint")


def _standing(trial: Trial, brief: Brief, session: Session) -> list[np.ndarray]:
    if trial.source is not None:
        return read_strip(trial.source / "whole.png", session.views)
    return paint_standing(trial, brief, session)


def write_page(
    trial: Trial, brief: Brief, scores: dict[str, dict[str, float]], folder: Path
) -> None:
    blocks = [
        f'<h2>{name}</h2><p>{about}</p><img src="scene-{name}.webp" alt="{name}, in a scene">'
        for name, about in METHODS.items()
    ]
    for angle in trial.angles:
        blocks.append(f"<h2>From {angle} degrees</h2>")
        blocks.extend(
            f"<h3>{name}</h3><p>Paint drift from frame to frame: <b>{scores[name][str(angle)]}</b> "
            f'(0 is none)</p><img src="{name}-{angle}.webp" alt="{name}">'
            f'<a href="{name}-{angle}-keys.png"><img src="{name}-{angle}-keys.png" alt="key poses"></a>'
            for name in METHODS
        )
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Painterly test</title><style>
body {{ font: 15px/1.5 system-ui; background: #1d1d22; color: #e6e6ea; margin: 24px; }}
h2 {{ margin-top: 48px; }} p {{ color: #b4b4bd; }} img {{ max-width: 100%; }}
</style></head><body>
<h1>{html.escape(brief.subject)}</h1>
<p>{html.escape(trial.look)}. {trial.animation}, {trial.height} px tall, seed {brief.seed}.</p>
{"".join(blocks)}
<h2>Standing painting</h2><img src="whole.png" alt="standing painting">
</body></html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")


def plan_beats(trial: Trial) -> list[Beat]:
    """Every frame to draw. Refuses what cannot work, so it is known before any painting."""
    unknown = [a for a in trial.angles if a not in ANGLES]
    if unknown or not trial.angles:
        raise ValueError(f"angles must be among {ANGLES}, not {unknown}")
    known = find_animations(TEMPLATES[trial.template], (trial.animation,))[trial.animation]
    if any(key.burst for key in known.keys):
        raise ValueError(f"{trial.animation} tears the body apart; its pieces cannot be repainted")
    beats = timeline(known.keys, trial.tweens, known.loop)
    return beats if known.loop else [*beats[:-1], replace(beats[-1], hold=LAST_HOLD)]


def _hang(
    trial: Trial, brief: Brief, comfy: Comfy, folder: Path, widths: list[int]
) -> tuple[Image.Image, list[int]]:
    """Paint the wall and its pictures, and make the scene the figures will stand in."""
    print("flat pictures ...", flush=True)
    flats = [paint_flat_picture(text, trial, brief, comfy) for text in trial.flats]
    for number, flat in enumerate(flats, start=1):
        flat.save(folder / f"flat-{number}.png")
    wall = paint_flat_picture(trial.wall, trial, brief, comfy, WALL_SIZE)
    return build_scene(wall, flats, trial.height, widths)


def run_painterly(trial: Trial, brief: Brief, folder: Path, comfy: Comfy) -> dict:
    """Make the whole comparison; returns the paint drift by method, then angle."""
    beats = plan_beats(trial)
    brief = replace(brief, style=f"{trial.look}, {FIGURE}")
    views = make_views(trial.template, "stand")
    folder.mkdir(parents=True, exist_ok=True)
    session = Session(Options(trial.template, painters=(trial.painter,)), brief, folder, views)
    films: dict[str, list[list[Image.Image]]] = {name: [] for name in METHODS}
    scores: dict[str, dict[str, float]] = {name: {} for name in METHODS}
    factor = trial.height / standing_height(views)
    with contextlib.ExitStack() as stack:
        live = stack.enter_context(running(comfy, Path("logs/comfyui.log")))
        session.comfy = comfy = Keeper(live, folder / "paintings")
        whole = _standing(trial, brief, session)
        to_image(np.concatenate(whole, axis=1)).save(folder / "whole.png")
        skin = make_skin(key_shapes(TEMPLATES[trial.template], Key()), views, whole)
        poses = [key_shapes(TEMPLATES[trial.template], beat.key) for beat in beats]
        camera = frame_camera(poses, views[0].camera.scale)
        for angle in trial.angles:
            print(f"key poses from {angle} degrees ...", flush=True)
            carried = draw_carried(trial.template, beats, camera, angle, skin)
            paint = partial(
                repaint_key,
                angle=angle,
                likeness=skin.painted[angle][1],
                trial=trial,
                brief=brief,
                comfy=comfy,
            )
            heal = paint if trial.heal > 0 else None
            made = {"carried": carried, "repainted": draw_repainted(beats, carried, paint, heal)}
            for name, frames in made.items():
                scores[name][str(angle)] = drift(frames)
                small = [to_image(resize_soft(f.frame, factor)) for f in frames]
                films[name].append(small)
                _export(small, beats, folder, f"{name}-{angle}")
        widths = [film[0].width for film in films["carried"]]
        scene, spots = _hang(trial, brief, comfy, folder, widths)
    ground = round(camera.ground * factor)
    for name, angles in films.items():
        shots = [
            stand_in(scene, list(figures), spots, ground) for figures in zip(*angles, strict=True)
        ]
        save_film(shots, [beat.hold for beat in beats], folder / f"scene-{name}.webp")
    (folder / "drift.json").write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    write_page(trial, brief, scores, folder)
    return scores


def _export(small: list[Image.Image], beats: list[Beat], folder: Path, name: str) -> None:
    (folder / "frames").mkdir(exist_ok=True)
    for number, image in enumerate(small, start=1):
        image.save(folder / "frames" / f"{name}-{number:02}.png")
    plain = [_on_plain(image) for image in small]
    save_film(plain, [beat.hold for beat in beats], folder / f"{name}.webp")
    keys = [image for image, beat in zip(plain, beats, strict=True) if beat.t == 0]
    _strip(keys).save(folder / f"{name}-keys.png")
