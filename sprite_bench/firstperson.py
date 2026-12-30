"""Paint an arm and a weapon once each, then export every first-person movement they make.

They are painted apart, each from a few sides, so any arm can hold any weapon and a hand can
let go. Frames cover the whole screen while they are drawn; sprites are cropped, and
`offsets.json` says where on the screen each belongs.
"""

import contextlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from sprite_bench.animate import WORKERS, frame_labels
from sprite_bench.comfy import Comfy, ComfyError, running
from sprite_bench.correct import align, bleed, to_image
from sprite_bench.cutout import cut_out
from sprite_bench.evenlight import even_light
from sprite_bench.eyeview import FLASH, Painted, glow_colors
from sprite_bench.finish import on_backdrop, share_palette, shrink
from sprite_bench.grasp import arm_figure, weapon_figure
from sprite_bench.gripsheet import grip_sheet
from sprite_bench.guides import MARGIN, Camera, View, join, render, shaded_image
from sprite_bench.meshes import draw_skin
from sprite_bench.movefiles import BARE, find_moves, held_weapon
from sprite_bench.painters import PAINTERS, Brief
from sprite_bench.playback import Frame, play, thinned
from sprite_bench.studio import OVERSAMPLE, Stage, Studio, paint_frames
from sprite_bench.templates import half_extent
from sprite_bench.weapons import Weapon

DEFAULT_ARM = (
    "huge muscular bare arm of a barbarian warrior, bulging veins under weathered bronze skin"
)
STYLE = (
    "1990s first-person shooter weapon sprite, digitized photo, gritty, realistic, sharp "
    "texture, flat even front lighting, plain white background"
)
NEGATIVE = (
    # First, or SDXL shows sculpted muscles with the skin off.
    "anatomy chart, exposed red muscle, muscle fibers, flayed, skinless, wound, blood, gore, "
    "drawing, sketch, engraving, line art, monochrome, cartoon, text, watermark, frame, border, "
    "blurry, smooth plastic, mannequin, scenery, cast shadow, dramatic lighting, dark shadows, "
    "extra fingers, missing fingers, fused fingers, deformed hand"
)
WEAPON_NEGATIVE = (
    "text, watermark, frame, border, blurry, smooth plastic, scenery, cast shadow, hand, person"
)
ARM_CELL = (576, 1152)
# Palm and back only. Edge on, four fingers overlap into a shape SDXL takes for a glove, and
# those edges are narrow enough for the paint of both faces to reach round them.
ARM_ANGLES = (0, 180)
ARM_RIM = 9  # pixels, of a finger about 40 wide
# Looking straight down, with what lies ahead at the top.
FROM_ABOVE = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])
SIDES = {"side": 90, "back": 180, "top": 0}
FROM = {"side": "side view", "back": "seen from behind", "top": "seen from above"}
PREVIEW_WIDTH = 960  # small screens are shown larger, up to this


@dataclass(frozen=True)
class HandsPlan:
    holding: str = BARE
    painter: str = "sdxl-sheet"
    names: tuple[str, ...] = ()  # every built-in movement when empty
    screen: tuple[int, int] = (480, 270)
    colors: int = 64
    sprite: str = "HAND"
    looks: str = ""  # the weapon's own words when empty
    glow: tuple[int, int, int] = (255, 122, 24)
    arm_from: Path | None = None  # an earlier result whose arm to use again
    weapon_from: Path | None = None
    weapon_imports: tuple[Path, ...] = ()
    freedom: float = 0.0  # how far every frame is painted anew; 0 shows the model itself
    plate: Path | None = None  # a painting whose style those frames follow


@dataclass(frozen=True)
class HandSprite:
    move: str
    file: str
    frame: np.ndarray  # the whole screen
    hold: int
    loop: bool
    box: tuple[int, int, int, int] = field(default=(0, 0, 1, 1))  # left, top, right, bottom


def _camera(reach: np.ndarray, cell: tuple[int, int]) -> Camera:
    """Holds what reaches this far from the origin, from every side and above."""
    usable = 1 - 2 * MARGIN
    wide, tall = max(reach[0], reach[2]), reach[1]
    return Camera(*cell, usable * min(cell[0] / 2 / wide, cell[1] / 2 / tall), cell[1] / 2)


def arm_views() -> list[View]:
    arm = arm_figure()
    camera = _camera(np.abs(arm.points[arm.faces]).max(axis=(0, 1)), ARM_CELL)
    return [draw_skin(arm, camera, angle)[0] for angle in ARM_ANGLES]


def weapon_views(holding: str) -> list[View]:
    weapon = held_weapon(holding)
    if weapon is None:
        return []
    shapes = weapon_figure(weapon)
    reach = np.max([np.abs(e.center) + half_extent(e) for e in shapes], axis=0)
    camera = _camera(reach, weapon.cell)
    if "top" in weapon.views:
        # From above, its length runs up the cell instead of its height.
        ahead = reach[2]
        fit = (1 - 2 * MARGIN) * weapon.cell[1] / 2 / ahead
        camera = replace(camera, scale=min(camera.scale, fit))
    looks = {"top": FROM_ABOVE}
    return [render(shapes, camera, SIDES[v], looks.get(v)) for v in weapon.views]


def arm_briefs(brief: Brief) -> list[Brief]:
    """One for each side. On a sheet of both, SDXL paints the back of the hand twice."""
    sides = (
        (
            "color photo of the palm of an open human hand, fleshy finger pads, inner forearm",
            "back of the hand, fingernails, nails, knuckles, ",
        ),
        ("color photo of the back of an open human hand, knuckles, outer forearm", "palm, "),
    )
    return [
        replace(
            brief,
            sheet=f"{side}, {brief.subject}, one arm, five fingers pointing up, {STYLE}",
            negative=wrong + NEGATIVE,
        )
        for side, wrong in sides
    ]


def weapon_brief(brief: Brief, plan: HandsPlan) -> Brief:
    weapon = held_weapon(plan.holding)
    if weapon is None:
        return brief
    sides = ", ".join(FROM[v] for v in weapon.views)
    looks = plan.looks or weapon.looks
    sheet = (
        f"{looks}, weapon design reference sheet, the same {weapon.name} "
        f"{len(weapon.views)} times in a row: {sides}, {STYLE}"
    )
    return replace(
        brief, subject=looks, sheet=sheet, negative=WEAPON_NEGATIVE, imports=plan.weapon_imports
    )


def fit_paint(frame: np.ndarray, view: View, rim: int = 0, traced: bool = False) -> np.ndarray:
    """Cut out, laid over the guide and kept to its outline, which is what will move. Paint
    within `rim` pixels of the edge gives way to what lies further in: painters like a bright
    line there, and the hand's sides would be smeared with it. Paint `traced` over the guide is
    cut along it: by colour, tanned skin goes with a beige background."""
    if traced:
        out = np.dstack([frame[..., :3], view.mask.astype(float)])
    else:
        out = align(cut_out(frame, view.mask), view.mask)
    if rim:
        out[..., 3] *= ndimage.binary_erosion((out[..., 3] > 0.5) & view.mask, iterations=rim)
    out = bleed(out)
    out[..., 3] = view.mask
    return out


def read_strip(folder: Path, name: str, views: list[View]) -> list[np.ndarray]:
    """The arm or the weapon as an earlier run painted it."""
    path = folder / name
    if not path.is_file():
        raise ValueError(f"no painting to use again: {path} is missing")
    height, width = views[0].mask.shape
    with Image.open(path) as image:
        strip = np.asarray(image.convert("RGBA")) / 255
    if strip.shape[:2] != (height, width * len(views)):
        raise ValueError(f"{path} shows something else, or was painted by another version")
    return np.split(strip, len(views), axis=1)


def _other_side(painted: Painted, weapon: Weapon) -> Painted:
    """The weapon's unpainted side, which mirrors the painted one."""
    other = render(weapon_figure(weapon), painted[0][0].camera, 270)
    return [(other, f[:, ::-1]) for v, f in painted if v.angle == 90 and v.look is None]


def _painted(
    name: str, views: list[View], words: list[Brief], comfy: Comfy | None
) -> tuple[list[np.ndarray], bool]:
    """A painting for each view, and whether they were made right over the guide."""
    painter, imports = PAINTERS[name], words[0].imports
    if painter.uses_comfy:
        if len(words) == len(views):
            pairs = zip(views, words, strict=True)
            return [painter.paint([v], w, comfy)[0] for v, w in pairs], True
        return painter.paint(views, words[0], comfy), True
    if name == "import" and len(imports) == 1:
        height, width = views[0].mask.shape
        with Image.open(imports[0]) as image:
            # An earlier run's raw painting, or a guide sheet painted over.
            if image.size == (width * len(views), height):
                sheet = np.asarray(image.convert("RGBA")) / 255
                return np.split(sheet, len(views), axis=1), True
    return painter.paint(views, words[0], comfy), False


def paint_all(plan: HandsPlan, brief: Brief, folder: Path, comfy: Comfy | None) -> list[Painted]:
    """The arm, then the weapon when one is held."""
    figures = [("arm", arm_views(), arm_briefs(brief), plan.arm_from)]
    if plan.holding != BARE:
        views = weapon_views(plan.holding)
        figures.append(("weapon", views, [weapon_brief(brief, plan)], plan.weapon_from))
    painter = PAINTERS[plan.painter]
    skins = []
    with contextlib.ExitStack() as stack:
        ready = None
        if painter.uses_comfy and comfy is not None and any(f[3] is None for f in figures):
            ready = stack.enter_context(running(comfy, Path("logs/comfyui.log")))
        for name, views, words, source in figures:
            join([shaded_image(v) for v in views]).save(folder / f"{name}-guide.png")
            if source is not None:
                frames = read_strip(source, f"{name}.png", views)
            else:
                print(f"painting-{name} ...", flush=True)
                raw, traced = _painted(plan.painter, views, words, ready)
                to_image(np.concatenate(raw, axis=1)).save(folder / f"{name}-raw.png")
                if name == "arm":
                    frames = [
                        fit_paint(f, v, ARM_RIM, traced) for f, v in zip(raw, views, strict=True)
                    ]
                    frames = even_light(frames, views)
                else:
                    # A weapon has parts thinner than two rims.
                    frames = [fit_paint(f, v) for f, v in zip(raw, views, strict=True)]
                    # Unpainted, nothing else would tell the weapon from the hand around it.
                    frames = [_greyed(f) for f in frames] if plan.painter == "flat" else frames
            to_image(np.concatenate(frames, axis=1)).save(folder / f"{name}.png")
            skins.append(list(zip(views, frames, strict=True)))
    held = held_weapon(plan.holding)
    if held is not None:
        skins[1] += _other_side(skins[1], held)
    return skins


def _greyed(frame: np.ndarray) -> np.ndarray:
    grey = frame[..., :3].mean(axis=-1, keepdims=True) * np.array([0.85, 0.95, 1.1])
    return np.concatenate([np.clip(grey, 0, 1), frame[..., 3:]], axis=-1)


def crop_box(frame: np.ndarray) -> tuple[int, int, int, int]:
    """Around what is drawn; a single clear pixel when nothing is."""
    solid = frame[..., 3] > 0.5
    if not solid.any():
        return 0, 0, 1, 1
    rows, cols = np.flatnonzero(solid.any(axis=1)), np.flatnonzero(solid.any(axis=0))
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def _draw_frames(
    plan: HandsPlan, stage: Stage, played: dict[str, list[Frame]]
) -> dict[str, list[np.ndarray]]:
    size = plan.screen[0] * OVERSAMPLE, plan.screen[1] * OVERSAMPLE

    def draw(job: tuple[int, Frame]) -> np.ndarray:
        return shrink(stage.show(job[1], job[0], size), 1 / OVERSAMPLE)

    out = {}
    for name, frames in played.items():
        print(f"{name} ...", flush=True)
        with ThreadPoolExecutor(WORKERS) as pool:
            out[name] = list(pool.map(draw, enumerate(frames)))
    return out


def make_hand_sprites(
    plan: HandsPlan, skins: list[Painted], studio: Studio | None = None
) -> list[HandSprite]:
    weapon = held_weapon(plan.holding)
    moves = find_moves(plan.holding, plan.names)
    played = {name: play(move, weapon) for name, move in moves.items()}
    glow = np.array(plan.glow) / 255
    stage = Stage(weapon, skins, glow)
    if studio is None:
        images = _draw_frames(plan, stage, played)
    else:
        played = {name: thinned(frames) for name, frames in played.items()}
        images = paint_frames(stage, played, studio)
    letters = iter(frame_labels(sum(len(frames) for frames in played.values())))
    sprites = []
    for name, frames in played.items():
        for frame, image in zip(frames, images[name], strict=True):
            file = f"{plan.sprite}{next(letters)}0.png"
            sprites.append(HandSprite(name, file, image, frame.hold, moves[name].loop))
    keep = np.concatenate([glow_colors(glow), glow_colors(FLASH)[1:]])
    small = share_palette([s.frame for s in sprites], plan.colors, keep)
    return [replace(s, frame=f, box=crop_box(f)) for s, f in zip(sprites, small, strict=True)]


def _contact_sheet(images: list[Image.Image], columns: int = 4) -> Image.Image:
    wide, tall = images[0].size
    rows = -(-len(images) // columns)
    sheet = Image.new("RGB", (wide * min(columns, len(images)), tall * rows))
    for i, image in enumerate(images):
        sheet.paste(image, (i % columns * wide, i // columns * tall))
    return sheet


def export_hands(plan: HandsPlan, sprites: list[HandSprite], folder: Path) -> None:
    (folder / "sprites").mkdir(parents=True, exist_ok=True)
    offsets, cards = {}, []
    zoom = max(1, PREVIEW_WIDTH // plan.screen[0])
    for s in sprites:
        left, top, right, bottom = s.box
        to_image(s.frame[top:bottom, left:right]).save(folder / "sprites" / s.file)
        offsets[s.file] = {
            "animation": s.move,
            "x": left,
            "y": top,
            "screen": list(plan.screen),
            "ms": s.hold,
            "loop": s.loop,
        }
    text = json.dumps(offsets, indent=2) + "\n"
    (folder / "sprites" / "offsets.json").write_text(text, encoding="utf-8")
    for name in dict.fromkeys(s.move for s in sprites):
        mine = [s for s in sprites if s.move == name]
        shown = [on_backdrop(s.frame, zoom) for s in mine]
        delays = [s.hold for s in mine]
        if not mine[0].loop:
            delays[-1] = 700
        shown[0].save(
            folder / f"{name}.gif", save_all=True, append_images=shown[1:], duration=delays, loop=0
        )
        _contact_sheet([on_backdrop(s.frame, 1) for s in mine]).save(folder / f"{name}-frames.png")
        cards.append(
            f'<h2>{name}</h2><a href="{name}-frames.png"><img src="{name}.gif" alt="{name}"></a>'
        )
    painted = "".join(
        f'<h2>{name}</h2><img src="{name}.png" alt="painted {name}">'
        for name in ("arm", "weapon")
        if name == "arm" or plan.holding != BARE
    )
    width, height = plan.screen
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>First person</title><style>
body {{ font: 15px/1.5 system-ui; background: #1d1d22; color: #e6e6ea; margin: 24px; }}
img {{ image-rendering: pixelated; max-width: 100%; }} p {{ color: #b4b4bd; }}
</style></head><body>
<p>{len(sprites)} sprites for a {width} x {height} screen, in <code>sprites/</code>.
Click a movement to see its frames.</p>
{"".join(cards)}
{painted}
</body></html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")


def run_hands(plan: HandsPlan, brief: Brief, folder: Path, comfy: Comfy | None) -> list[HandSprite]:
    # A misspelt movement should be known before minutes of painting, not after.
    find_moves(plan.holding, plan.names)
    folder.mkdir(parents=True, exist_ok=True)
    grip_sheet(held_weapon(plan.holding)).save(folder / "grip.png")
    with contextlib.ExitStack() as stack:
        studio = None
        if plan.freedom > 0:
            if comfy is None:
                raise ComfyError("painting every frame needs ComfyUI")
            # Kept running for both, or it would load its models twice.
            stack.enter_context(running(comfy, Path("logs/comfyui.log")))
            weapon = held_weapon(plan.holding)
            looks = (plan.looks or weapon.looks) if weapon else ""
            studio = Studio(comfy, brief, folder, plan.freedom, looks, plan.plate, plan.screen)
        sprites = make_hand_sprites(plan, paint_all(plan, brief, folder, comfy), studio)
    export_hands(plan, sprites, folder)
    return sprites
