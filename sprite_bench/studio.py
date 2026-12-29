"""Have every first-person frame painted, each going on from the paint of those before it."""

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from sprite_bench.carry import PaintBank, find_spots
from sprite_bench.comfy import Comfy
from sprite_bench.eyeview import AHEAD, Painted, add_light, draw_surfaces, eye_camera
from sprite_bench.finish import shrink
from sprite_bench.grasp import pose_scene, rest_pose
from sprite_bench.overpaint import (
    Brush,
    Sketch,
    Window,
    frame_prompt,
    paint_over,
    paint_plate,
    window_around,
)
from sprite_bench.painters import Brief, square
from sprite_bench.playback import Frame, Pose
from sprite_bench.weapons import Weapon

FRAME_NEGATIVE = (
    "3d render, video game screenshot, smooth plastic, photo, text, signature, watermark, frame, "
    "border, wooden, carved wood, lacquer, gun pointing at the viewer, muzzle in front, bracelet, "
    "beads, rope, sleeve, body paint, white streaks, pale patches, blue skin, cape, cloth, "
    "glass ball, orb, sphere, claws, black fingernails, glove, extra fingers, fused fingers, "
    "deformed hand, extra arm, face, person, skinless, gore"
)
OVERSAMPLE = 2
SMOOTH = 0.05  # share of a painted view's width over which underpainting evens it out
DEEPER = 0.65  # and how dark it leaves it: a painter takes a blown-out highlight for bone


def underpaint(skin: Painted) -> Painted:
    """The arm in plain skin tones. Every streak and scar left in the sketch would be painted
    as something: a strap, a scale, a splint."""
    out = []
    for view, paint in skin:
        solid = (paint[..., 3] > 0.5).astype(float)
        sigma = paint.shape[1] * SMOOTH
        weight = np.maximum(ndimage.gaussian_filter(solid, sigma), 1e-6)
        even = [ndimage.gaussian_filter(paint[..., c] * solid, sigma) / weight for c in range(3)]
        color = np.where(solid[..., None] > 0, np.dstack(even) * DEEPER, paint[..., :3])
        out.append((view, np.dstack([color, paint[..., 3]])))
    return out


@dataclass(frozen=True)
class Stage:
    """Draws any frame of a run, at any size."""

    weapon: Weapon | None
    skins: list[Painted]
    glow: np.ndarray

    def show(self, frame: Frame, seed: int, size: tuple[int, int]) -> np.ndarray:
        scene, camera = pose_scene(self.weapon, frame.pose), eye_camera(*size)
        view, surfaces = draw_surfaces(scene, camera, self.skins)
        return add_light(surfaces, view, scene, self.glow, seed)[0]


@dataclass
class Studio:
    """Who paints, how, and where the paintings are kept."""

    comfy: Comfy
    brief: Brief
    folder: Path
    freedom: float  # 0 leaves the sketch as it is, 1 ignores its colours
    looks: str = ""  # the weapon's
    plate: Path | None = None  # a painting whose style to follow, instead of a new one
    screen: tuple[int, int] = (960, 540)
    bank: PaintBank = field(default_factory=PaintBank)

    @property
    def size(self) -> tuple[int, int]:
        return self.screen[0] * OVERSAMPLE, self.screen[1] * OVERSAMPLE

    def style_plate(self) -> Image.Image:
        """The painting that sets the style, kept beside the result for the next one."""
        if self.plate is not None:
            with Image.open(self.plate) as image:
                plate = image.convert("RGB")
        else:
            print("painting-style ...", flush=True)
            plate = paint_plate(self.brief.style, self.brief.seed, self.brief.steps, self.comfy)
        plate.save(self.folder / "style.png")
        return square(plate)

    def brush(self) -> Brush:
        brief = self.brief
        return Brush(
            "",
            FRAME_NEGATIVE,
            self.freedom,
            brief.seed,
            brief.steps,
            brief.control_strength,
            brief.control_end,
            self.comfy.put_image(self.style_plate()),
        )

    def paint(
        self, stage: Stage, pose: Pose, window: Window, brush: Brush, name: str
    ) -> np.ndarray:
        """One frame. What is new in it is painted freely and remembered."""
        scene, camera = pose_scene(stage.weapon, pose), eye_camera(*self.size)
        view, plain = draw_surfaces(scene, camera, stage.skins)
        spots = find_spots(scene, camera, AHEAD)
        dressed, known = self.bank.dress(plain, spots)
        # Flames flicker from pose to pose, but one pose always gets the same.
        flicker = int(1000 * abs(sum(pose.values())))
        lit, hidden = add_light(dressed, view, scene, stage.glow, flicker)
        prompt = frame_prompt(self.brief.subject, self.looks, pose, self.brief.style)
        sketch = Sketch(lit, view, known, hidden)
        kept = self.folder / "paintings" / f"{name.replace(' ', '-').replace('/', '-of-')}.png"
        kept.parent.mkdir(parents=True, exist_ok=True)
        image = paint_over(sketch, window, replace(brush, prompt=prompt), kept, self.comfy)
        self.bank.add(image, plain, spots, known | hidden)
        return image


def paint_frames(
    stage: Stage, played: dict[str, list[Frame]], studio: Studio
) -> dict[str, list[np.ndarray]]:
    """Every frame painted whole. One by one: they are large, and there is one painter."""
    small = max(1, studio.screen[0] // 2), max(1, studio.screen[1] // 2)
    masks = [stage.show(f, 0, small)[..., 3] > 0.5 for frames in played.values() for f in frames]
    window = window_around(masks, studio.size)
    # The arm comes first, then the weapon, whose markings are worth keeping.
    stage = replace(stage, skins=[*map(underpaint, stage.skins[:1]), *stage.skins[1:]])
    brush = studio.brush()
    done: dict[tuple, np.ndarray] = {}

    def painted(pose: Pose, name: str) -> np.ndarray:
        # Movements start and end at rest: one painting of it keeps them from jumping.
        key = tuple(np.round(list(pose.values()), 3))
        if key not in done:
            print(f"{name} ...", flush=True)
            image = studio.paint(stage, pose, window, brush, name)
            done[key] = shrink(image, 1 / OVERSAMPLE).astype(np.float32)
        return done[key]

    # First, as the frame most of the others go on from.
    painted(rest_pose(stage.weapon), "rest")
    return {
        name: [painted(f.pose, f"{name} {i}/{len(frames)}") for i, f in enumerate(frames, 1)]
        for name, frames in played.items()
    }
