"""Draw a first-person scene from the eye: painted shapes, their shading, and what glows."""

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from sprite_bench.correct import blend
from sprite_bench.grasp import Scene
from sprite_bench.guides import Camera, View, render
from sprite_bench.meshes import draw_skin, in_front
from sprite_bench.skin import rest_view

AHEAD = 180.0  # looking the way the body faces, as a back view does
FIELD = 60.0  # degrees from the top of the screen to its bottom
SUN = np.array([-0.55, 0.75, 0.45])
BACK = np.array([0.9, 0.1, -0.2])
COLD = np.array([0.75, 0.9, 1.0])
FLASH = np.array([1.0, 0.72, 0.28])
# Metres of depth between neighbouring pixels that count as one thing in front of another.
STEP = 0.009
# How many tongues go round a flame, and how tall.
TONGUES = ((3, 0.55), (5, 0.50), (11, 0.30), (17, 0.16))

Painted = list[tuple[View, np.ndarray]]


@dataclass(frozen=True)
class Glow:
    at: np.ndarray  # view space
    size: float  # metres
    color: np.ndarray
    spiky: bool = False


def glow_colors(color: np.ndarray) -> np.ndarray:
    """Core, middle and rim of a glow."""
    return np.stack([np.ones(3), 0.45 + 0.55 * color, color])


def eye_camera(width: int, height: int) -> Camera:
    focal = height / 2 / np.tan(np.radians(FIELD / 2))
    return Camera(width, height, focal, height / 2, eye=True)


def see(scene: Scene, camera: Camera) -> tuple[View, np.ndarray, View]:
    """The whole scene, where in it the arms are, and their skin as it was painted."""
    arms, painted = draw_skin(scene.arms, camera, AHEAD)
    view, is_arm = in_front(arms, render(scene.shapes, camera, AHEAD))
    return view, is_arm, painted


def _clothe(
    view: View, is_arm: np.ndarray, rest: View, scene: Scene, skins: list[Painted]
) -> np.ndarray:
    """Look every pixel's colour up at the same spot of the shapes as they were painted."""
    frame = np.zeros((*view.mask.shape, 4))
    seen = [replace(rest, mask=is_arm)]
    held = replace(view, mask=view.mask & ~is_arm)
    if held.mask.any():
        seen.append(rest_view(held, scene.shapes, scene.rest))
    for painted, now in zip(skins, seen, strict=False):
        mine = now.mask
        if not mine.any():
            continue
        color, covered = blend(painted, now)
        frame[covered, :3] = color[covered]
        bare = mine & ~covered
        if bare.any() and covered.any():
            row, col = ndimage.distance_transform_edt(
                ~covered, return_distances=False, return_indices=True
            )
            frame[bare, :3] = frame[row[bare], col[bare], :3] * 0.8
    frame[view.mask, 3] = 1
    return frame


def _shade(view: View) -> np.ndarray:
    """Light from above, and a dark line where a finger lies in front of something. The paint
    alone would leave a fist flat: it was painted on an open hand."""
    light = np.clip(view.normal @ (SUN / np.linalg.norm(SUN)), 0, 1)
    shade = 0.40 + 0.85 * light
    depth = np.where(view.mask, view.depth, -10.0)
    nearest = ndimage.maximum_filter(depth, size=3)
    gap = np.clip((nearest - depth) / STEP - 1, 0, 1)
    return shade * (1 - 0.55 * gap)


def _shine(view: View) -> np.ndarray:
    """What sweat and steel add: a highlight, and an edge lit from behind, against the dark."""
    half = SUN / np.linalg.norm(SUN) + np.array([0, 0, 1])
    glint = np.clip(view.normal @ (half / np.linalg.norm(half)), 0, 1) ** 22
    behind = np.clip(view.normal @ (BACK / np.linalg.norm(BACK)), 0, 1)
    edge = behind * np.clip(1 - view.normal[..., 2], 0, 1) ** 2
    return np.where(view.mask, 0.10 * glint, 0)[..., None] + (
        np.where(view.mask, 0.22 * edge, 0)[..., None] * COLD
    )


def _lit(frame: np.ndarray, view: View, seen: np.ndarray, glow: Glow) -> None:
    """What a glow adds to the surfaces around it."""
    toward = glow.at - seen
    far = np.linalg.norm(toward, axis=-1)
    facing = np.clip((view.normal * toward).sum(-1) / np.maximum(far, 1e-6), 0, 1)
    strength = (0.25 + facing) / (1 + (far / (2.4 * glow.size)) ** 2)
    frame[..., :3] += np.where(view.mask, strength, 0)[..., None] * glow.color * 0.5


def _add_glow(frame: np.ndarray, view: View, glow: Glow, seed: int) -> None:
    """A bright core in flickering tongues. Sprites know no half-clear pixels, so it is drawn
    in solid bands: white, pale, full colour."""
    camera = view.camera
    if -glow.at[2] < 0.1:
        return
    x, y = camera.to_pixels(glow.at)
    radius = glow.size * camera.scale / -glow.at[2]
    rows, cols = np.mgrid[: camera.height, : camera.width]
    away = np.hypot(cols - x, rows - y) / max(radius, 1e-6)
    around = np.arctan2(rows - y, cols - x)
    chance = np.random.default_rng(seed)
    phase, turns = chance.uniform(0, 2 * np.pi, 3), chance.uniform(0, np.pi, len(TONGUES))
    # Uneven tongues of burning gas, finer ones upon the coarse.
    tongues = sum(
        tall * (1 - np.abs(np.sin(around * count / 2 + turn))) ** 2
        for (count, tall), turn in zip(TONGUES, turns, strict=True)
    )
    if glow.spiky:
        edge = 0.42 + tongues
    else:
        # A flame held in the air: round below, licking upwards.
        upwards = np.clip(-np.sin(around), 0, 1)
        edge = 0.85 + tongues * (0.15 + 0.75 * upwards)
    inside = (away < edge) & (view.depth < glow.at[2])
    level = away / np.maximum(edge, 1e-6)
    swirl = 0.08 * np.sin(level * 9 + around * 2 + phase[2]) + 0.05 * np.sin(
        level * 17 - around * 5 + phase[0]
    )
    white, bright, rim = glow_colors(glow.color)
    color = np.where((level + swirl < 0.72)[..., None], bright, rim)
    color = np.where((level + swirl < 0.42)[..., None], white, color)
    frame[inside, :3] = color[inside]
    frame[inside, 3] = 1


def draw_scene(
    scene: Scene, camera: Camera, skins: list[Painted], glow: np.ndarray, seed: int = 0
) -> np.ndarray:
    """`skins` are the painted views of the arm and, when one is held, of the weapon."""
    view, surfaces = draw_surfaces(scene, camera, skins)
    return add_light(surfaces, view, scene, glow, seed)[0]


def draw_surfaces(
    scene: Scene, camera: Camera, skins: list[Painted]
) -> tuple[View, np.ndarray]:
    """The arms and the weapon by daylight, without what glows."""
    view, is_arm, rest = see(scene, camera)
    frame = _clothe(view, is_arm, rest, scene, skins)
    frame[..., :3] = frame[..., :3] * _shade(view)[..., None] + _shine(view)
    return view, frame


def add_light(
    surfaces: np.ndarray, view: View, scene: Scene, glow: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """What glows, and its light on the surfaces. Also returns where it hides them."""
    frame = surfaces.copy()
    glows = [Glow(view.turn @ at, size, glow) for at, size in scene.lights]
    if scene.muzzle is not None:
        at, size = scene.muzzle
        # Just ahead of the muzzle, so that the barrel hides its middle.
        ahead = view.turn @ (at + np.array([0, 0, 0.02]))
        glows.append(Glow(ahead, 0.11 * size, FLASH, spiky=True))
    seen = view.position @ view.turn.T
    for one in glows:
        _lit(frame, view, seen, one)
    np.clip(frame, 0, 1, out=frame)
    lit = frame.copy()
    for one in sorted(glows, key=lambda g: g.at[2]):
        _add_glow(frame, view, one, seed)
    return frame, (frame != lit).any(axis=-1)
