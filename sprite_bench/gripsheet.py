"""A close look at the hands from all around, for fitting a grip to a weapon."""

from dataclasses import replace

import numpy as np
from PIL import Image

from sprite_bench.grasp import Scene, pose_scene, rest_pose
from sprite_bench.guides import Camera, join, render, shaded_image
from sprite_bench.hands import load_arm
from sprite_bench.meshes import draw_skin, in_front
from sprite_bench.weapons import Weapon

CELL = 384
ACROSS = 0.27  # metres
ANGLES = (180, 225, 270, 0, 90)  # from behind, as the player sees it, and round the thumb's side


def _around(scene: Scene, middle: np.ndarray) -> Image.Image:
    camera = Camera(CELL, CELL, CELL / ACROSS, CELL / 2)
    arms = replace(scene.arms, points=scene.arms.points - middle)
    shapes = [replace(e, center=e.center - middle) for e in scene.shapes]
    images = []
    for angle in ANGLES:
        view, is_arm = in_front(draw_skin(arms, camera, angle)[0], render(shapes, camera, angle))
        pixels = np.asarray(shaded_image(view)).copy()
        held = view.mask & ~is_arm
        pixels[held] = pixels[held] * np.array([0.55, 0.7, 1.0])
        images.append(Image.fromarray(pixels))
    return join(images)


def grip_sheet(weapon: Weapon | None) -> Image.Image:
    """One row for each way the hands hold this weapon; for bare hands, a fist and a claw."""
    rest = rest_pose(weapon)
    if weapon is None:
        flat = {**rest, "out_l": 0.5, "pitch_r": 0, "yaw_r": 0, "roll_r": 60}
        fist = dict.fromkeys(("thumb_r", "index_r", "middle_r", "ring_r", "little_r"), 1.0)
        poses = [("r", {**flat, **fist}), ("r", {**flat, "hook_r": 0.8})]
    else:
        level = {**rest, **{j: 0.0 for j in ("w_pitch", "w_yaw", "w_roll")}}
        poses = [("r", {**level, "support": 0.0})]
        for joint in ("support", "at_mag", "at_action"):
            hold = {"support": weapon.support, "at_mag": weapon.mag, "at_action": weapon.action}
            if hold[joint] is not None:
                poses.append(("l", {**level, "support": 0.0, joint: 1.0}))
    rows = []
    for side, pose in poses:
        scene = pose_scene(weapon, pose)
        half = len(scene.arms.points) // 2
        skin = scene.arms.points[:half] if side == "r" else scene.arms.points[half:]
        rows.append(_around(scene, _palm(skin)))
    sheet = Image.new("RGB", (rows[0].width, sum(row.height for row in rows)))
    for i, row in enumerate(rows):
        sheet.paste(row, (0, i * CELL))
    return sheet


def _palm(skin: np.ndarray) -> np.ndarray:
    in_palm = load_arm().weights[:, 2] > 0.9
    return skin[in_palm].mean(axis=0)
