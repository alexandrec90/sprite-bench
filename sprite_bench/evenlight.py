"""Take the painter's own light out of a painting, so that two sides of a thing match.

Painters light a sheet from one side and make one view darker than the next. Turned into a
moving hand, that shows as a hard line where the two paintings meet. Light depends on which way
a surface faces, and colour does not, so the part of the brightness that follows the guide's
normals is light. Veins, dirt and gloves do not follow them, and stay.
"""

import numpy as np
from scipy import ndimage

from sprite_bench.guides import View

BRIGHTNESS = np.array([0.299, 0.587, 0.114])
DARKEST = 0.02
# Beyond this many e-folds, what is brought back is noise.
MOST = 0.7
# Surfaces facing the painter less than this take the brightness of the nearest that do.
SQUARE = 0.65
BLUR = 10  # pixels
PATCH = 24  # pixels; wider than a vein, narrower than a muscle
GLOSS = 0.7  # the share of such patches that is taken out
PALE = 0.6  # the share of a strange hue that is


def _light(normal: np.ndarray, brightness: np.ndarray) -> np.ndarray:
    """The share of log brightness that the direction of the surface explains."""
    terms = np.concatenate([np.ones((len(normal), 1)), normal], axis=1)
    light = terms @ np.linalg.lstsq(terms, brightness, rcond=None)[0]
    return np.clip(light - np.median(light), -MOST, MOST)


def _broad(view: View, values: np.ndarray, blur: float) -> np.ndarray:
    """Blurred, without anything from outside the figure."""
    total = ndimage.gaussian_filter(np.where(view.mask, values, 0), blur)
    return total / np.maximum(ndimage.gaussian_filter(view.mask.astype(float), blur), 1e-6)


def _edge_shadow(view: View, brightness: np.ndarray) -> np.ndarray:
    """What to add at the edges of a painting, whose shadows would be stretched over the
    sides of a thing. Only the broad tone changes, so a line or a scar stays."""
    broad = _broad(view, brightness, BLUR)
    square = view.mask & (view.normal[..., 2] > SQUARE)
    if not square.any():
        return np.zeros_like(broad)
    row, col = ndimage.distance_transform_edt(~square, return_distances=False, return_indices=True)
    share = np.clip((SQUARE + 0.1 - view.normal[..., 2]) / 0.25, 0, 1)
    return share * np.maximum(broad[row, col] - broad, 0)


def even_light(frames: list[np.ndarray], views: list[View]) -> list[np.ndarray]:
    """Every frame evenly lit, in the tone that they have between them as painted."""
    colors, painted = [], []
    for frame, view in zip(frames, views, strict=True):
        rgb = np.maximum(frame[..., :3], DARKEST)
        painted.append(np.median(np.log(rgb[view.mask]), axis=0))
        lifted = _edge_shadow(view, np.log(rgb @ BRIGHTNESS))[..., None]
        color = (np.log(rgb) + lifted)[view.mask]
        light = _light(view.normal[view.mask], np.log(np.exp(color) @ BRIGHTNESS))
        color = color - light[:, None]
        # Painted gloss and shade of whole muscles would stay put while the arm turns.
        tone = np.zeros(view.mask.shape)
        tone[view.mask] = np.log(np.exp(color) @ BRIGHTNESS)
        patches = _broad(view, tone, PATCH)[view.mask]
        color = color - GLOSS * (patches - np.median(patches))[:, None]
        # Gloss also takes the hue of the lamp, which darkened looks like grey skin.
        hue = color - np.log(np.exp(color) @ BRIGHTNESS)[:, None]
        colors.append(color - PALE * (hue - np.median(hue, axis=0)))
    tones = [np.median(color, axis=0) for color in colors]
    best = np.mean(painted, axis=0)
    out = []
    for frame, view, color, tone in zip(frames, views, colors, tones, strict=True):
        even = frame.copy()
        even[view.mask, :3] = np.clip(np.exp(color + best - tone), 0, 1)
        out.append(even)
    return out
