"""Remove the backdrop from a painted figure.

Painted backdrops are never one colour: they carry gradients, halos and floor shadows. So
background is grown through smooth colour from the image border, and a guide silhouette,
when there is one, settles what colour cannot: skin that matches the backdrop, and
backdrop trapped between the limbs.
"""

import numpy as np
from scipy import ndimage

# Colour change per pixel below which a region counts as smooth. Backdrops ramp slowly;
# painted skin is textured and has outlines.
SMOOTH = 0.012
# Colour difference from the nearest known background that still counts as background.
ALIKE = 0.08
# The same where the only evidence is that the guide has a gap there.
SAME = 0.025
# Pixels to creep from smooth background towards an outline.
CREEP = 3
# The same for a whole smooth patch trapped inside the figure, which gradients shift more.
POCKET_ALIKE = 0.22
# As shares of the image height: how deep the painted outline may cut into the guide, how
# far horns and gear may reach out of it, how far toes may hang below it and stick out
# beside it, and how high above the ground that last limit applies.
INSET = 0.01
REACH = 0.09
BELOW = 0.015
TOES = 0.02
FEET = 0.04


def _roughness(rgb: np.ndarray) -> np.ndarray:
    channels = [ndimage.gaussian_gradient_magnitude(rgb[..., c], 1.0) for c in range(3)]
    return np.max(channels, axis=0)


def _touching_border(labels: np.ndarray) -> np.ndarray:
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return np.isin(labels, np.unique(edge[edge > 0]))


def _difference(rgb: np.ndarray, known: np.ndarray) -> np.ndarray:
    """How far each pixel's colour is from that of the nearest `known` pixel."""
    row, col = ndimage.distance_transform_edt(~known, return_distances=False, return_indices=True)
    return np.abs(rgb - rgb[row, col]).max(axis=-1)


def _pockets(rgb: np.ndarray, labels: np.ndarray, back: np.ndarray, guide: np.ndarray):
    """Smooth patches the border cannot reach, that lie where the guide has a gap."""
    found = np.zeros_like(back)
    ids = np.setdiff1d(np.unique(labels[~guide & ~back]), [0])
    if not ids.size:
        return found
    difference = _difference(rgb, back)
    inside = ndimage.mean(guide, labels, ids)
    apart = ndimage.mean(difference, labels, ids)
    chosen = ids[(np.asarray(inside) < 0.3) & (np.asarray(apart) < POCKET_ALIKE)]
    return np.isin(labels, chosen)


def find_background(rgb: np.ndarray, guide: np.ndarray | None = None) -> np.ndarray:
    core = np.zeros(rgb.shape[:2], bool)
    if guide is not None:
        core = ndimage.distance_transform_edt(guide) > max(1, round(guide.shape[0] * INSET))
    labels, _ = ndimage.label((_roughness(rgb) < SMOOTH) & ~core)
    back = _touching_border(labels)
    if not back.any():
        return back
    if guide is not None:
        back |= _pockets(rgb, labels, back, guide)
    difference = _difference(rgb, back)
    if guide is not None:
        # Gaps too narrow to hold a smooth patch, such as the top of an armpit.
        back |= ndimage.binary_opening((difference < SAME) & ~guide)
    # Smoothing blurs outlines, so `back` stops short of them. Creep up to the outline, but
    # no further: skin the colour of the backdrop starts right behind it.
    return ndimage.binary_dilation(back, iterations=CREEP, mask=(difference < ALIKE) & ~core) | back


def _near_guide(solid: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Drop what the guide rules out: far away, under the feet, or loose from the body."""
    height = guide.shape[0]
    away = ndimage.distance_transform_edt(~guide)
    keep = solid & (away <= max(4, round(height * REACH)))
    ground = np.flatnonzero(guide.any(axis=1))[-1] + 1
    # Floor shadows pool around the feet, where nothing but toes should stick out.
    feet = np.s_[ground - round(height * FEET) :]
    keep[feet] &= away[feet] <= max(2, round(height * TOES))
    keep[ground + max(1, round(height * BELOW)) :] = False
    labels, _ = ndimage.label(keep)
    return np.isin(labels, np.setdiff1d(np.unique(labels[guide]), [0]))


def cut_out(frame: np.ndarray, guide: np.ndarray | None = None) -> np.ndarray:
    """Make the background transparent, keeping any transparency the image came with."""
    out = frame.copy()
    if frame[..., 3].min() > 0.5:
        solid = ~find_background(frame[..., :3], guide)
        solid = ndimage.binary_opening(solid, iterations=1)
        if guide is not None:
            solid |= ndimage.distance_transform_edt(guide) > max(1, round(guide.shape[0] * INSET))
        out[..., 3] = solid
    if guide is not None and guide.any():
        out[..., 3] *= _near_guide(out[..., 3] > 0.5, guide)
    return out


def opaque(figure: np.ndarray, original: np.ndarray) -> np.ndarray:
    """Put a roughly cut figure back on its own flat backdrop, so that it can be cut again
    once a guide is known. Images that came with transparency are left as they are."""
    if original[..., 3].min() <= 0.5:
        return figure
    border = np.concatenate([original[0], original[-1], original[:, 0], original[:, -1]])
    out = figure.copy()
    alpha = figure[..., 3:]
    out[..., :3] = figure[..., :3] * alpha + np.median(border, axis=0)[:3] * (1 - alpha)
    out[..., 3] = 1
    return out
