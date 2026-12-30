"""Cut a figure from a backdrop painted with visible brushstrokes.

`cutout.cut_out` looks for smooth backdrop and trusts the guide for the rest. A painterly
backdrop is not smooth, and a painter may draw the figure smaller than the guide, so that
trust kept slabs of backdrop as if they were arms. Here the backdrop is known by its colour
instead, followed inwards from the edge of the image, and the figure is moved onto the
guide before the guide has any say.
"""

import numpy as np
from scipy import ndimage

from sprite_bench.correct import bleed, find_fit, place
from sprite_bench.cutout import near_guide

# How far, as a multiple of the backdrop's own unevenness, a colour may be off and still
# be backdrop, and the limits of that.
SPREAD = 3.5
TOLERANCE = (0.045, 0.13)
# Pixels the backdrop may advance at a time, always compared with the backdrop next to it.
ADVANCE = 8
ROUNDS = 120
FRAME = 3
# Only this deep inside the guide, as a share of its height, is a pixel surely the figure.
DEEP = 0.03


def _apart(rgb: np.ndarray, known: np.ndarray, reach: float) -> np.ndarray:
    """Colour difference from the average of the `known` backdrop nearby; 1 without any."""
    weight = ndimage.gaussian_filter(known.astype(float), reach)
    near = weight > 1e-4
    out = np.zeros(known.shape)
    for c in range(3):
        mean = ndimage.gaussian_filter(rgb[..., c] * known, reach) / np.maximum(weight, 1e-4)
        out = np.maximum(out, np.abs(rgb[..., c] - mean))
    return np.where(near, out, 1.0)


def _edge(shape: tuple[int, ...], width: int) -> np.ndarray:
    out = np.ones(shape[:2], bool)
    out[width:-width, width:-width] = False
    return out


def find_backdrop(rgb: np.ndarray, guide: np.ndarray | None = None) -> np.ndarray:
    """Every pixel of backdrop. The guide, if given, must already fit the figure."""
    calm = ndimage.gaussian_filter(rgb, (1.5, 1.5, 0))
    edge = _edge(rgb.shape, FRAME)
    usual = np.median(calm[edge], axis=0)
    off = np.abs(calm - usual).max(axis=-1)
    # A figure may touch the edge; its colours are the ones far from the usual one there.
    known = edge & (off <= max(TOLERANCE[1], 2 * float(np.median(off[edge]))))
    uneven = _apart(calm, known, ADVANCE)[known]
    tolerance = float(np.clip(SPREAD * uneven.mean(), *TOLERANCE)) if uneven.size else 0.0
    deep = np.zeros(known.shape, bool)
    if guide is not None:
        deep = ndimage.distance_transform_edt(guide) > max(2, guide.shape[0] * DEEP)
    known = _spread(calm, known, tolerance, deep)
    if guide is not None and known.any():
        # Backdrop shut in between limbs: the right colour, where the guide has a gap.
        row, col = ndimage.distance_transform_edt(
            ~known, return_distances=False, return_indices=True
        )
        same = np.abs(calm - calm[row, col]).max(axis=-1) < tolerance
        shut_in = ndimage.binary_opening(same & ~guide, iterations=1)
        known = _spread(calm, known | shut_in, tolerance, deep)
    # The calmed picture blurs outlines, so finish the last pixels on the sharp one.
    close = _apart(rgb, known, 2) < tolerance
    return ndimage.binary_dilation(known, iterations=3, mask=close & ~deep) | known


def _spread(calm: np.ndarray, known: np.ndarray, tolerance: float, deep: np.ndarray) -> np.ndarray:
    for _ in range(ROUNDS):
        alike = (_apart(calm, known, ADVANCE / 2) < tolerance) & ~deep
        grown = known | ndimage.binary_dilation(known, iterations=ADVANCE, mask=alike)
        if (grown & ~known).sum() < 10:
            return grown
        known = grown
    return known


def _largest(solid: np.ndarray) -> np.ndarray:
    labels, count = ndimage.label(ndimage.binary_opening(solid, iterations=2))
    if not count:
        raise ValueError("nothing was left after removing the background")
    return labels == 1 + int(np.argmax(ndimage.sum_labels(solid, labels, range(1, count + 1))))


def settle(frame: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """Move and scale a whole picture so that the figure in it covers the guide."""
    solid = _largest(~find_backdrop(frame[..., :3]))
    placed = place(frame, guide.shape, *find_fit(solid, guide))
    return bleed(placed)


def cut_painting(frame: np.ndarray, guide: np.ndarray) -> np.ndarray:
    """The figure alone, from an opaque picture in which it already covers the guide."""
    solid = ndimage.binary_opening(~find_backdrop(frame[..., :3], guide), iterations=1)
    out = frame.copy()
    out[..., 3] = near_guide(solid, guide)
    return out


def silhouette_match(frame: np.ndarray, guide: np.ndarray) -> float:
    """How well a cut-out covers the guide and nothing else, 0-1."""
    solid = frame[..., 3] > 0.5
    return float((solid & guide).sum() / max(1, (solid | guide).sum()))
