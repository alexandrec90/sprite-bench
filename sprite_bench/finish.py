"""Turn corrected frames into game sprites: shrink, share one palette, mirror, export."""

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from sprite_bench.correct import bleed, to_array, to_image

GIF_SCALE = 3
BACKDROP = (58, 58, 66)


def shrink(frame: np.ndarray, factor: float) -> np.ndarray:
    """Area-average down by `factor`, then make every pixel fully solid or fully clear."""
    size = (max(1, round(frame.shape[1] * factor)), max(1, round(frame.shape[0] * factor)))
    flat = np.concatenate([frame[..., :3] * frame[..., 3:], frame[..., 3:]], axis=-1)
    small = np.stack(
        [
            np.asarray(
                Image.fromarray(flat[..., c].astype(np.float32)).resize(size, Image.Resampling.BOX)
            )
            for c in range(4)
        ],
        axis=-1,
    ).astype(float)
    solid = small[..., 3] >= 0.5
    out = np.zeros_like(small)
    out[solid, :3] = small[solid, :3] / small[solid, 3:]
    out[solid, 3] = 1
    return out


def resize_soft(frame: np.ndarray, factor: float) -> np.ndarray:
    """Scale by `factor` keeping every colour, with edges that fade over a pixel or two."""
    solid = frame[..., 3] > 0.5
    size = (max(1, round(frame.shape[1] * factor)), max(1, round(frame.shape[0] * factor)))
    if not solid.any():
        return np.zeros((size[1], size[0], 4))
    # The fade is taken from inside the figure: just outside it lies the painter's backdrop.
    alpha = np.clip(2 * ndimage.gaussian_filter(solid.astype(float), 1.0) - 1, 0, 1)
    layers = np.dstack([bleed(frame)[..., :3], alpha])
    return np.stack(
        [
            np.asarray(
                Image.fromarray(layers[..., c].astype(np.float32)).resize(
                    size, Image.Resampling.BICUBIC
                )
            )
            for c in range(4)
        ],
        axis=-1,
    ).clip(0, 1)


def _with_colors(reduced: Image.Image, keep: np.ndarray) -> Image.Image:
    """The palette of a reduced image with these colours, 0 to 1, added to it."""
    known = list(reduced.getpalette() or [])[: 3 * (int(np.asarray(reduced).max()) + 1)]
    known += np.round(np.clip(keep, 0, 1) * 255).astype(int).ravel().tolist()
    palette = Image.new("P", (1, 1))
    # Unused places repeat the first colour, or they would offer a black nobody asked for.
    palette.putpalette(known + known[:3] * (256 - len(known) // 3))
    return palette


def share_palette(
    frames: list[np.ndarray], colors: int, keep: np.ndarray | None = None
) -> list[np.ndarray]:
    """Reduce all frames to one palette of at most `colors` colours. Those in `keep` are among
    them whatever the rest: a muzzle flash is too rare to get a colour otherwise."""
    solid = [f[..., 3] > 0.5 for f in frames]
    pixels = np.concatenate([f[m][:, :3] for f, m in zip(frames, solid, strict=True)])
    if not len(pixels):
        return frames
    strip = Image.fromarray(np.round(pixels[None] * 255).astype(np.uint8))
    free = colors if keep is None else max(1, colors - len(keep))
    reduced = strip.quantize(free, Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    if keep is not None:
        palette = _with_colors(reduced, keep)
        reduced = strip.quantize(palette=palette, dither=Image.Dither.NONE)
    mapped = np.asarray(reduced.convert("RGB"), float)[0] / 255
    out, start = [], 0
    for frame, mask in zip(frames, solid, strict=True):
        new, count = frame.copy(), int(mask.sum())
        new[mask, :3] = mapped[start : start + count]
        start += count
        out.append(new)
    return out


def eight_way(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Rotations 1-8 from the five painted ones; 6, 7 and 8 mirror 4, 3 and 2."""
    if len(frames) != 5:
        raise ValueError(f"expected 5 frames, got {len(frames)}")
    return [*frames, *(frames[i][:, ::-1] for i in (3, 2, 1))]


def on_backdrop(frame: np.ndarray, scale: int = GIF_SCALE) -> Image.Image:
    base = Image.new("RGBA", (frame.shape[1], frame.shape[0]), (*BACKDROP, 255))
    base.alpha_composite(to_image(frame))
    size = (base.width * scale, base.height * scale)
    return base.convert("RGB").resize(size, Image.Resampling.NEAREST)


def export(frames: list[np.ndarray], folder: Path, name: str, ground: int) -> None:
    """Write the sprites, a strip of all five, a turntable GIF and the drawing offsets."""
    folder.mkdir(parents=True, exist_ok=True)
    offsets = {}
    for number, frame in enumerate(frames, start=1):
        # A2A8 means: rotation 2, also used mirrored as rotation 8.
        mirror = f"A{10 - number}" if number in (2, 3, 4) else ""
        file = f"{name}A{number}{mirror}.png"
        to_image(frame).save(folder / file)
        offsets[file] = {"x": frame.shape[1] // 2, "y": ground}
    (folder / "offsets.json").write_text(json.dumps(offsets, indent=2) + "\n", encoding="utf-8")
    to_image(np.concatenate(frames, axis=1)).save(folder / "strip.png")
    turn = [on_backdrop(f) for f in eight_way(frames)]
    turn[0].save(
        folder / "turntable.gif", save_all=True, append_images=turn[1:], duration=220, loop=0
    )


def load_frames(paths: list[Path]) -> list[np.ndarray]:
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(to_array(image))
    return frames
