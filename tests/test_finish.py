"""Shrinking, palettes and export."""

import json

import numpy as np
import pytest
from PIL import Image

from sprite_bench.finish import (
    eight_way,
    export,
    load_frames,
    resize_soft,
    share_palette,
    shrink,
)


def frames(count=5):
    rng = np.random.default_rng(0)
    out = []
    for _ in range(count):
        frame = np.zeros((40, 20, 4))
        frame[5:35, 4:12, :3] = rng.random((30, 8, 3))
        frame[5:35, 4:12, 3] = 1
        out.append(frame)
    return out


def test_shrink_gives_hard_edges_without_dark_fringes():
    frame = np.zeros((40, 40, 4))
    frame[8:33, 8:33] = [0.9, 0.5, 0.2, 1]
    small = shrink(frame, 0.25)
    assert small.shape == (10, 10, 4)
    assert set(np.unique(small[..., 3])) == {0, 1}
    assert small[small[..., 3] == 1][:, :3] == pytest.approx(
        np.tile([0.9, 0.5, 0.2], (int(small[..., 3].sum()), 1)), abs=0.001
    )


def test_a_soft_edge_fades_without_showing_the_backdrop():
    frame = np.full((40, 40, 4), [1.0, 1.0, 1.0, 0.0])
    frame[8:33, 8:33] = [0.9, 0.5, 0.2, 1]
    out = resize_soft(frame, 0.8)
    assert out.shape == (32, 32, 4)
    fading = (out[..., 3] > 0) & (out[..., 3] < 1)
    assert fading.any() and out[16, 16, 3] == 1 and out[0, 0, 3] == 0
    assert out[fading][:, :3] == pytest.approx(
        np.tile([0.9, 0.5, 0.2], (int(fading.sum()), 1)), abs=0.001
    )
    assert not resize_soft(np.zeros((10, 10, 4)), 0.5).any()


def test_palette_is_shared_and_bounded():
    reduced = share_palette(frames(), 8)
    pixels = np.concatenate([f[f[..., 3] > 0][:, :3] for f in reduced])
    assert len(np.unique(pixels, axis=0)) <= 8


def test_a_kept_colour_survives_however_rare():
    frame = np.ones((200, 200, 4))
    frame[..., :3] = np.random.default_rng(0).uniform(0.2, 0.9, (200, 200, 3))
    flash = np.array([1.0, 0.72, 0.28])
    frame[1, 1, :3] = flash
    (reduced,) = share_palette([frame], 6, keep=flash[None])
    assert reduced[1, 1, :3] == pytest.approx(flash, abs=0.005)
    assert len(np.unique(reduced[..., :3].reshape(-1, 3), axis=0)) <= 6


def test_palette_of_empty_frames_is_a_no_op():
    empty = [np.zeros((4, 4, 4))]
    assert share_palette(empty, 8) is empty


def test_eight_way_mirrors():
    eight = eight_way(frames())
    assert len(eight) == 8
    assert (eight[7] == eight[1][:, ::-1]).all()
    assert (eight[5] == eight[3][:, ::-1]).all()
    with pytest.raises(ValueError, match="5 frames"):
        eight_way(frames(3))


def test_export_and_load(tmp_path):
    made = frames()
    export(made, tmp_path / "out", "TEST", 35)
    names = {p.name for p in (tmp_path / "out").glob("TEST*.png")}
    assert names == {"TESTA1.png", "TESTA2A8.png", "TESTA3A7.png", "TESTA4A6.png", "TESTA5.png"}
    offsets = json.loads((tmp_path / "out" / "offsets.json").read_text(encoding="utf-8"))
    assert offsets["TESTA1.png"] == {"x": 10, "y": 35}
    with Image.open(tmp_path / "out" / "turntable.gif") as gif:
        assert gif.n_frames == 8
    loaded = load_frames([tmp_path / "out" / "TESTA1.png"])[0]
    assert loaded == pytest.approx(made[0], abs=0.003)
