"""Make sprite_bench/arm.npz, the sculpted arm of the first-person view, from MakeHuman's body.

MakeHuman's meshes, rigs and muscle shapes are CC0 (LICENSE.ASSETS.md in its repository), so
the result may be shipped. Run it again only to change the build of the arm, with `--muscle`.
"""

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = (
    "https://raw.githubusercontent.com/makehumancommunity/makehuman/"
    "a8bc2d54ff0ac92e78ff71431b1023eda42bf482/makehuman/data/"
)
MESH, RIG, WEIGHTS = "3dobjs/base.obj", "rigs/default.mhskel", "rigs/default_weights.mhw"
# shape: how much of it; `None` is what --muscle says
SHAPES = {
    "targets/macrodetails/caucasian-male-young.target": 1.0,
    "targets/macrodetails/universal-male-young-maxmuscle-averageweight.target": 1.0,
    "targets/armslegs/r-lowerarm-muscle-incr.target": None,
    "targets/armslegs/r-upperarm-muscle-incr.target": None,
}
FINGERS = ("thumb", "index", "middle", "ring", "little")
# our bone: the rig's bones it stands for, right side
BONES = {
    "upper": ("upperarm01", "upperarm02"),
    "fore": ("lowerarm01", "lowerarm02"),
    "palm": ("wrist", "metacarpal1", "metacarpal2", "metacarpal3", "metacarpal4"),
    **{f"{n}_{k}": (f"finger{i}-{k}",) for i, n in enumerate(FINGERS, 1) for k in (1, 2, 3)},
}
DECIMETRES = 0.1
# How much thicker than MakeHuman's each bone's flesh is: its strongest man has a clerk's wrists.
GIRTH = {"upper": 1.25, "fore": 1.36, "palm": 1.12, "thumb": 1.22, "": 1.24}

# Muscles around the upper arm and the forearm: how many, and how deep the valleys, in
# decimetres. MakeHuman's own are too shallow to catch any light.
CORDS = ((4, 0.17), (6, 0.17))


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in (MESH, RIG, WEIGHTS, *SHAPES):
        path = folder / Path(name).name
        if not path.is_file():
            with urllib.request.urlopen(SOURCE + name, timeout=60) as reply:  # noqa: S310 - https
                path.write_bytes(reply.read())


def read_mesh(text: str) -> tuple[list[list[float]], list[list[int]]]:
    """Every point, and the body's own faces, leaving out the helpers for clothes and joints."""
    points, faces, group = [], [], ""
    for line in text.splitlines():
        kind, _, rest = line.partition(" ")
        if kind == "v":
            points.append([float(x) for x in rest.split()])
        elif kind == "g":
            group = rest.strip()
        elif kind == "f" and group == "body":
            faces.append([int(corner.split("/")[0]) - 1 for corner in rest.split()])
    return points, faces


def read_shape(text: str) -> dict[int, list[float]]:
    rows = [line.split() for line in text.splitlines() if line and not line.startswith("#")]
    return {int(row[0]): [float(x) for x in row[1:]] for row in rows}


def smooth(values, quads, sharp: int):
    """One Catmull-Clark step. The first `sharp` columns of `values` are places, which are
    rounded; the others, a bone's pull on each point, are only averaged."""
    import numpy as np

    count = len(values)
    middles = values[quads].mean(axis=1)
    sides = np.stack([quads, np.roll(quads, -1, axis=1)], axis=-1).reshape(-1, 2)
    edges, which = np.unique(np.sort(sides, axis=1), axis=0, return_inverse=True)
    which = which.reshape(-1)
    faces_at = np.bincount(which, minlength=len(edges))
    face_of = np.repeat(np.arange(len(quads)), 4)
    ends = values[edges].mean(axis=1)
    around = np.zeros_like(ends)
    np.add.at(around, which, middles[face_of])
    inner = faces_at == 2
    halves = ends.copy()
    halves[inner, :sharp] = (ends[inner, :sharp] + around[inner, :sharp] / 2) / 2
    moved = values.copy()
    valence = np.bincount(quads.ravel(), minlength=count)[:, None]
    face_mean, edge_mean = np.zeros_like(values), np.zeros_like(values)
    np.add.at(face_mean, quads.ravel(), np.repeat(middles, 4, axis=0))
    np.add.at(edge_mean, edges.ravel(), np.repeat(ends, 2, axis=0))
    ways = np.bincount(edges.ravel(), minlength=count)[:, None]
    round_off = (face_mean / valence + 2 * edge_mean / ways + (valence - 3) * values) / valence
    # Points on the cut through the upper arm stay where they are.
    whole = np.ones(count, bool)
    whole[edges[~inner].ravel()] = False
    moved[whole, :sharp] = round_off[whole, :sharp]
    corner, middle = quads, count + len(edges) + np.arange(len(quads))
    half = count + which.reshape(-1, 4)
    split = [
        np.stack([corner[:, k], half[:, k], middle, half[:, k - 1]], axis=1) for k in range(4)
    ]
    return np.concatenate([moved, halves, middles]), np.concatenate(split)


def hand_frame(wrist, index, middle, little):
    """Columns: the thumb's side, along the fingers, out of the palm."""
    import numpy as np

    ahead = (middle - wrist) / np.linalg.norm(middle - wrist)
    side = index - little
    side -= ahead * (side @ ahead)
    side /= np.linalg.norm(side)
    return np.stack([side, ahead, np.cross(side, ahead)], axis=1)


def thicken(points, pulls, bones, muscle: float):
    """Move every point away from its bones' axes. `bones` are both ends of each."""
    import numpy as np

    out = points.copy()
    for column, name in enumerate(BONES):
        start, end = bones[column]
        along = (end - start) / np.linalg.norm(end - start)
        away = points - start
        away = away - (away @ along)[:, None] * along
        kind = name.split("_")[0]
        out += pulls[:, column : column + 1] * away * (GIRTH.get(kind, GIRTH[""]) - 1) * muscle
    return out


def cords(points, pull, ends, count: int, deep: float):
    """Raise `count` long muscles around a bone, with sharp valleys between them, `deep` from
    valley to ridge. They wind around it a little and fade out towards both ends."""
    import numpy as np

    start, end = ends
    length = np.linalg.norm(end - start)
    along = (end - start) / length
    away = points - start
    share = np.clip(away @ along / length, 0, 1)
    away = away - (away @ along)[:, None] * along
    outward = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-9)
    side = np.cross(along, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    around = np.arctan2(outward @ np.cross(along, side), outward @ side)
    # No two muscles are equally wide.
    around = around + 0.35 * np.sin(around + 1) + 0.9 * share
    ridge = np.abs(np.sin(around * count / 2)) ** 0.8 - 0.68
    belly = np.sin(np.pi * share**0.75) ** 0.8
    return points + outward * (pull * ridge * belly * deep)[:, None]


def make_arm(folder: Path, muscle: float) -> dict:
    """The arrays of arm.npz, in metres, in the hand's own frame with the wrist at the origin."""
    import numpy as np

    found, faces = read_mesh((folder / Path(MESH).name).read_text(encoding="utf-8"))
    points = np.array(found)
    for name, share in SHAPES.items():
        shape = read_shape((folder / Path(name).name).read_text(encoding="utf-8"))
        amount = muscle if share is None else share
        points[list(shape)] += amount * np.array(list(shape.values()))
    rig = json.loads((folder / Path(RIG).name).read_text(encoding="utf-8"))
    pull = json.loads((folder / Path(WEIGHTS).name).read_text(encoding="utf-8"))["weights"]

    def joint(bone: str, end: str):
        return points[rig["joints"][rig["bones"][f"{bone}.R"][end]]].mean(axis=0)

    weights = np.zeros((len(points), len(BONES)))
    for column, bones in enumerate(BONES.values()):
        for bone in bones:
            at, share = zip(*pull[f"{bone}.R"], strict=True)
            np.add.at(weights[:, column], list(at), share)
    quads = np.array(faces)
    quads = quads[(weights.sum(axis=1)[quads] > 0.6).all(axis=1)]
    kept, quads = np.unique(quads, return_inverse=True)
    quads = quads.reshape(-1, 4)
    chain = [[joint(f"finger{i}-{k}", "head") for k in (1, 2, 3)] for i in range(1, 6)]
    joints = np.array([[*row, joint(f"finger{i}-3", "tail")] for i, row in enumerate(chain, 1)])
    wrist = joint("wrist", "head")
    turn = hand_frame(wrist, joints[1, 0], joints[2, 0], joints[4, 0])
    values, quads = smooth(np.hstack([points[kept], weights[kept]]), quads, 3)
    pulls = values[:, 3:] / values[:, 3:].sum(axis=1, keepdims=True)

    elbow, shoulder = joint("lowerarm01", "head"), joint("upperarm01", "head")
    bones = [(shoulder, elbow), (elbow, wrist), (wrist, joints[2, 0])]
    bones += [(row[k], row[k + 1]) for row in joints for k in range(3)]
    values[:, :3] = thicken(values[:, :3], pulls, bones, muscle)
    for column, (count, deep) in enumerate(CORDS):
        ridges = cords(values[:, :3], pulls[:, column], bones[column], count, deep * muscle)
        values[:, :3] = ridges

    def placed(at):
        return ((at - wrist) @ turn * DECIMETRES).astype(np.float32)

    return {
        "points": placed(values[:, :3]),
        "faces": np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]).astype(np.uint16),
        "weights": np.round(pulls * 255).astype(np.uint8),
        "fingers": placed(joints),
        "elbow": placed(elbow),
        "shoulder": placed(shoulder),
    }


def main(argv: list[str] | None = None) -> int:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "logs" / "makehuman")
    parser.add_argument("--muscle", type=float, default=1.0, help="0 to about 1.5")
    parser.add_argument("--out", type=Path, default=ROOT / "sprite_bench" / "arm.npz")
    args = parser.parse_args(argv)
    fetch(args.source)
    arm = make_arm(args.source, args.muscle)
    np.savez_compressed(args.out, **arm)
    print(f"{len(arm['points'])} points, {len(arm['faces'])} faces; {args.out}")
    return 0


if __name__ == "__main__":
    # The dashboard starts scripts under the machine's Python, which has no numpy.
    here = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    if here.is_file() and Path(sys.executable).resolve() != here.resolve():
        import subprocess

        sys.exit(subprocess.call([str(here), __file__, *sys.argv[1:]]))
    sys.exit(main())
