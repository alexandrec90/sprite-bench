"""First-person movements as a few key poses, with the frames between them worked out.

A pose names only the joints that differ from how those hands rest, so one movement can serve
several weapons.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.interpolate import PchipInterpolator

from sprite_bench.grasp import rest_pose
from sprite_bench.weapons import Weapon

Pose = dict[str, float]
# How many frames a joint of a free hand is behind its arm. All at once looks like a puppet.
TRAIL = {
    **dict.fromkeys(("pitch", "yaw", "roll", "thumb"), 0.5),
    **dict.fromkeys(("index", "fold", "hook", "spread"), 0.8),
    **{"middle": 1.0, "ring": 1.2, "little": 1.4},
}


@dataclass(frozen=True)
class Step:
    """A pose, reached from the one before over `frames` frames of `hold` milliseconds."""

    pose: Pose
    frames: int = 1
    hold: int = 60


@dataclass(frozen=True)
class Move:
    steps: tuple[Step, ...]
    loop: bool = False


@dataclass(frozen=True)
class Frame:
    pose: Pose
    hold: int
    key: bool = True  # one of the movement's own poses, not one on the way to it


def thinned(frames: list[Frame]) -> list[Frame]:
    """Every pose of the movement, but only every other frame between them, shown for longer.
    Frames painted one by one look better few and distinct, as in the games of the time."""
    out: list[Frame] = []
    skipped = False
    for frame in frames:
        skipped = bool(out) and not frame.key and not skipped
        if skipped:
            out[-1] = replace(out[-1], hold=out[-1].hold + frame.hold)
        else:
            out.append(frame)
    return out


def _curve(times: list[int], values: np.ndarray, loop: bool) -> PchipInterpolator:
    """Through every pose without stopping there, unless the movement turns back or holds
    still. It never goes beyond the poses, so joints stay within their limits."""
    last = times[-1]
    if loop:
        # One frame leads from the last pose back into the first.
        ats = np.concatenate([np.array(times) + turn * (last + 1) for turn in (-1, 0, 1)])
        return PchipInterpolator(ats, np.concatenate([values] * 3))
    held = np.concatenate([values[:1], values, values[-1:]])
    return PchipInterpolator([-1, *times, last + 1], held)


def play(move: Move, weapon: Weapon | None) -> list[Frame]:
    """Every frame, each naming every joint. A wrist trails its arm, and fingers the wrist."""
    rest = rest_pose(weapon)
    # Nothing leads into the first pose, so it is a single frame.
    counts = [1, *(step.frames for step in move.steps[1:])]
    times = [sum(counts[: i + 1]) - 1 for i in range(len(counts))]
    values = np.array([[{**rest, **step.pose}[n] for n in rest] for step in move.steps])
    curve = _curve(times, values, move.loop)
    trail = np.array([TRAIL.get(n.rpartition("_")[0], 0.0) for n in rest])
    holds = [
        step.hold for step, count in zip(move.steps, counts, strict=True) for _ in range(count)
    ]
    frames = []
    for at, hold in enumerate(holds):
        # What trails catches up by the end, or the next movement would start with a jump.
        behind = trail if move.loop else trail * min(1, (times[-1] - at) / 2)
        when = at - behind if move.loop else np.maximum(at - behind, 0)
        pose = {n: float(curve(t)[i]) for i, (n, t) in enumerate(zip(rest, when, strict=True))}
        frames.append(Frame(pose, hold, at in times))
    return frames
