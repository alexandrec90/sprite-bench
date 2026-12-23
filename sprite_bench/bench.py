"""Run painters x corrections over one set of guides and lay the results side by side."""

import contextlib
import html
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

from sprite_bench.comfy import Comfy, ComfyError, running
from sprite_bench.correct import align, bleed, disagreement, share_paint, to_image
from sprite_bench.cutout import cut_out
from sprite_bench.finish import export, share_palette, shrink
from sprite_bench.guides import View, depth_image, join, render_all, shaded_image
from sprite_bench.painters import PAINTERS, Brief, MissingInput, chat_prompt, repaint
from sprite_bench.templates import TEMPLATES, build_limbs, to_ellipsoids

CORRECTIONS = {
    "raw": "background removed, nothing else",
    "align": "scaled and shifted onto the guide",
    "project": "aligned, then front, side and back paint copied into every angle",
    "project-inpaint": "the same, with SDXL repainting what those three cannot see",
}


@dataclass(frozen=True)
class Options:
    template: str = "humanoid"
    pose: str = "stand"
    painters: tuple[str, ...] = tuple(PAINTERS)
    corrections: tuple[str, ...] = tuple(CORRECTIONS)
    authority: tuple[int, ...] = (0, 90, 180)
    height: int = 64
    colors: int = 32
    name: str = "MONS"


@dataclass
class Result:
    painter: str
    correction: str = ""
    status: str = "ok"  # ok, skipped, failed
    note: str = ""
    seconds: float = 0.0
    disagreement: float | None = None
    folder: str = ""


@dataclass
class Session:
    options: Options
    brief: Brief
    folder: Path
    views: list[View]
    comfy: Comfy | None = None
    results: list[Result] = field(default_factory=list)


def make_views(template: str, pose: str) -> list[View]:
    if template not in TEMPLATES:
        raise ValueError(f"no template {template!r}; there are {sorted(TEMPLATES)}")
    chosen = TEMPLATES[template]
    return render_all(to_ellipsoids(build_limbs(chosen, pose)), chosen.cell)


def write_guides(views: list[View], subject: str, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    join([shaded_image(v) for v in views]).save(folder / "guide.png")
    join([depth_image(v) for v in views]).save(folder / "depth.png")
    (folder / "chat-prompt.txt").write_text(chat_prompt(subject), encoding="utf-8")


def correct(session: Session, frames: list[np.ndarray], correction: str) -> list[np.ndarray]:
    views = session.views
    if correction == "raw":
        return frames
    frames = [align(f, v.mask) for f, v in zip(frames, views, strict=True)]
    if correction == "align":
        return frames
    frames, holes = share_paint(views, frames, session.options.authority)
    if correction == "project":
        return frames
    if session.comfy is None:
        raise ComfyError("this correction needs ComfyUI")
    if not any(h.any() for h in holes):
        return frames
    holes = [ndimage.binary_dilation(h, iterations=5) for h in holes]
    painted = repaint(views, [bleed(f) for f in frames], holes, session.brief, session.comfy)
    out = []
    for frame, new, hole in zip(frames, painted, holes, strict=True):
        # Only fill inside the figure: the repaint also covers bits of background.
        inside = hole & (frame[..., 3] > 0.5)
        merged = frame.copy()
        merged[inside, :3] = new[inside, :3]
        out.append(merged)
    return out


def finish(session: Session, frames: list[np.ndarray], folder: Path) -> None:
    camera = session.views[0].camera
    tall = max(np.ptp(np.flatnonzero(v.mask.any(axis=1))) + 1 for v in session.views)
    factor = session.options.height / tall
    small = share_palette([shrink(f, factor) for f in frames], session.options.colors)
    export(small, folder, session.options.name, round(camera.ground * factor))
    to_image(np.concatenate(frames, axis=1)).save(folder / "large.png")


def run_painter(session: Session, name: str) -> None:
    started = time.monotonic()
    folder = session.folder / name
    folder.mkdir(parents=True, exist_ok=True)
    try:
        painted = PAINTERS[name].paint(session.views, session.brief, session.comfy)
        to_image(np.concatenate(painted, axis=1)).save(folder / "painted.png")
        clean = [cut_out(f, v.mask) for f, v in zip(painted, session.views, strict=True)]
    except MissingInput as gap:
        session.results.append(Result(name, status="skipped", note=str(gap)))
        return
    except (ComfyError, ValueError, OSError) as error:
        session.results.append(Result(name, status="failed", note=str(error)))
        return
    paint_time = time.monotonic() - started
    for correction in session.options.corrections:
        started = time.monotonic()
        result = Result(name, correction, folder=f"{name}/{correction}")
        try:
            frames = correct(session, clean, correction)
            finish(session, frames, session.folder / result.folder)
            result.disagreement = round(disagreement(session.views, frames), 1)
        except (ComfyError, ValueError, OSError) as error:
            result.status, result.note = "failed", str(error)
        result.seconds = round(paint_time + time.monotonic() - started, 1)
        session.results.append(result)


def run_bench(options: Options, brief: Brief, folder: Path, comfy: Comfy | None) -> list[Result]:
    views = make_views(options.template, options.pose)
    write_guides(views, brief.subject, folder)
    session = Session(options, brief, folder, views)
    needs = "project-inpaint" in options.corrections or any(
        PAINTERS[p].uses_comfy for p in options.painters
    )
    with contextlib.ExitStack() as stack:
        if needs and comfy is not None:
            session.comfy = stack.enter_context(running(comfy, Path("logs/comfyui.log")))
        for name in options.painters:
            print(f"{name} ...", flush=True)
            run_painter(session, name)
            write_report(session)
    return session.results


def _card(result: Result) -> str:
    title = html.escape(result.correction or result.painter)
    if result.status != "ok":
        return f'<div class="card"><h3>{title}</h3><p>{result.status}: {html.escape(result.note)}</p></div>'
    base = html.escape(result.folder)
    return (
        f'<div class="card"><h3>{title}</h3><p>{html.escape(CORRECTIONS[result.correction])}</p>'
        f'<div class="row"><img class="px" src="{base}/turntable.gif" alt="turning sprite">'
        f'<a href="{base}/large.png"><img class="px strip" src="{base}/strip.png" alt="five angles"></a></div>'
        f"<p>Colour mismatch between angles: <b>{result.disagreement}</b> (lower is better), "
        f"{result.seconds} s</p></div>"
    )


def write_report(session: Session) -> Path:
    rows = [vars(r) for r in session.results]
    (session.folder / "results.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    parts = []
    for name in dict.fromkeys(r.painter for r in session.results):
        mine = [r for r in session.results if r.painter == name]
        painted = (
            f'<img class="wide" src="{name}/painted.png" alt="painter output">'
            if (session.folder / name / "painted.png").exists()
            else ""
        )
        cards = "".join(_card(r) for r in mine)
        about = html.escape(PAINTERS[name].about)
        parts.append(f"<h2>{name}</h2><p>{about}</p>{painted}<div class=grid>{cards}</div>")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Sprite bench</title><style>
body {{ font: 15px/1.5 system-ui; background: #1d1d22; color: #e6e6ea; margin: 24px; }}
h2 {{ margin-top: 48px; }} h3 {{ margin: 0; }} p {{ margin: 4px 0 10px; color: #b4b4bd; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap: 16px; }}
.card {{ background: #2a2a31; padding: 14px; border-radius: 6px; margin-top: 12px; }}
.row {{ display: flex; gap: 12px; align-items: center; background: #3a3a42; }}
.px {{ image-rendering: pixelated; height: 230px; }} .strip {{ max-width: 100%; }}
.wide {{ max-width: 100%; max-height: 420px; }}
</style></head><body>
<h1>{html.escape(session.brief.subject)}</h1>
<p>{session.options.template}, {session.options.pose}, {session.options.height} px tall,
{session.options.colors} colours, seed {session.brief.seed}. Click a strip for full size.</p>
<img class="wide" src="guide.png" alt="guide">
{"".join(parts)}
</body></html>
"""
    out = session.folder / "index.html"
    out.write_text(page, encoding="utf-8")
    return out
