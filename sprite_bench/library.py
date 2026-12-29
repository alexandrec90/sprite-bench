"""List what the `runs/` folder holds: animated creatures, comparisons and guides."""

import html
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from sprite_bench.motion import NAMES
from sprite_bench.templates import TEMPLATES

RECORD = "run.json"


def write_record(folder: Path, settings: dict) -> None:
    """Keep what was asked for beside the result, so it can be shown and asked for again."""
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(settings, indent=2, default=str) + "\n"
    (folder / RECORD).write_text(text, encoding="utf-8")


def _json(path: Path, kind: type) -> object:
    """The file's content, or an empty `kind` when it is missing, broken or another type."""
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return kind()
    return found if isinstance(found, kind) else kind()


def read_record(folder: Path) -> dict:
    """What was asked for, or nothing for a result made before records were kept."""
    found = _json(folder / RECORD, dict)
    return found if isinstance(found, dict) else {}


def image_url(runs: Path, path: Path) -> str:
    """Where the dashboard serves the file, or "" without one. `v` changes when it does."""
    if not path.is_file():
        return ""
    version = path.stat().st_mtime_ns // 1_000_000
    return f"/runs/{quote(path.relative_to(runs).as_posix())}?v={version}"


def _heading(folder: Path) -> str:
    """The subject of a comparison made before `run.json` existed: its page's heading."""
    try:
        page = (folder / "index.html").read_text(encoding="utf-8")
    except OSError:
        return ""
    found = re.search(r"<h1>(.*?)</h1>", page, re.DOTALL)
    return html.unescape(found[1]).strip() if found else ""


def _made(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds")


def _animated(runs: Path, folder: Path, names: list[str]) -> dict:
    return {
        "kind": "animate",
        "made": _made(folder / f"{names[0]}.gif"),
        "cover": image_url(runs, folder / f"{names[0]}.gif"),
        "animations": [
            {
                "name": name,
                "gif": image_url(runs, folder / f"{name}.gif"),
                "frames": image_url(runs, folder / f"{name}-frames.png"),
            }
            for name in names
        ],
        "painted": [
            url
            for file in ("whole.png", "torn.png", "arm.png", "weapon.png")
            if (url := image_url(runs, folder / file))
        ],
        "sprites": len(list((folder / "sprites").glob("*.png"))),
    }


def _result(runs: Path, folder: Path, row: dict) -> dict:
    place = folder / str(row.get("folder") or "missing")
    return {
        **{k: row.get(k) for k in ("painter", "correction", "status", "note", "disagreement")},
        "gif": image_url(runs, place / "turntable.gif"),
        "large": image_url(runs, place / "large.png"),
    }


def _best(results: list[dict]) -> str:
    """The turntable whose angles agree best; the no-AI painter only when nothing else ran."""
    shown = [r for r in results if r["gif"]]
    if not shown:
        return ""

    def rank(r: dict) -> tuple[bool, float]:
        mismatch = r["disagreement"]
        return r["painter"] == "flat", float("inf") if mismatch is None else mismatch

    return min(shown, key=rank)["gif"]


def _compared(runs: Path, folder: Path, rows: list) -> dict:
    results = [_result(runs, folder, row) for row in rows if isinstance(row, dict)]
    return {
        "kind": "run",
        "made": _made(folder / "results.json"),
        "cover": _best(results) or image_url(runs, folder / "guide.png"),
        "results": results,
    }


def _animation_names(folder: Path) -> list[str]:
    """The built-in animations it has in their usual order, then the custom ones."""
    found = {path.stem for path in folder.glob("*.gif")}
    return [n for n in NAMES if n in found] + sorted(found.difference(NAMES))


def _label(kind: str, painted: int, settings: dict) -> dict:
    """Whether it is only the preview of a movement, and whether its painting can be reused."""
    if kind != "animate":
        return {"kind": kind, "reusable": False}
    if settings.get("kind") == "hands":
        return {"kind": "hands", "reusable": False}
    preview = settings.get("kind") == "motion"
    known = settings.get("template") in TEMPLATES
    return {
        "kind": "motion" if preview else "animate",
        "reusable": painted == 2 and known and not preview,
    }


def read_model(runs: Path, folder: Path) -> dict | None:
    """One result folder as the page shows it, or None when there is nothing to see yet."""
    names = _animation_names(folder)
    rows = _json(folder / "results.json", list)
    guide = image_url(runs, folder / "guide.png")
    if names:
        model = _animated(runs, folder, names)
    elif isinstance(rows, list) and rows:
        model = _compared(runs, folder, rows)
    elif guide:
        model = {"kind": "guide", "made": _made(folder / "guide.png"), "cover": guide}
    else:
        return None
    settings = read_record(folder)
    subject = settings.get("subject")
    title = subject or (_heading(folder) if model["kind"] == "run" else "") or folder.name
    return {
        **model,
        **_label(model["kind"], len(model.get("painted", ())), settings),
        "id": folder.name,
        "title": str(title),
        "settings": settings,
        "folder": str(folder.resolve()),
        "page": image_url(runs, folder / "index.html"),
    }


def read_library(runs: Path) -> list[dict]:
    """Every model, newest first. A folder that vanishes while being read is left out."""
    models = []
    for folder in sorted(runs.iterdir()) if runs.is_dir() else []:
        try:
            model = read_model(runs, folder) if folder.is_dir() else None
        except FileNotFoundError:
            continue
        if model is not None:
            models.append(model)
    return sorted(models, key=lambda m: m["made"], reverse=True)
