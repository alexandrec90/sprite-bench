"""What the dashboard may ask for: check a request, then say it as `sprite-bench` arguments."""

import re
from collections.abc import Collection, Mapping
from pathlib import Path

from sprite_bench.animate import WOUNDS
from sprite_bench.bench import CORRECTIONS
from sprite_bench.comfy import CHECKPOINT
from sprite_bench.gestures import check_name
from sprite_bench.motion import NAMES
from sprite_bench.painters import DEFAULT_SUBJECT, PAINTERS
from sprite_bench.templates import TEMPLATES

MAX_TEXT = 1000
MAX_COPIES = 8
MAX_SEED = 2**32 - 1

# Painters that work from words alone; the page has no way to hand over an image.
WORD_PAINTERS = tuple(name for name, p in PAINTERS.items() if not p.needs_image)

# name: (whole number, lowest, highest, default)
NUMBERS: dict[str, tuple[bool, float, float, float]] = {
    "height": (True, 16, 256, 96),
    "colors": (True, 2, 256, 48),
    "seed": (True, 0, MAX_SEED, 1),
    "steps": (True, 1, 100, 28),
    "control_strength": (False, 0, 1.5, 0.6),
    "control_end": (False, 0, 1, 0.6),
}
ANIMATE_NUMBERS: dict[str, tuple[bool, float, float, float]] = {
    "wound_strength": (False, 0, 1, 0.55),
}


class BadRequest(ValueError):
    """The request asks for something that cannot be queued; the message says what."""


def _text(body: dict, key: str, default: str) -> str:
    value = body.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise BadRequest(f"{key} is empty")
    if len(value) > MAX_TEXT:
        raise BadRequest(f"{key} is longer than {MAX_TEXT} characters")
    return " ".join(value.split())


def _match(body: dict, key: str, default: str, pattern: str, wanted: str) -> str:
    value = _text(body, key, default)
    if not re.fullmatch(pattern, value):
        raise BadRequest(f"{key} must be {wanted}")
    return value


def _choice(body: dict, key: str, known: tuple[str, ...], default: str) -> str:
    value = body.get(key, default)
    if value not in known:
        raise BadRequest(f"{key} must be one of {', '.join(known)}")
    return value


def _choices(body: dict, key: str, known: tuple[str, ...], default: tuple[str, ...]) -> list[str]:
    value = body.get(key, list(default))
    if not isinstance(value, list) or not value:
        raise BadRequest(f"choose at least one of {key}")
    if any(v not in known for v in value):
        raise BadRequest(f"{key} may only hold {', '.join(known)}")
    return [name for name in known if name in value]


def _number(body: dict, key: str, rule: tuple[bool, float, float, float]) -> float:
    whole, low, high, default = rule
    value = body.get(key, default)
    # `not low <= value` rather than `value < low`, so that NaN is refused too.
    if isinstance(value, bool) or not isinstance(value, int | float) or not low <= value <= high:
        raise BadRequest(f"{key} must be a number from {low} to {high}")
    if whole and value != int(value):
        raise BadRequest(f"{key} must be a whole number")
    return int(value) if whole else float(value)


def _read_motion(body: dict) -> dict:
    """A new movement from words: no image is painted, so few settings apply."""
    name = _text(body, "save_as", "")
    try:
        check_name(name)
    except ValueError as error:
        raise BadRequest(str(error)) from error
    return {
        "kind": "motion",
        "subject": _text(body, "subject", ""),
        "template": _choice(body, "template", tuple(sorted(TEMPLATES)), "humanoid"),
        "save_as": name,
        "height": _number(body, "height", NUMBERS["height"]),
    }


def read_request(
    body: object,
    checkpoints: tuple[str, ...],
    motions: Mapping[str, Collection[str]] | None = None,
    sources: Collection[str] = (),
) -> list[dict]:
    """The jobs a request asks for: one, or several that differ only in their seed.

    `motions` are the custom movements by template, `sources` the results whose painting may
    be used again."""
    if not isinstance(body, dict):
        raise BadRequest("expected an object")
    kind = _choice(body, "kind", ("animate", "run", "motion"), "animate")
    if kind == "motion":
        return [_read_motion(body)]
    settings: dict = {
        "kind": kind,
        "subject": _text(body, "subject", DEFAULT_SUBJECT),
        "template": _choice(body, "template", tuple(sorted(TEMPLATES)), "humanoid"),
    }
    numbers = NUMBERS
    if kind == "animate":
        settings["painter"] = _choice(body, "painter", WORD_PAINTERS, "sdxl-sheet")
        custom = (motions or {}).get(settings["template"], ())
        settings["animations"] = _choices(body, "animations", (*NAMES, *custom), NAMES)
        if body.get("source"):
            settings["source"] = _choice(body, "source", tuple(sources), "")
        settings["wounds"] = _text(body, "wounds", WOUNDS)
        settings["blood"] = _match(body, "blood", "960808", "[0-9a-fA-F]{6}", "six hex digits")
        # It starts every file name, so nothing that could leave the folder.
        settings["name"] = _match(
            body, "name", "MONS", "[A-Za-z0-9]{1,8}", "1 to 8 letters or digits"
        )
        numbers = {**NUMBERS, **ANIMATE_NUMBERS}
    else:
        settings["painters"] = _choices(body, "painters", WORD_PAINTERS, WORD_PAINTERS)
        settings["corrections"] = _choices(
            body, "corrections", tuple(CORRECTIONS), tuple(CORRECTIONS)
        )
    settings.update({key: _number(body, key, rule) for key, rule in numbers.items()})
    if checkpoints:
        default = CHECKPOINT if CHECKPOINT in checkpoints else checkpoints[0]
        settings["checkpoint"] = _choice(body, "checkpoint", checkpoints, default)
    copies = int(_number(body, "copies", (True, 1, MAX_COPIES, 1)))
    if "source" in settings:  # nothing is painted, so every variation would be the same
        copies = 1
    if settings["seed"] + copies - 1 > MAX_SEED:
        raise BadRequest("seed is too high for that many variations")
    return [{**settings, "seed": settings["seed"] + i} for i in range(copies)]


def arguments(settings: dict, folder: Path) -> list[str]:
    """`sprite-bench` arguments. `--key=value` keeps text that starts with a dash a value."""
    args = [settings["kind"], f"--out={folder}"]
    for key, value in settings.items():
        if key in ("kind", "checkpoint"):  # the checkpoint travels in the environment
            continue
        if key == "source":  # results lie side by side
            value = folder.parent / value
        text = ",".join(value) if isinstance(value, list) else str(value)
        args.append(f"--{key.replace('_', '-')}={text}")
    return args


def stages(settings: dict) -> list[str]:
    """The stages the command announces, one `name ...` line each, in order."""
    if settings["kind"] == "run":
        return list(settings["painters"])
    if settings["kind"] == "motion":
        return ["writing", "painting", settings["save_as"]]
    if "source" in settings:
        return list(settings["animations"])
    wounding = ["wounding"] if PAINTERS[settings["painter"]].uses_comfy else []
    return ["painting", *wounding, *settings["animations"]]


def options(motions: Mapping[str, Collection[str]] | None = None) -> dict:
    """Everything the page needs to draw its form."""
    numbers = {**NUMBERS, **ANIMATE_NUMBERS}
    return {
        "templates": sorted(TEMPLATES),
        "painters": list(WORD_PAINTERS),
        "animations": list(NAMES),
        "motions": {name: list(known) for name, known in (motions or {}).items()},
        "corrections": list(CORRECTIONS),
        "copies": MAX_COPIES,
        "limits": {key: [low, high] for key, (_, low, high, _) in numbers.items()},
        "defaults": {
            "subject": DEFAULT_SUBJECT,
            "template": "humanoid",
            "painter": "sdxl-sheet",
            "wounds": WOUNDS,
            "blood": "960808",
            "name": "MONS",
            **{key: default for key, (_, _, _, default) in numbers.items()},
        },
    }
