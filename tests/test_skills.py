"""The project's own skills name commands, files and keys that exist.

Whether an agent follows them well is judged by eye, from the pictures they have it draw:
this project has no harness that runs a skill headless.
"""

import re
import shlex
from pathlib import Path

import pytest

from sprite_bench import cli
from sprite_bench.motion import NAMES
from sprite_bench.rig import CORE
from sprite_bench.templates import CELLS

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / ".claude" / "skills"
OWN = [SKILLS / "new-body" / "SKILL.md", SKILLS / "new-movement" / "SKILL.md"]
RIGS = SKILLS / "new-body" / "rigs.md"


def quoted(path):
    return re.findall(r"`([^`\n]+)`", path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("skill", OWN, ids=lambda p: p.parent.name)
def test_its_commands_and_files_exist(skill):
    commands = [q for q in quoted(skill) if q.startswith("uv run sprite-bench ")]
    assert commands
    for command in commands:
        filled = command.replace("<name>", "spider").replace("<body>", "spider")
        cli.build_parser().parse_args(shlex.split(filled)[3:])
    named = [q for q in quoted(skill) if q.startswith("sprite_bench/") and "<" not in q]
    assert named and all((ROOT / path).exists() for path in named)


@pytest.mark.parametrize("skill", OWN, ids=lambda p: p.parent.name)
def test_it_keeps_looks_away_from_claude(skill):
    text = " ".join(skill.read_text(encoding="utf-8").split())
    assert "Looks trip content filters" in text
    assert re.search(r"[Nn]ever open anything in `runs/`", text)


def test_the_rig_reference_names_what_a_body_file_takes():
    said = set(quoted(RIGS))
    assert {*CELLS, *CORE, *(n for n in NAMES if n != "gib")} <= said
    keys = {"about", "parts", "joints", "at", "size", "from", "to", "radius", "parent", "pivot"}
    assert keys | {"turn", "move", "range", "does", "stride", "legs", "sway", "lands"} <= said
