"""The CI end-to-end tier's first test, so the PR Gate's `E2E` job has something to run.

Marked `ci_e2e`: `addopts` deselects it everywhere but `scripts/e2e.py --ci`, which the
`E2E` job runs on the default branch. Add this project's end-to-end tests a hosted runner
can run beside it -- the ones needing a service container, Docker, a headless browser --
and keep `local` for what only this PC has.
"""

import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _pinned_python() -> str:
    manifest = tomllib.loads((REPO_ROOT / ".devkit.toml").read_text(encoding="utf-8"))
    return manifest["python"]["version"]


@pytest.mark.ci_e2e
def test_the_gate_runs_the_python_devkit_toml_pins():
    """The workflow passes its own `python-version` literal to every job, beside the pin in
    `.devkit.toml`; this is what fails when one is bumped and the other is not."""
    pinned = _pinned_python()
    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    assert running == pinned, f"the gate runs Python {running}; .devkit.toml pins {pinned}"


def test_every_python_version_literal_in_ci_is_the_devkit_toml_pin():
    """The test above sees only the job it runs in; this reads every job's literal, and the
    setup action's default, in the fast suite, so a half-moved pin fails before CI."""
    literal = re.compile(r'^\s*(?:python-version|default): "(\d+\.\d+[\d.]*)"', re.MULTILINE)
    files = [
        *(REPO_ROOT / ".github" / "workflows").glob("*.yml"),
        REPO_ROOT / ".github" / "actions" / "setup-python-env" / "action.yml",
    ]
    found = {p.name: set(literal.findall(p.read_text(encoding="utf-8"))) for p in files}
    pins = {name: versions for name, versions in found.items() if versions}
    assert {"pr-gate.yml", "nightly.yml", "action.yml"} <= set(pins)
    pinned = _pinned_python()
    stale = {name: versions for name, versions in pins.items() if versions != {pinned}}
    assert not stale, f".devkit.toml pins Python {pinned}; these differ: {stale}"
