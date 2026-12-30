"""Words to movement, with Claude replaced by a stub but for the one `local` test."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from sprite_bench import choreographer, cli
from sprite_bench.choreographer import (
    NoAnswer,
    answer_shape,
    ask_claude,
    compose,
    instructions,
    read_reply,
    within_limits,
)
from sprite_bench.joints import joints_of, read_gesture
from sprite_bench.library import read_model
from sprite_bench.templates import TEMPLATES

LOGS = Path(__file__).resolve().parents[1] / "logs"
ANSWER = {
    "loop": True,
    "keys": [
        {"hold": 5, "pose": {"arm_r": 500, "nod": 10}},
        {"hold": 100, "lift": 3, "pose": {}},
    ],
}


def printed(answer, **more):
    return json.dumps({"is_error": False, "result": "", "structured_output": answer, **more})


@pytest.fixture
def claude(monkeypatch):
    """Stands in for the command; `calls` are the runs, `out` what it prints."""
    stub = SimpleNamespace(calls=[], out=printed(ANSWER))

    def run(command, **options):
        stub.calls.append((command, options))
        return SimpleNamespace(stdout=stub.out, stderr="")

    monkeypatch.setattr(choreographer.shutil, "which", lambda name: name)
    monkeypatch.setattr(choreographer.subprocess, "run", run)
    return stub


@pytest.mark.parametrize("kind", sorted({t.kind for t in TEMPLATES.values()}))
def test_claude_is_told_every_joint_and_may_name_no_other(kind):
    pose = answer_shape(kind)["properties"]["keys"]["items"]["properties"]["pose"]
    assert set(pose["properties"]) == set(joints_of(kind)) and not pose["additionalProperties"]
    told = instructions(kind)
    assert all(f"- {joint}: " in told for joint in joints_of(kind))
    assert '"keys"' in told  # an example


def test_bold_numbers_are_brought_back_within_the_limits():
    data = within_limits(ANSWER, "biped")
    assert data["keys"][0] == {"hold": 40, "pose": {"arm_r": 180, "nod": 10}}
    assert data["keys"][1]["lift"] == 0.6
    read_gesture(data, "biped")


def test_the_words_go_in_apart_from_the_options(claude):
    data = compose("--model evil", "biped")
    assert data["prompt"] == "--model evil" and data["loop"]
    ((command, options),) = claude.calls
    assert options["input"] == "--model evil" and "--model evil" not in command
    assert command[command.index("--tools") + 1] == ""


@pytest.mark.parametrize(
    "answer",
    [
        {},
        {"keys": []},
        {"keys": ["x"]},
        {"keys": [{"hold": 100}]},
        {"keys": [{"pose": {"tail": 1}}]},
    ],
)
def test_an_unusable_answer_is_refused(claude, answer):
    claude.out = printed(answer)
    with pytest.raises(NoAnswer, match="cannot be used"):
        compose("waves", "biped")


def test_what_claude_says_instead_of_an_answer_is_passed_on():
    with pytest.raises(NoAnswer, match="please log in"):
        read_reply("", "please log in")
    with pytest.raises(NoAnswer, match="limit reached"):
        read_reply(printed(ANSWER, is_error=True, result="limit reached"))
    with pytest.raises(NoAnswer, match="no movement"):
        read_reply(printed(None))


def test_claude_missing_or_silent(claude, monkeypatch):
    def slow(command, **options):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(choreographer.subprocess, "run", slow)
    with pytest.raises(NoAnswer, match="did not answer"):
        ask_claude("", "", {})
    monkeypatch.setattr(choreographer.shutil, "which", lambda name: None)
    with pytest.raises(NoAnswer, match="not installed"):
        ask_claude("", "", {})


def test_the_motion_command_saves_and_previews(claude, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    command = ["motion", "--subject", "salutes", "--template", "brute", "--height", "24"]
    out = tmp_path / "runs" / "one"
    assert cli.main([*command, "--save-as", "salute", "--out", str(out)]) == 0
    assert (tmp_path / "runs/motions/biped/salute.json").is_file()
    said = capsys.readouterr().out
    assert "writing ..." in said and "salute ..." in said
    model = read_model(tmp_path / "runs", out)
    assert model is not None and model["kind"] == "motion" and not model["reusable"]
    assert [a["name"] for a in model["animations"]] == ["salute"]
    # Any creature with that body can now be asked to do it.
    animate = ["animate", "--painter", "flat", "--height", "24", "--animations", "salute"]
    assert cli.main([*animate, "--out", str(tmp_path / "runs" / "two")]) == 0
    assert "16 sprites" in capsys.readouterr().out


def test_claude_never_learns_what_a_creature_looks_like(claude, tmp_path, monkeypatch):
    """The owner's rule: looks can trip a content filter, so only the movement is sent."""
    monkeypatch.chdir(tmp_path)
    looks = ["--subject", "a naked demon", "--wounds", "flayed open", "--painter", "flat"]
    small = ["--height", "24"]
    first = ["animate", *looks, *small, "--animations", "pain", "--out", "runs/demon"]
    assert cli.main(first) == 0
    assert claude.calls == []  # painting asks nothing of it
    command = ["motion", "--subject", "waves", "--save-as", "hello", "--template", "brute"]
    assert cli.main([*command, *small, "--out", "runs/hello"]) == 0
    again = ["animate", "--source", "runs/demon", "--animations", "hello", *small]
    assert cli.main([*again, "--out", "runs/both"]) == 0
    ((sent, options),) = claude.calls
    assert options["input"] == "waves"
    assert sent[sent.index("--system-prompt") + 1] == instructions("biped")
    everything = " ".join([*sent, options["input"]]).lower()
    assert not [w for w in ("demon", "naked", "flayed", "blood", "wound") if w in everything]


def test_a_taken_name_is_refused_before_claude_is_asked(claude, capsys):
    assert cli.main(["motion", "--subject", "x", "--save-as", "walk"]) == 1
    assert "already exists" in capsys.readouterr().err and claude.calls == []


@pytest.mark.local
def test_claude_really_writes_a_movement(tmp_path, monkeypatch):
    """Needs the signed-in `claude` of this PC. Leaves its frames in `logs/`."""
    monkeypatch.chdir(tmp_path)
    words = "salutes sharply with the right hand, holds it, then lowers the arm"
    out = tmp_path / "runs" / "one"
    command = ["motion", "--subject", words, "--save-as", "salute", "--out", str(out)]
    assert cli.main(command) == 0
    LOGS.mkdir(exist_ok=True)
    (LOGS / "motion-salute.png").write_bytes((out / "salute-frames.png").read_bytes())
    saved = (tmp_path / "runs/motions/biped/salute.json").read_text(encoding="utf-8")
    (LOGS / "motion-salute.json").write_text(saved, encoding="utf-8")
    poses = [key["pose"] for key in json.loads(saved)["keys"]]
    assert max(max(p.get("arm_r", 0), p.get("arm_spread_r", 0)) for p in poses) > 40
