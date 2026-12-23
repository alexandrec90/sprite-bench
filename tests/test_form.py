"""What the dashboard accepts, and that the command line accepts what comes of it."""

from pathlib import Path

import pytest

from sprite_bench import cli
from sprite_bench.form import BadRequest, arguments, options, read_request, stages


@pytest.mark.parametrize("kind", ["animate", "run"])
def test_the_defaults_become_a_command_the_cli_takes(kind):
    (settings,) = read_request({"kind": kind, "subject": "--out of  this\nworld"}, ())
    args = vars(cli.build_parser().parse_args(arguments(settings, Path("runs/x"))))
    assert args["command"] == kind and args["out"] == Path("runs/x")
    assert args["subject"] == "--out of this world"
    for key in settings.keys() - {"kind"}:
        value = list(args[key]) if isinstance(args[key], tuple) else args[key]
        assert value == settings[key], key


def test_variations_differ_only_in_their_seed():
    jobs = read_request({"seed": 7, "copies": 3}, ("a.safetensors", "b.safetensors"))
    assert [j["seed"] for j in jobs] == [7, 8, 9]
    assert {j["checkpoint"] for j in jobs} == {"a.safetensors"}
    assert "checkpoint" not in " ".join(arguments(jobs[0], Path("x")))


def test_chosen_names_come_back_in_their_own_order():
    (job,) = read_request({"animations": ["gib", "walk"]}, ())
    assert job["animations"] == ["walk", "gib"]
    assert stages(job) == ["painting", "wounding", "walk", "gib"]
    assert stages({**job, "painter": "flat"}) == ["painting", "walk", "gib"]
    (job,) = read_request({"kind": "run", "painters": ["flat"]}, ())
    assert stages(job) == ["flat"]


@pytest.mark.parametrize(
    ("body", "said"),
    [
        ([], "object"),
        ({"kind": "check"}, "kind"),
        ({"subject": "  "}, "subject is empty"),
        ({"subject": "x" * 1001}, "longer"),
        ({"template": "../x"}, "template"),
        ({"template": ["humanoid"]}, "template"),
        ({"painter": "import"}, "painter"),
        ({"animations": []}, "at least one"),
        ({"animations": ["fly"]}, "may only hold"),
        ({"height": 5000}, "height"),
        ({"height": 40.5}, "whole"),
        ({"height": True}, "height"),
        ({"control_end": float("nan")}, "control_end"),
        ({"blood": "red"}, "hex"),
        ({"name": "../../x"}, "letters"),
        ({"copies": 99}, "copies"),
        ({"seed": 2**32 - 1, "copies": 2}, "too high"),
        ({"checkpoint": "other"}, "checkpoint"),
    ],
)
def test_a_bad_request_says_what_is_wrong(body, said):
    with pytest.raises(BadRequest, match=said):
        read_request(body, ("a.safetensors",))


def test_the_forms_own_defaults_are_accepted():
    form = options()
    (job,) = read_request({"kind": "animate", **form["defaults"]}, ())
    assert job["animations"] == form["animations"]
    assert "import" not in form["painters"] and "sdxl-sheet" in form["painters"]
