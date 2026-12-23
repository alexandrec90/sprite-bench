"""Listing result folders, those made before `run.json` existed included."""

import json
import os

from sprite_bench import cli
from sprite_bench.library import image_url, read_library, read_model, write_record


def test_real_runs_are_listed_with_what_was_asked_for(tmp_path):
    runs = tmp_path / "runs"
    common = ["--subject", "a <b>toad</b>", "--height", "24", "--out"]
    animate = ["animate", "--painter", "flat", "--animations", "pain", *common]
    assert cli.main([*animate, str(runs / "toad")]) == 0
    compare = ["run", "--painters", "flat", "--corrections", "raw,align", *common]
    assert cli.main([*compare, str(runs / "both")]) == 0
    assert cli.main(["guide", "--subject", "shape", "--out", str(runs / "guide")]) == 0
    models = {m["id"]: m for m in read_library(runs)}
    assert {k: m["kind"] for k, m in models.items()} == {
        "toad": "animate",
        "both": "run",
        "guide": "guide",
    }
    toad = models["toad"]
    assert toad["title"] == "a <b>toad</b>" and toad["sprites"] == 8
    assert toad["settings"]["kind"] == "animate" and toad["settings"]["animations"] == ["pain"]
    assert toad["cover"].startswith("/runs/toad/pain.gif?v=") and len(toad["painted"]) == 2
    assert [r["correction"] for r in models["both"]["results"]] == ["raw", "align"]
    assert "/turntable.gif?v=" in models["both"]["cover"]
    assert models["guide"]["cover"].startswith("/runs/guide/guide.png")


def test_the_newest_comes_first_and_the_rest_is_left_out(tmp_path):
    for age, name in enumerate(["new", "old"]):
        (tmp_path / name).mkdir()
        (tmp_path / name / "guide.png").write_bytes(b"x")
        os.utime(tmp_path / name / "guide.png", (1000 - age, 1000 - age))
    (tmp_path / "empty").mkdir()
    (tmp_path / "loose.png").write_bytes(b"x")
    assert [m["id"] for m in read_library(tmp_path)] == ["new", "old"]
    assert read_library(tmp_path / "none") == []


def test_an_old_comparison_is_named_by_its_page(tmp_path):
    folder = tmp_path / "first"
    folder.mkdir()
    rows = [{"painter": "flat", "status": "skipped", "note": "why", "folder": ""}, "junk"]
    (folder / "results.json").write_text(json.dumps(rows))
    (folder / "index.html").write_text("<h1>imp &amp; co</h1>")
    model = read_model(tmp_path, folder)
    assert model is not None and model["title"] == "imp & co"
    assert model["results"][0]["note"] == "why" and model["cover"] == ""


def test_the_cover_is_the_best_painted_result(tmp_path):
    rows = []
    for painter, mismatch in (("flat", 1), ("sdxl-sheet", 9), ("sdxl-views", 5)):
        (tmp_path / "r" / painter).mkdir(parents=True)
        (tmp_path / "r" / painter / "turntable.gif").write_bytes(b"x")
        rows.append({"painter": painter, "folder": painter, "disagreement": mismatch})
    (tmp_path / "r" / "results.json").write_text(json.dumps(rows))
    model = read_model(tmp_path, tmp_path / "r")
    assert model is not None and "sdxl-views" in model["cover"]


def test_a_broken_record_costs_only_the_settings(tmp_path):
    write_record(tmp_path / "a b", {"subject": "x"})
    (tmp_path / "a b" / "guide.png").write_bytes(b"x")
    (tmp_path / "a b" / "run.json").write_text("{")
    model = read_model(tmp_path, tmp_path / "a b")
    assert model is not None and model["title"] == "a b" and model["settings"] == {}
    assert image_url(tmp_path, tmp_path / "a b" / "guide.png").startswith("/runs/a%20b/guide.png?v")
    assert image_url(tmp_path, tmp_path / "gone.png") == ""
