"""Painters, the comparison run and the command line, with SDXL replaced by a stub."""

import argparse
import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from sprite_bench import bench, cli, painters
from sprite_bench.bench import (
    CORRECTIONS,
    Options,
    Result,
    Session,
    correct,
    finish,
    make_views,
    run_bench,
    run_painter,
    write_guides,
    write_report,
)
from sprite_bench.comfy import ComfyError, Settings, build_workflow
from sprite_bench.painters import (
    PAINTERS,
    Brief,
    MissingInput,
    chat_prompt,
    on_grey,
    paint_flat,
    paint_import,
    paint_import_refined,
    paint_sheet,
    paint_sheet_reference,
    paint_views,
    paint_views_reference,
    repaint,
    sheet_prompt,
    square,
    view_prompt,
)


class StubComfy:
    """Answers every job with a brown figure wherever the depth guide has one."""

    def __init__(self):
        self.settings = Settings()
        self.images = {}
        self.jobs = []

    def is_up(self):
        return True

    def put_image(self, image):
        name = f"{len(self.images)}.png"
        self.images[name] = image
        return name

    def run(self, job):
        build_workflow(job)
        self.jobs.append(job)
        depth = np.asarray(self.images[job.guide])[..., 0]
        out = np.full((*depth.shape, 3), 220, np.uint8)
        out[depth > 0] = [120, 70, 40]
        return Image.fromarray(out)


@pytest.fixture(scope="module")
def views():
    # Half-size cells: these tests check wiring, and every step's cost follows the pixels.
    small = replace(bench.TEMPLATES["humanoid"], cell=(160, 320))
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(bench.TEMPLATES, "humanoid", small)
        return make_views("humanoid", "stand")


@pytest.fixture
def concept(tmp_path):
    path = tmp_path / "concept.png"
    Image.new("RGB", (40, 80), "brown").save(path)
    return path


@pytest.fixture
def sheet(tmp_path, views):
    path = tmp_path / "sheet.png"
    frames = paint_flat(views, Brief("x"), None)
    Image.fromarray((np.concatenate(frames, axis=1) * 255).astype(np.uint8)).save(path)
    return path


def test_make_views_rejects_unknown_templates():
    with pytest.raises(ValueError, match="humanoid"):
        make_views("teapot", "stand")


def test_prompts_carry_the_subject():
    for text in (sheet_prompt("a newt"), view_prompt("a newt", 90), chat_prompt("a newt")):
        assert "a newt" in text


def test_negative_prompt_leaves_subject_matter_to_the_user():
    for word in ("nudity", "gore", "blood"):
        assert word not in painters.NEGATIVE


def test_square_pads_and_on_grey_flattens():
    assert square(Image.new("RGB", (10, 30), "red")).size == (30, 30)
    assert on_grey(np.zeros((4, 6, 4))).getpixel((0, 0)) == (225, 225, 225)


def test_every_painter_returns_guide_sized_frames(views, concept, sheet):
    brief = Brief("a newt", reference=concept, imports=(sheet,))
    for name, painter in PAINTERS.items():
        made = painter.paint(views, brief, StubComfy())
        assert [f.shape for f in made] == [(*v.mask.shape, 4) for v in views], name


@pytest.mark.parametrize("name", ["sdxl-sheet", "sdxl-sheet-ref"])
def test_a_sheet_follows_the_style_unless_its_words_are_given_whole(views, concept, name):
    brief = Brief("a newt", reference=concept)
    wanted = {
        painters.STYLE: brief,
        "in chalk": replace(brief, style="in chalk"),
        "one open palm": replace(brief, style="in chalk", sheet="one open palm"),
    }
    for words, asked in wanted.items():
        comfy = StubComfy()
        PAINTERS[name].paint(views, asked, comfy)
        assert comfy.jobs[0].prompt.endswith(words)
    assert comfy.jobs[0].prompt == "one open palm"


@pytest.mark.parametrize("name", ["sdxl-sheet-ref", "sdxl-views-ref", "import", "import-refined"])
def test_missing_images_are_reported_as_a_gap(views, name):
    with pytest.raises(MissingInput, match="--"):
        PAINTERS[name].paint(views, Brief("x"), StubComfy())


def test_import_accepts_one_sheet_or_five_images_only(views, sheet):
    with pytest.raises(ValueError, match="5 images"):
        paint_import(views, Brief("x", imports=(sheet, sheet)), None)


def test_inpainting_only_touches_what_no_authority_sees(views, tmp_path):
    comfy = StubComfy()
    session = Session(Options(), Brief("x"), tmp_path, views, comfy)
    frames = paint_flat(views, Brief("x"), None)
    for frame, view in zip(frames, views, strict=True):
        frame[..., 3] = view.mask
    plain = correct(session, frames, "project")
    filled = correct(session, frames, "project-inpaint")
    changed = [np.abs(a - b).max(axis=-1) > 0 for a, b in zip(plain, filled, strict=True)]
    assert comfy.jobs[-1].mask
    assert 0 < sum(c.sum() for c in changed) < 0.35 * sum(v.mask.sum() for v in views)


def test_finish_makes_sprites_of_the_asked_height(views, tmp_path):
    session = Session(Options(height=50), Brief("x"), tmp_path, views)
    frames = paint_flat(views, Brief("x"), None)
    for frame, view in zip(frames, views, strict=True):
        frame[..., 3] = view.mask
    finish(session, frames, tmp_path / "s")
    with Image.open(tmp_path / "s" / "MONSA1.png") as sprite:
        solid = np.asarray(sprite)[..., 3] > 0
    assert np.ptp(np.flatnonzero(solid.any(axis=1))) + 1 == pytest.approx(50, abs=1)


def test_sheet_painters_ask_once_and_view_painters_ask_per_angle(views, concept):
    brief = Brief("a newt", reference=concept)
    for paint, count, steered in (
        (paint_sheet, 1, False),
        (paint_sheet_reference, 1, True),
        (paint_views, 5, False),
        (paint_views_reference, 5, True),
    ):
        comfy = StubComfy()
        paint(views, brief, comfy)
        assert len(comfy.jobs) == count
        assert all(bool(job.reference) == steered for job in comfy.jobs)


def test_refining_an_import_starts_from_it(views, sheet):
    comfy = StubComfy()
    paint_import_refined(views, Brief("x", imports=(sheet,), refine=0.3), comfy)
    assert comfy.jobs[0].init
    assert comfy.jobs[0].denoise == 0.3


def test_repaint_masks_only_the_holes(views):
    comfy = StubComfy()
    holes = [np.zeros(v.mask.shape, bool) for v in views]
    holes[2][100:120, 100:120] = True
    repaint(views, paint_flat(views, Brief("x"), None), holes, Brief("x"), comfy)
    mask = np.asarray(comfy.images[comfy.jobs[0].mask])[..., 0]
    assert (mask == 255).sum() == 400
    assert mask[110, 2 * holes[0].shape[1] + 110] == 255


def test_run_painter_and_write_report(views, tmp_path):
    session = Session(Options(corrections=("raw",)), Brief("x"), tmp_path, views)
    write_guides(views, "x", tmp_path)
    run_painter(session, "flat")
    session.results.append(Result("import", status="skipped", note="no <image>"))
    page = write_report(session).read_text(encoding="utf-8")
    assert 'src="flat/raw/turntable.gif"' in page
    assert "skipped: no &lt;image&gt;" in page


def test_parser_defaults_run_everything():
    args = cli.build_parser().parse_args(["run"])
    assert args.painters == tuple(PAINTERS)
    assert args.corrections == tuple(CORRECTIONS)


def test_full_matrix_reports_every_option(tmp_path, monkeypatch, concept, sheet):
    monkeypatch.chdir(tmp_path)
    # A quarter-size cell: the matrix is 28 results, and this checks the wiring, not looks.
    small = replace(bench.TEMPLATES["humanoid"], cell=(80, 160))
    monkeypatch.setitem(bench.TEMPLATES, "humanoid", small)
    brief = Brief("a <newt>", reference=concept, imports=(sheet,))
    results = run_bench(Options(), brief, tmp_path / "run", StubComfy())
    assert {r.status for r in results} == {"ok"}, [r.note for r in results]
    assert len(results) == len(PAINTERS) * len(CORRECTIONS)
    page = (tmp_path / "run" / "index.html").read_text(encoding="utf-8")
    assert "a &lt;newt&gt;" in page
    assert all(f"<h2>{name}</h2>" in page for name in PAINTERS)
    flat = {r.correction: r.disagreement for r in results if r.painter == "flat"}
    assert flat["project"] < flat["align"]


def test_one_broken_painter_does_not_stop_the_rest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def broken(views, brief, comfy):
        raise ComfyError("out of memory")

    monkeypatch.setitem(bench.PAINTERS, "sdxl-sheet", painters.Painter(broken, "broken"))
    options = Options(painters=("sdxl-sheet", "import", "flat"), corrections=("raw",))
    results = run_bench(options, Brief("x"), tmp_path / "run", StubComfy())
    assert [r.status for r in results] == ["failed", "skipped", "ok"]
    saved = json.loads((tmp_path / "run" / "results.json").read_text(encoding="utf-8"))
    assert saved[0]["note"] == "out of memory"


def test_cli_lists():
    assert cli.painter_list("all") == tuple(PAINTERS)
    assert cli.correction_list("raw,align") == ("raw", "align")
    with pytest.raises(argparse.ArgumentTypeError, match="nope"):
        cli.painter_list("nope")


def test_cli_guide_and_flat_run(tmp_path, capsys):
    assert cli.main(["guide", "--template", "brute", "--out", str(tmp_path / "g")]) == 0
    assert {p.name for p in (tmp_path / "g").iterdir()} == {
        "guide.png",
        "depth.png",
        "chat-prompt.txt",
        "run.json",
    }
    command = ["run", "--painters", "flat", "--corrections", "raw,align,project"]
    assert cli.main([*command, "--out", str(tmp_path / "r")]) == 0
    assert "index.html" in capsys.readouterr().out


def test_cli_reports_errors_plainly(tmp_path, capsys, monkeypatch):
    out = ["--out", str(tmp_path)]
    assert cli.main(["guide", "--pose", "nope", *out]) == 1
    assert cli.main(["run", "--reference", str(tmp_path / "gone.png"), *out]) == 1
    assert "gone.png" in capsys.readouterr().err
    monkeypatch.setenv("COMFYUI_DIR", str(tmp_path))
    assert cli.main(["check"]) == 1
    assert "missing" in capsys.readouterr().out
