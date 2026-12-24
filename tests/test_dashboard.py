"""The dashboard over real HTTP, its speed, and its page in a real browser."""

import http.client
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from sprite_bench import cli, dashboard
from sprite_bench.comfy import Settings
from sprite_bench.dashboard import (
    HOST,
    TOKEN_HEADER,
    Board,
    answer_get,
    answer_post,
    find_file,
    make_handler,
    page_with_token,
    ping,
    read_setup,
    refused,
    serve,
)
from sprite_bench.gestures import save_gesture
from sprite_bench.library import write_record

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "dashboard_tests", REPO_ROOT / "scripts" / "hooks" / "dashboard_tests.py"
)
assert spec is not None and spec.loader is not None
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)


def animated(root, name="toad", subject="a green toad"):
    """A small finished model, drawn by hand."""
    folder = root / "runs" / name
    write_record(folder, {"kind": "animate", "subject": subject, "painter": "flat", "seed": 5})
    frames = [Image.new("RGB", (240, 160), c) for c in ("#3a3a42", "#4a7a42")]
    for motion in ("walk", "death"):
        frames[0].save(folder / f"{motion}.gif", save_all=True, append_images=frames[1:])
        frames[1].save(folder / f"{motion}-frames.png")
    return folder


def a_board(root, **more):
    more.setdefault("setup", lambda: read_setup(Settings(comfyui_dir=root / "comfy")))
    return Board(root, **more)


@contextmanager
def served(board):
    server = ThreadingHTTPServer((HOST, 0), make_handler(board))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()


def ask(port, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection(HOST, port, timeout=10)
    try:
        connection.request(method, path, body, headers or {})
        reply = connection.getresponse()
        return reply.status, dict(reply.getheaders()), reply.read()
    finally:
        connection.close()


# --- end to end


@pytest.mark.dashboard_e2e
def test_the_page_its_data_and_an_order_go_over_http(tmp_path):
    animated(tmp_path)
    board = a_board(tmp_path)
    board.read()
    with served(board) as port:
        status, headers, page = ask(port, "GET", "/")
        assert status == 200 and headers["Content-Type"].startswith("text/html")
        assert board.token.encode() in page and b"/api/state" in page
        state = json.loads(ask(port, "GET", "/api/state")[2])
        assert [m["title"] for m in state["models"]] == ["a green toad"]
        status, headers, _ = ask(port, "GET", state["models"][0]["cover"])
        assert status == 200 and headers["Content-Type"] == "image/gif"
        assert "max-age" in headers["Cache-Control"]
        order = json.dumps({"subject": "a red toad", "painter": "flat"})
        assert ask(port, "POST", "/api/jobs", order)[0] == 403
        token = {TOKEN_HEADER: board.token}
        assert ask(port, "POST", "/api/jobs", "x" * 70_000, token)[0] == 413
        status, _, body = ask(port, "POST", "/api/jobs", order, token)
        assert status == 200
        jobs = json.loads(ask(port, "GET", "/api/state")[2])["jobs"]
        assert [j["id"] for j in jobs] == json.loads(body)["ids"]
        assert ask(port, "GET", "/nothing")[0] == 404


@pytest.mark.dashboard_e2e
@pytest.mark.dashboard_perf
def test_a_page_opened_before_the_first_read_is_over_answers_in_time(tmp_path):
    started, release = threading.Event(), threading.Event()

    def slow(runs):
        started.set()
        release.wait(30)
        return []

    board = a_board(tmp_path, library=slow)
    board.start()
    budget = dt.budget_seconds(REPO_ROOT)
    try:
        assert started.wait(10)
        with served(board) as port:
            for path in ("/", "/api/state", "/healthz"):
                assert dt.too_slow(f"http://{HOST}:{port}{path}", budget) == ""
            assert json.loads(ask(port, "GET", "/api/state")[2])["ready"] is False
    finally:
        release.set()
        board.stop()


def test_a_job_asked_for_here_becomes_a_model(tmp_path):
    """The whole way: `serve`, an order, the real command, and the result in the list."""
    servers, holder = [], threading.Event()

    def ready(server):
        servers.append(server)
        holder.set()

    threading.Thread(target=serve, args=(tmp_path, 0, 0, ready), daemon=True).start()
    assert holder.wait(10)
    port = servers[0].server_address[1]
    try:
        page = ask(port, "GET", "/")[2].decode()
        token = page.split('const TOKEN = "')[1].split('"')[0]
        order = {"subject": "toad", "painter": "flat", "animations": ["pain"], "height": 24}
        status, _, body = ask(port, "POST", "/api/jobs", json.dumps(order), {TOKEN_HEADER: token})
        assert status == 200
        deadline = time.monotonic() + 90
        while True:
            state = json.loads(ask(port, "GET", "/api/state")[2])
            job = state["jobs"][0]
            if job["status"] not in ("queued", "running") and state["models"]:
                break
            assert job["status"] != "failed", job["note"]
            assert time.monotonic() < deadline, state["jobs"]
            time.sleep(0.2)
        assert job["status"] == "done"
        assert [m["id"] for m in state["models"]] == json.loads(body)["ids"]
        assert b"painting ..." in ask(port, "GET", f"/api/log/{job['id']}")[2]
    finally:
        servers[0].shutdown()


# --- who may do what


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({}, ""),
        ({"origin": "http://127.0.0.1:8020"}, ""),
        ({"host": "evil.example:8020"}, "only on 127.0.0.1"),
        ({"origin": "http://evil.example"}, "may not change"),
        ({TOKEN_HEADER: "guess"}, "reload"),
        ({TOKEN_HEADER: "\N{LATIN SMALL LETTER E WITH ACUTE}"}, "reload"),
    ],
)
def test_only_the_page_itself_may_give_orders(change, said):
    why = refused({"host": "127.0.0.1:8020", TOKEN_HEADER: "secret", **change}, "secret")
    assert said in why and bool(said) == bool(why)


def test_a_page_asked_for_by_another_name_gets_no_token():
    assert b"secret" in page_with_token("localhost:8020", "secret")
    assert b"secret" not in page_with_token("evil.example:8020", "secret")


@pytest.mark.parametrize(
    "path", ["../secret.png", "%2e%2e/secret.png", "queue.json", "none.png", "", "a%00.png"]
)
def test_only_pictures_and_reports_inside_runs_are_served(tmp_path, path):
    (tmp_path / "secret.png").write_bytes(b"x")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "queue.json").write_text("[]")
    (tmp_path / "runs" / "ok.png").write_bytes(b"x")
    assert find_file(tmp_path / "runs", path) is None
    assert find_file(tmp_path / "runs", "ok.png") is not None


def test_answers_to_orders(tmp_path):
    board = a_board(tmp_path)
    status, _, body = answer_post(board, "/api/jobs", b'{"painter": "flat"}')
    (job,) = json.loads(body)["ids"]
    assert status == 200
    assert answer_post(board, "/api/jobs", b'{"height": 1}')[0] == 400
    assert answer_post(board, "/api/jobs", b"{")[0] == 400
    assert answer_post(board, "/api/other", b"{}")[0] == 404
    cancel = json.dumps({"id": job}).encode()
    assert answer_post(board, "/api/cancel", cancel)[0] == 200
    assert answer_post(board, "/api/cancel", cancel)[0] == 409
    assert answer_post(board, "/api/cancel", b"[]")[0] == 409
    assert answer_get(board, f"/api/log/{job}", "localhost")[0] == 200
    assert answer_get(board, "/api/log/other", "localhost")[0] == 404


def paint_kept(root):
    """A finished model whose painting can be used again, and a movement to use it with."""
    folder = animated(root)
    write_record(folder, {"kind": "animate", "subject": "a green toad", "template": "brute"})
    for name in ("whole.png", "torn.png"):
        Image.new("RGBA", (50, 20), "#4a7a42").save(folder / name)
    save_gesture({"keys": [{"pose": {"nod": 20}}]}, "biped", "nod-once", root / "runs" / "motions")


def test_a_movement_made_here_can_be_ordered_with_an_earlier_painting(tmp_path):
    paint_kept(tmp_path)
    board = a_board(tmp_path)
    order = {"source": "toad", "template": "brute", "animations": ["nod-once"]}
    assert answer_post(board, "/api/jobs", json.dumps(order).encode())[0] == 400  # not seen yet
    board.read()
    assert "nod-once" in board.state()["form"]["motions"]["brute"]
    assert answer_post(board, "/api/jobs", json.dumps(order).encode())[0] == 200
    assert board.order({**order, "source": ""})


# --- the board


def test_a_failed_read_keeps_what_was_seen(tmp_path):
    animated(tmp_path)
    board = a_board(tmp_path)
    board.read()

    def broken(runs):
        raise OSError("disk gone")

    board.library = broken
    board.read()
    state = board.state()
    assert "disk gone" in state["error"] and len(state["models"]) == 1


def test_setup_lists_painters_and_installed_image_models(tmp_path):
    folder = tmp_path / "models" / "checkpoints"
    folder.mkdir(parents=True)
    (folder / "mine.safetensors").write_bytes(b"")
    setup = read_setup(Settings(comfyui_dir=tmp_path))
    assert setup["checkpoints"] == ["mine.safetensors"]
    assert "main.py" in setup["missing"] and not any(f["there"] for f in setup["files"])
    assert {p["name"] for p in setup["painters"] if p["image"]} == {
        "sdxl-sheet-ref",
        "sdxl-views-ref",
        "import",
        "import-refined",
    }


def test_the_gateway_is_kept_awake_only_while_jobs_wait(tmp_path, monkeypatch):
    pinged = []
    monkeypatch.setattr(dashboard, "ping", pinged.append)
    board = a_board(tmp_path, public_port=8020)
    board.pinged -= dashboard.AWAKE_SECONDS
    board.stay_awake()
    assert pinged == []
    answer_post(board, "/api/jobs", b'{"painter": "flat"}')
    board.stay_awake()
    board.stay_awake()
    assert pinged == [8020]


def test_ping_says_whether_anyone_answered(tmp_path):
    with served(a_board(tmp_path)) as port:
        assert ping(port)
    assert not ping(port)


def test_the_command_serves_the_folder_it_is_run_in(monkeypatch):
    asked = []
    monkeypatch.setattr(cli, "serve", lambda *args: asked.append(args))
    assert cli.main(["dashboard", "--port", "9", "--public-port", "8020"]) == 0
    assert asked == [(Path.cwd(), 9, 8020)]


# --- in a browser


def browser() -> str:
    places = [shutil.which(name) for name in ("google-chrome", "chromium", "chrome", "msedge")] + [
        str(Path(os.environ.get(base, "")) / rest)
        for base in ("PROGRAMFILES", "PROGRAMFILES(X86)")
        for rest in (
            "Google/Chrome/Application/chrome.exe",
            "Microsoft/Edge/Application/msedge.exe",
        )
    ]
    found = next((p for p in places if p and Path(p).is_file()), None)
    if found is None:
        pytest.fail("no Chrome, Chromium or Edge to open the dashboard in")
    return found


def opened(board, view, tmp_path, name) -> str:
    """The page as the browser leaves it, script and all. Its picture goes to `logs/`."""
    logs = REPO_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    picture = logs / f"dashboard-{name}.png"
    with served(board) as port:
        command = [
            browser(),
            "--headless",
            "--disable-gpu",
            "--no-first-run",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--window-size=1280,900",
            "--virtual-time-budget=4000",
        ]
        address = f"http://{HOST}:{port}/#{view}"
        for how in ("--dump-dom", f"--screenshot={picture}"):
            done = subprocess.run(  # noqa: S603 - the browser found above
                [*command, how, address], capture_output=True, timeout=90, check=False
            )
            if how == "--dump-dom":
                page = done.stdout.decode("utf-8", errors="replace")
    assert sys.platform != "win32" or picture.is_file()
    return page.split("<script>")[0]


@pytest.mark.ci_e2e
@pytest.mark.dashboard_e2e
@pytest.mark.parametrize(
    ("clicks", "name", "wanted"),
    [
        (
            """document.querySelector('[data-reuse]').click();
            document.querySelector('input[value="nod-once"]').click();""",
            "reuse",
            {"kind": "animate", "source": "toad", "template": "brute", "subject": "a green toad"},
        ),
        (
            """const f = document.getElementById("form"); location.hash = "create";
            f.querySelector('[value="motion"]').click();
            f.movement.value = "waves shyly"; f.save_as.value = "wave-shy";""",
            "motion",
            {"kind": "motion", "subject": "waves shyly", "save_as": "wave-shy"},
        ),
    ],
)
def test_the_form_orders_movements(tmp_path, monkeypatch, clicks, name, wanted):
    """Presses the page's own buttons, and reads what reached the queue."""
    paint_kept(tmp_path)
    page = tmp_path / "page.html"
    script = f"<script>setTimeout(() => {{ {clicks} form.requestSubmit(); }}, 1500);</script>"
    page.write_text(dashboard.PAGE.read_text(encoding="utf-8") + script, encoding="utf-8")
    monkeypatch.setattr(dashboard, "PAGE", page)
    board = a_board(tmp_path)
    board.read()
    shown = opened(board, "model=toad", tmp_path, name)
    assert board.queue.jobs, shown[-3000:]
    settings = board.queue.jobs[0].settings
    assert {key: settings.get(key) for key in wanted} == wanted
    if name == "reuse":
        assert settings["animations"][-1] == "nod-once"
        assert "Uses the painting of" in shown


@pytest.mark.ci_e2e
@pytest.mark.dashboard_e2e
@pytest.mark.parametrize(
    ("view", "wanted"),
    [
        ("models", ["a green toad", "/runs/toad/walk.gif"]),
        ("model=toad", ["death-frames.png", "Start from these settings", "<dd>flat</dd>"]),
        (
            "create",
            ['value="walk"', 'value="wave"', "<option>humanoid</option>", 'min="16" max="256"'],
        ),
        ("queue", ["a waiting toad", "stage 2 of 6", "a broken toad", "error: no GPU"]),
        ("setup", ["sdxl-views-ref", "missing"]),
    ],
)
def test_the_page_draws_each_view(tmp_path, view, wanted):
    """What the page's own script makes of the data. Leaves a picture in `logs/`."""
    animated(tmp_path)
    board = a_board(tmp_path)
    orders = [{"subject": f"a {w} toad", "painter": "flat"} for w in ("broken", "busy", "waiting")]
    for order in orders:
        answer_post(board, "/api/jobs", json.dumps(order).encode())
    broken, busy, _ = board.queue.jobs
    broken.status, broken.note = "failed", "error: no GPU"
    busy.status, busy.stage, busy.started = "running", 1, busy.created
    board.read()
    shown = opened(board, view, tmp_path, view.split("=")[0])
    assert [w for w in wanted if w not in shown] == [], shown[-3000:]
    assert 'id="problem" role="alert" hidden' in shown
