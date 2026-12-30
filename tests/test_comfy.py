"""The ComfyUI client, against a small stand-in server."""

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from PIL import Image

from sprite_bench.comfy import (
    MODEL_FILES,
    Comfy,
    ComfyError,
    PaintJob,
    Settings,
    build_workflow,
    missing_files,
    running,
)

JOB = PaintJob(prompt="a beast", negative="text", guide="g.png", size=(64, 32))


class FakeComfy(BaseHTTPRequestHandler):
    fail = False

    def _send(self, body, status=200):
        self.send_response(status)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/history"):
            image = {"filename": "a.png", "subfolder": "", "type": "temp"}
            outputs = {} if self.fail else {"save": {"images": [image]}}
            entry = {"outputs": outputs, "status": {"status_str": "error" if self.fail else "ok"}}
            self._send(json.dumps({"t1": entry}).encode())
        elif self.path.startswith("/view"):
            buffer = io.BytesIO()
            Image.new("RGB", (64, 32), "red").save(buffer, "PNG")
            self._send(buffer.getvalue())
        else:
            self._send(b"{}")

    def do_POST(self):
        prompt = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["prompt"]
        if prompt["positive"]["inputs"]["text"] == "reject me":
            self._send(b"bad node", 400)
        else:
            self._send(b'{"prompt_id": "t1"}')

    def log_message(self, *args):
        pass


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    monkeypatch.setattr(FakeComfy, "fail", False)
    server = HTTPServer(("127.0.0.1", 0), FakeComfy)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    yield Comfy(Settings(comfyui_dir=tmp_path, comfyui_url=url))
    server.shutdown()
    server.server_close()


def links(graph):
    for node in graph.values():
        for value in node["inputs"].values():
            if isinstance(value, list):
                yield value[0]


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"reference": "r.png"},
        {"init": "i.png", "denoise": 0.4},
        {"init": "i.png", "mask": "m.png"},
        {"init": "i.png", "mask": "m.png", "graded": True},
        {"init": "i.png", "mask": "m.png", "graded": True, "reference": "r.png"},
    ],
)
def test_workflow_links_all_resolve(extra):
    graph = build_workflow(PaintJob(**{**vars(JOB), **extra}))
    assert set(links(graph)) <= set(graph)
    assert ("graded" in graph) == ("graded" in extra)
    if "graded" in extra:
        assert graph["sample"]["inputs"]["model"] == ["graded", 0]
        came_from = "ip_model" if "reference" in extra else "model"
        assert graph["graded"]["inputs"]["model"] == [came_from, 0]
    assert ("ip_model" in graph) == ("reference" in extra)
    assert ("masked" in graph) == ("mask" in extra)


def test_a_reference_can_lend_only_its_style():
    for style_only, kind in ((True, "style transfer"), (False, "linear")):
        job = PaintJob(**{**vars(JOB), "reference": "r.png", "style_only": style_only})
        assert build_workflow(job)["ip_model"]["inputs"]["weight_type"] == kind


def test_a_flat_picture_needs_no_guide():
    graph = build_workflow(PaintJob(**{**vars(JOB), "guide": None}))
    assert set(links(graph)) <= set(graph)
    assert not {"guide", "control", "guided"} & set(graph)


def test_denoise_only_applies_to_a_starting_image():
    text_only = build_workflow(PaintJob(**{**vars(JOB), "denoise": 0.4}))
    assert text_only["sample"]["inputs"]["denoise"] == 1.0
    started = build_workflow(PaintJob(**{**vars(JOB), "denoise": 0.4, "init": "i.png"}))
    assert started["sample"]["inputs"]["denoise"] == 0.4


def test_run_returns_the_image(comfy):
    assert comfy.is_up()
    assert comfy.run(JOB).size == (64, 32)


def test_a_rejected_job_carries_the_reason(comfy):
    with pytest.raises(ComfyError, match="bad node"):
        comfy.run(PaintJob(**{**vars(JOB), "prompt": "reject me"}))


def test_a_failed_job_carries_the_status(comfy, monkeypatch):
    monkeypatch.setattr(FakeComfy, "fail", True)
    with pytest.raises(ComfyError, match="error"):
        comfy.run(JOB)


def test_put_image_is_named_by_content(comfy, tmp_path):
    red = comfy.put_image(Image.new("RGB", (4, 4), "red"))
    assert red == comfy.put_image(Image.new("RGB", (4, 4), "red"))
    assert red != comfy.put_image(Image.new("RGB", (4, 4), "blue"))
    assert (tmp_path / "input" / red).is_file()


def test_missing_files_lists_then_clears(tmp_path):
    assert len(missing_files(tmp_path)) == 4 + len(MODEL_FILES)
    assert ".venv/Lib/site-packages/torch" in missing_files(tmp_path)
    for path in missing_files(tmp_path):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    assert missing_files(tmp_path) == []


def test_running_reuses_a_live_server(comfy, tmp_path):
    with running(comfy, tmp_path / "c.log") as same:
        assert same is comfy
    assert not (tmp_path / "c.log").exists()


def test_running_refuses_an_incomplete_install(tmp_path):
    settings = Settings(comfyui_dir=tmp_path, comfyui_url="http://127.0.0.1:9")
    with (
        pytest.raises(ComfyError, match=r"main\.py"),
        running(Comfy(settings), tmp_path / "c.log"),
    ):
        pass
