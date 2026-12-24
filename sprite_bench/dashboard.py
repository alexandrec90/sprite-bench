"""`sprite-bench dashboard --port N`: every model made, a form to ask for more, and the queue.

Served on 127.0.0.1 by the standard library. devkit's dashboard gateway (`devkit.dashboards`
in devkit's `projects.toml`) starts it on a free port when the page is first asked for, and
stops it once no bytes have passed for a while.

- A request computes nothing. `Board`'s thread reads `runs/` and the ComfyUI folder, the
  queue's thread runs the jobs, and `/api/state` hands over what both last saw.
- The page may be closed while jobs run. So that the gateway does not take silence for
  nobody needing the dashboard, `Board` asks its own public port for `/healthz` meanwhile.
- Any web page in the same browser can reach 127.0.0.1, so a POST must name a loopback host,
  come from this page's origin and carry the token written into the page (`refused`).
"""

import http.client
import json
import secrets
import threading
import time
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from sprite_bench.comfy import MODEL_FILES, Settings, missing_files
from sprite_bench.form import BadRequest, options, read_request
from sprite_bench.gestures import gestures_by_template
from sprite_bench.jobs import Queue
from sprite_bench.library import read_library
from sprite_bench.painters import PAINTERS

HOST = "127.0.0.1"
LOOPBACK = ("127.0.0.1", "localhost")
TOKEN_HEADER = "x-sprite-bench-token"  # noqa: S105 - a header's name, not a credential
TOKEN_SLOT = b"{{token}}"
PAGE = Path(__file__).with_name("dashboard.html")
READ_SECONDS = 5.0
AWAKE_SECONDS = 240.0
MAX_BODY = 64_000
MAX_DRAIN = 1_000_000
TYPES = {
    ".png": "image/png",
    ".gif": "image/gif",
    ".html": "text/html; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}
Answer = tuple[int, str, bytes]


def read_setup(settings: Settings) -> dict:
    """What can paint, and what of ComfyUI is in place."""
    models = settings.comfyui_dir / "models"
    found = (models / "checkpoints").glob("*.safetensors")
    return {
        "folder": str(settings.comfyui_dir),
        "missing": missing_files(settings.comfyui_dir),
        "checkpoints": sorted(p.name for p in found),
        "files": [
            {"kind": kind, "name": name, "there": (models / kind / name).is_file()}
            for kind, name in MODEL_FILES.items()
        ],
        "painters": [
            {
                "name": name,
                "about": p.about,
                "comfy": p.uses_comfy,
                "image": p.needs_image,
            }
            for name, p in PAINTERS.items()
        ],
    }


def ping(port: int) -> bool:
    """Ask the gateway's port for this dashboard, which counts there as someone using it."""
    connection = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        connection.request("GET", "/healthz")
        return connection.getresponse().status == 200
    except (OSError, http.client.HTTPException):
        return False
    finally:
        connection.close()


class Board:
    """What the page shows, read by a thread of its own."""

    def __init__(
        self,
        root: Path,
        public_port: int = 0,
        library: Callable[[Path], list[dict]] = read_library,
        setup: Callable[[], dict] = lambda: read_setup(Settings()),
    ):
        self.runs = root / "runs"
        self.public_port = public_port
        self.library = library
        self.setup = setup
        self.token = secrets.token_hex(16)
        self.poke = threading.Event()
        self.queue = Queue(root, ended=self.poke.set)
        self.stopping = False
        self.pinged = time.monotonic()
        # Replaced whole, never changed in place, so a request needs no lock to read it.
        self.seen: dict = {"ready": False, "error": "", "models": [], "setup": None, "motions": {}}

    def start(self) -> None:
        self.queue.start()
        threading.Thread(target=self._loop, daemon=True, name="board").start()

    def stop(self) -> None:
        self.stopping = True
        self.poke.set()
        self.queue.stop()

    def _loop(self) -> None:
        while not self.stopping:
            self.poke.clear()
            self.read()
            self.stay_awake()
            self.poke.wait(READ_SECONDS)

    def read(self) -> None:
        try:
            models, setup = self.library(self.runs), self.setup()
            motions = gestures_by_template(self.runs / "motions")
        except (OSError, ValueError) as error:
            self.seen = {**self.seen, "ready": True, "error": f"cannot read the models: {error}"}
            return
        self.seen = {
            "ready": True,
            "error": "",
            "models": models,
            "setup": setup,
            "motions": motions,
        }

    def stay_awake(self) -> None:
        due = time.monotonic() - self.pinged >= AWAKE_SECONDS
        if self.public_port and due and self.queue.busy():
            self.pinged = time.monotonic()
            ping(self.public_port)

    def state(self) -> dict:
        seen = self.seen
        return {**seen, "jobs": self.queue.snapshot(), "form": options(seen["motions"])}

    def order(self, asked: object) -> list[str]:
        """Queue what the page asks for, if what was last seen allows it."""
        seen = self.seen
        checkpoints = tuple((seen["setup"] or {}).get("checkpoints", ()))
        sources = [m["id"] for m in seen["models"] if m.get("reusable")]
        return self.queue.add(read_request(asked, checkpoints, seen["motions"], sources))


def refused(headers: Mapping[str, str], token: str) -> str:
    """Why a POST may not act, "" when it may."""
    host = headers.get("host", "")
    if host.rsplit(":", 1)[0] not in LOOPBACK:
        return "the dashboard takes orders only on 127.0.0.1"
    origin = headers.get("origin")
    if origin and origin != f"http://{host}":
        return f"a request from {origin} may not change anything here"
    if not secrets.compare_digest(headers.get(TOKEN_HEADER, "").encode(), token.encode()):
        return "the dashboard restarted; reload the page"
    return ""


def page_with_token(host: str, token: str) -> bytes:
    """The page. Asked for under any name but loopback it gets no token, so it can only look."""
    known = host.rsplit(":", 1)[0] in LOOPBACK
    return PAGE.read_bytes().replace(TOKEN_SLOT, token.encode() if known else b"")


def find_file(runs: Path, wanted: str) -> Path | None:
    """The file a `/runs/` address names; None for one outside `runs` or not for showing."""
    try:
        path = (runs / unquote(wanted)).resolve()
        inside = path.is_relative_to(runs.resolve())
        return path if inside and path.suffix in TYPES and path.is_file() else None
    except (OSError, ValueError):  # a name the system cannot even look up
        return None


def _json(status: int, body: dict) -> Answer:
    return status, "application/json", json.dumps(body).encode()


def answer_get(board: Board, path: str, host: str) -> Answer:
    route = path.split("?", 1)[0]
    if route == "/":
        return 200, TYPES[".html"], page_with_token(host, board.token)
    if route == "/healthz":
        return 200, TYPES[".txt"], b"ok"
    if route == "/api/state":
        return _json(200, board.state())
    if route.startswith("/runs/"):
        file = find_file(board.runs, route.removeprefix("/runs/"))
        if file is not None:
            return 200, TYPES[file.suffix], file.read_bytes()
    if route.startswith("/api/log/"):
        log = board.queue.log(unquote(route.removeprefix("/api/log/")))
        if log is not None:
            return 200, TYPES[".txt"], log.encode()
    return 404, TYPES[".txt"], b"not found\n"


def answer_post(board: Board, path: str, body: bytes) -> Answer:
    """`/api/jobs` queues work and `/api/cancel` takes a job back; both answer at once."""
    try:
        asked = json.loads(body)
        if path == "/api/jobs":
            return _json(200, {"ids": board.order(asked)})
        if path == "/api/cancel":
            job = asked.get("id") if isinstance(asked, dict) else None
            if isinstance(job, str) and board.queue.cancel(job):
                return _json(200, {})
            return _json(409, {"error": "that job is already over"})
    except BadRequest as error:
        return _json(400, {"error": str(error)})
    except ValueError:
        return _json(400, {"error": "the request is not JSON"})
    return _json(404, {"error": "not found"})


def make_handler(board: Board) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            try:
                answer = answer_get(board, self.path, self.headers.get("host", ""))
            except OSError as error:  # a picture being rewritten as it is read
                answer = 503, TYPES[".txt"], f"try again: {error}\n".encode()
            self._send(answer)

        def do_POST(self) -> None:
            length = self.headers.get("content-length", "")
            size = int(length) if length.isdecimal() else 0
            # Read before refusing too: closing on unread bytes resets the connection on
            # Windows, and the sender may never see the answer.
            body = self.rfile.read(min(size, MAX_DRAIN))
            why = refused({k.lower(): v for k, v in self.headers.items()}, board.token)
            if why:
                self._send(_json(403, {"error": why}))
            elif not length.isdecimal() or size > MAX_BODY:
                self._send(_json(413, {"error": "the request is too long"}))
            else:
                self._send(answer_post(board, self.path, body))

        def _send(self, answer: Answer) -> None:
            status, content_type, body = answer
            # Addresses of pictures carry `?v=`, which changes when the picture does.
            fixed = status == 200 and content_type.startswith("image/") and "?v=" in self.path
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=86400" if fixed else "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            """Quiet: the page asks every few seconds."""

    return Handler


def _announce(server: ThreadingHTTPServer) -> None:
    print(f"dashboard on http://{HOST}:{server.server_address[1]}/", flush=True)


def serve(
    root: Path,
    port: int,
    public_port: int = 0,
    ready: Callable[[ThreadingHTTPServer], None] = _announce,
) -> None:
    """Serve until stopped."""
    board = Board(root, public_port)
    with ThreadingHTTPServer((HOST, port), make_handler(board)) as server:
        board.start()
        ready(server)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopping")
        finally:
            board.stop()
