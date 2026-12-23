"""A queue of `sprite-bench` commands, run one at a time because they share one GPU.

It is kept in `runs/queue.json`. The gateway that serves the dashboard may stop it at any
time (a merge, a sign-out), so a job cut off that way goes back in the queue on the next start.
"""

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from sprite_bench.form import arguments, stages

POLL_SECONDS = 1.0
KEEP_FINISHED = 50
# A job that takes the dashboard down with it must not do so on every start for ever.
MAX_STARTS = 3
LOG_TAIL = 20_000
# ComfyUI's progress bar says nothing about this job once it has gone quiet.
STEP_FRESH_SECONDS = 15
NO_WINDOW: int = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    settings: dict
    status: str = "queued"  # queued, running, done, failed, cancelled
    created: str = field(default_factory=now)
    started: str = ""
    ended: str = ""
    stages: list[str] = field(default_factory=list)
    stage: int = -1  # index into `stages`; -1 before the first
    step: str = ""  # the painter's own progress, such as 13/28
    note: str = ""
    starts: int = 0


def new_id(subject: str) -> str:
    """Also the result's folder name: when, the first words, and four digits to be unique."""
    words = re.findall("[a-z0-9]+", subject.lower())[:3]
    return "-".join(
        [time.strftime("%Y%m%d-%H%M%S"), *(w[:16] for w in words), secrets.token_hex(2)]
    )


def read_stage(log: str, known: list[str]) -> int:
    """How far a command's output says it has got: the index of the last stage it named."""
    named = re.findall(r"^([\w-]+) \.\.\.\s*$", log, re.MULTILINE)
    return max((known.index(name) for name in named if name in known), default=-1)


def read_tail(path: Path, size: int) -> str:
    try:
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - size))
            return file.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def read_step(log: Path, clock: Callable[[], float] = time.time) -> str:
    """ComfyUI's sampling step, off the progress bar in its log, while that bar is moving."""
    if not log.is_file() or clock() - log.stat().st_mtime > STEP_FRESH_SECONDS:
        return ""
    found = re.findall(r"(\d+/\d+) \[", read_tail(log, 4096))
    return found[-1] if found else ""


def why_failed(log: str) -> str:
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    told = [line for line in lines if line.startswith(("error:", "failed"))]
    return (told or lines[-1:] or ["it said nothing"])[0][:500]


def stop_tree(process: subprocess.Popen) -> None:
    """End a job and the ComfyUI it may have started."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        kill = ["taskkill", "/PID", str(process.pid), "/T", "/F"]
        subprocess.run(kill, capture_output=True, check=False, creationflags=NO_WINDOW)  # noqa: S603 - fixed command, our own child
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=30)


def job_command(job: Job, folder: Path) -> list[str]:
    return [sys.executable, "-m", "sprite_bench.cli", *arguments(job.settings, folder)]


class Queue:
    """`root` holds `runs/` and `logs/`. `ended` is called after each job, on its thread."""

    def __init__(
        self,
        root: Path,
        command: Callable[[Job, Path], list[str]] = job_command,
        ended: Callable[[], None] = lambda: None,
    ):
        self.root = root
        self.file = root / "runs" / "queue.json"
        self.command = command
        self.ended = ended
        self.changed = threading.Condition()
        self.stopping = False
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.jobs = self._load()

    # --- asked by the page

    def add(self, wanted: list[dict]) -> list[str]:
        jobs = [Job(new_id(s["subject"]), s, stages=stages(s)) for s in wanted]
        with self.changed:
            self.jobs += jobs
            self._save()
            self.changed.notify_all()
        return [job.id for job in jobs]

    def cancel(self, job_id: str) -> bool:
        """Whether there was such a job, still waiting or running."""
        with self.changed:
            job = next((j for j in self.jobs if j.id == job_id), None)
            if job is None or job.status not in ("queued", "running"):
                return False
            process = self.process if job.status == "running" else None
            job.status, job.ended, job.step = "cancelled", now(), ""
            self._save()
        if process is not None:
            stop_tree(process)
        return True

    def busy(self) -> bool:
        with self.changed:
            return any(j.status in ("queued", "running") for j in self.jobs)

    def snapshot(self) -> list[dict]:
        with self.changed:
            return [asdict(j) for j in self.jobs]

    def log(self, job_id: str) -> str | None:
        """The end of a job's output; None for a job that does not exist."""
        with self.changed:
            known = any(j.id == job_id for j in self.jobs)
        return read_tail(self._log_path(job_id), LOG_TAIL) if known else None

    # --- running

    def start(self) -> None:
        self.thread = threading.Thread(target=self._loop, daemon=True, name="queue")
        self.thread.start()

    def stop(self) -> None:
        """Stop now. The job under way stays `running` on disk, so the next start redoes it."""
        with self.changed:
            self.stopping = True
            process = self.process
            self.changed.notify_all()
        if process is not None:
            stop_tree(process)
        if self.thread is not None:
            self.thread.join(timeout=30)

    def _loop(self) -> None:
        while (job := self._next()) is not None:
            self._perform(job)
            self.ended()

    def _next(self) -> Job | None:
        """Wait for a job and mark it running, or None once stopped."""
        with self.changed:
            while not self.stopping:
                job = next((j for j in self.jobs if j.status == "queued"), None)
                if job is not None:
                    job.status, job.started, job.starts = "running", now(), job.starts + 1
                    job.stage, job.step, job.note = -1, "", ""
                    self._save()
                    return job
                self.changed.wait()
        return None

    def _perform(self, job: Job) -> None:
        log = self._log_path(job.id)
        log.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log.open("wb") as sink:
                process = self._spawn(job, sink)
                while process is not None and not self._waited(process):
                    self._observe(job, log)
        except OSError as error:
            self._finish(job, "failed", f"could not start: {error}")
            return
        if process is not None:
            self._observe(job, log)
            failed = process.returncode != 0
            note = why_failed(read_tail(log, LOG_TAIL)) if failed else ""
            self._finish(job, "failed" if failed else "done", note)

    def _spawn(self, job: Job, sink: IO[bytes]) -> subprocess.Popen | None:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        if checkpoint := job.settings.get("checkpoint"):
            env["CHECKPOINT"] = checkpoint
        command = self.command(job, Path("runs") / job.id)
        # Under the lock, so a cancel or a stop finds either no process or this one.
        with self.changed:
            if self.stopping or job.status != "running":
                return None
            self.process = subprocess.Popen(  # noqa: S603 - our own command, checked by form.py
                command,
                cwd=self.root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=sink,
                stderr=subprocess.STDOUT,
                creationflags=NO_WINDOW,
                start_new_session=sys.platform != "win32",
            )
            return self.process

    def _waited(self, process: subprocess.Popen) -> bool:
        try:
            process.wait(timeout=POLL_SECONDS)
        except subprocess.TimeoutExpired:
            return False
        return True

    def _observe(self, job: Job, log: Path) -> None:
        stage = read_stage(read_tail(log, LOG_TAIL), job.stages)
        step = read_step(self.root / "logs" / "comfyui.log")
        with self.changed:
            if job.status == "running":
                job.stage, job.step = stage, step

    def _finish(self, job: Job, status: str, note: str) -> None:
        with self.changed:
            self.process = None
            if self.stopping or job.status != "running":
                return
            job.status, job.note, job.ended, job.step = status, note, now(), ""
            self._save()

    # --- on disk

    def _log_path(self, job_id: str) -> Path:
        return self.root / "logs" / "jobs" / f"{job_id}.log"

    def _save(self) -> None:
        """Called with the lock held. Written aside first, so a crash leaves a whole file."""
        over = [j for j in self.jobs if j.status not in ("queued", "running")]
        dropped = {j.id for j in over[: max(0, len(over) - KEEP_FINISHED)]}
        self.jobs = [j for j in self.jobs if j.id not in dropped]
        self.file.parent.mkdir(parents=True, exist_ok=True)
        aside = self.file.with_suffix(".tmp")
        text = json.dumps([asdict(j) for j in self.jobs], indent=2) + "\n"
        aside.write_text(text, encoding="utf-8")
        aside.replace(self.file)

    def _load(self) -> list[Job]:
        if not self.file.is_file():
            return []
        try:
            jobs = [Job(**row) for row in json.loads(self.file.read_text(encoding="utf-8"))]
        except (ValueError, TypeError):
            # Kept for a person to read rather than overwritten by the next save.
            self.file.replace(self.file.with_name("queue.broken.json"))
            return []
        for job in jobs:
            if job.status != "running":
                continue
            if job.starts >= MAX_STARTS:
                job.status, job.ended = "failed", now()
                job.note = f"cut off {job.starts} times, so not tried again"
            else:
                job.status, job.note = "queued", "cut off by a restart; waiting to run again"
        return jobs
