"""The queue, running small Python commands in place of `sprite-bench`."""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from sprite_bench import jobs
from sprite_bench.form import read_request
from sprite_bench.jobs import (
    Job,
    Queue,
    job_command,
    new_id,
    now,
    read_stage,
    read_step,
    read_tail,
    stop_tree,
    why_failed,
)

SLEEP = "import time; print('painting ...', flush=True); time.sleep(60)"


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(jobs, "POLL_SECONDS", 0.05)


def asked(subject="a toad", **more):
    return read_request({"subject": subject, "painter": "flat", **more}, ())


def running(root, code):
    """A started queue whose jobs all run `code`."""
    queue = Queue(root, command=lambda job, folder: [sys.executable, "-c", code, str(folder)])
    queue.start()
    return queue


def until(check, seconds=20):
    deadline = time.monotonic() + seconds
    while not check():
        assert time.monotonic() < deadline, "it never happened"
        time.sleep(0.02)


def statuses(queue):
    return [j["status"] for j in queue.snapshot()]


def test_jobs_run_in_turn_and_keep_their_output(tmp_path):
    code = "import sys; print('painting ...'); print('walk ...'); print(sys.argv[1])"
    queue = running(tmp_path, code)
    try:
        ids = queue.add(asked(copies=2))
        until(lambda: not queue.busy())
    finally:
        queue.stop()
    first, second = queue.snapshot()
    assert (first["status"], second["status"]) == ("done", "done")
    assert first["ended"] <= second["started"]
    assert first["stages"][first["stage"]] == "walk"
    assert str(Path("runs") / ids[0]) in (queue.log(ids[0]) or "")
    assert queue.log("../../secret") is None


def test_a_failure_says_why_and_the_next_job_still_runs(tmp_path):
    ended = []
    queue = Queue(
        tmp_path,
        command=lambda job, folder: [sys.executable, "-c", job.settings["wounds"]],
        ended=lambda: ended.append(1),
    )
    queue.add(asked(wounds="print('error: no GPU'); raise SystemExit(1)"))
    queue.add(asked(wounds="print('fine')"))
    queue.start()
    until(lambda: len(ended) == 2)
    queue.stop()
    assert statuses(queue) == ["failed", "done"]
    assert queue.snapshot()[0]["note"] == "error: no GPU"


def test_a_command_that_cannot_start_fails_its_job(tmp_path):
    queue = Queue(tmp_path, command=lambda job, folder: [str(tmp_path / "no-such-program")])
    queue.start()
    queue.add(asked())
    until(lambda: not queue.busy())
    queue.stop()
    assert "could not start" in queue.snapshot()[0]["note"]


def test_cancelling_ends_a_running_job_and_skips_a_waiting_one(tmp_path):
    queue = running(tmp_path, SLEEP)
    try:
        first, second = queue.add(asked(copies=2))
        until(lambda: queue.snapshot()[0]["stage"] == 0)
        assert queue.cancel(second) and queue.cancel(first)
        assert not queue.cancel(first) and not queue.cancel("nothing")
        until(lambda: queue.process is None)
        assert statuses(queue) == ["cancelled", "cancelled"]
    finally:
        queue.stop()


def test_a_job_cut_off_by_a_stop_waits_for_the_next_start(tmp_path):
    queue = running(tmp_path, SLEEP)
    queue.add(asked())
    until(lambda: queue.snapshot()[0]["stage"] == 0)
    queue.stop()
    again = Queue(tmp_path)
    assert statuses(again) == ["queued"] and "restart" in again.snapshot()[0]["note"]


def test_a_job_cut_off_every_time_is_given_up(tmp_path):
    queue = Queue(tmp_path)
    queue.add(asked())
    rows = json.loads(queue.file.read_text())
    queue.file.write_text(json.dumps([{**rows[0], "status": "running", "starts": 3}]))
    assert statuses(Queue(tmp_path)) == ["failed"]


def test_an_unreadable_queue_is_set_aside(tmp_path):
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "queue.json").write_text("{")
    assert Queue(tmp_path).snapshot() == []
    assert (tmp_path / "runs" / "queue.broken.json").read_text() == "{"


def test_only_the_latest_finished_jobs_are_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "KEEP_FINISHED", 2)
    queue = Queue(tmp_path)
    ids = queue.add(asked(copies=5))
    for job in ids[:4]:
        queue.cancel(job)
    assert [j["id"] for j in queue.snapshot()] == ids[2:]


def test_progress_is_read_off_the_output(tmp_path):
    known = ["painting", "wounding", "walk"]
    assert read_stage("", known) == -1
    assert read_stage("painting ...\nother ...\nwounding ...\r\nwalk ... no", known) == 1
    log = tmp_path / "comfyui.log"
    assert read_step(log) == "" and read_tail(log, 5) == ""
    log.write_text(" 4%| | 1/28 [00:01<00:20]\r 46%|## | 13/28 [00:12<00:09, 2it/s]")
    assert read_step(log) == "13/28"
    assert read_step(log, clock=lambda: time.time() + 60) == ""
    assert read_tail(log, 5) == "it/s]"


def test_why_failed_prefers_the_line_that_says_so():
    assert why_failed("walk ...\nfailed  flat  boom\nopen x") == "failed  flat  boom"
    assert why_failed("Traceback\nKeyError: 1\n") == "KeyError: 1"
    assert why_failed("") == "it said nothing"


def test_a_job_is_named_after_its_prompt_and_runs_the_cli():
    first, second = new_id("A Big/../Toad, green"), new_id("A Big/../Toad, green")
    assert "-a-big-toad-" in first and first != second
    command = job_command(Job("x", asked()[0]), Path("runs/x"))
    assert command[:4] == [sys.executable, "-m", "sprite_bench.cli", "animate"]
    assert now().endswith("+00:00")


def test_stopping_a_job_that_is_over_does_nothing():
    process = subprocess.Popen([sys.executable, "-c", ""])  # noqa: S603 - our own interpreter
    process.wait()
    stop_tree(process)
    assert process.returncode == 0
