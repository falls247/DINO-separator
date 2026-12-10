from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest

from app.contracts.errors import AppError
from app.contracts.types import JobInfo
from app.core.jobs import SqliteJobRunner
from app.store.db import Database


@pytest.fixture
def db(tmp_path: Path) -> Database:
    d = Database(tmp_path / "d" / "dino.sqlite3")
    d.migrate()
    return d


def wait(runner: SqliteJobRunner, job_id: str) -> JobInfo:
    for _ in range(300):
        job = runner.get(job_id)
        assert job is not None
        if job.state in ("succeeded", "failed"):
            return job
        time.sleep(0.01)
    raise AssertionError("timeout")


def test_serial_execution_result_and_persist(db: Database) -> None:
    runner = SqliteJobRunner(db, flush_interval=0)
    active = 0
    peak = 0
    lock = threading.Lock()

    def make(kind_result: int):  # type: ignore[no-untyped-def]
        def fn(progress):  # type: ignore[no-untyped-def]
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            progress(1, 2, "extract")
            time.sleep(0.05)
            with lock:
                active -= 1
            return {"n": kind_result}

        return fn

    a = runner.submit("train", make(1))
    b = runner.submit("classify", make(2))
    ja, jb = wait(runner, a), wait(runner, b)
    assert peak == 1
    assert ja.state == "succeeded" and ja.result == {"n": 1} and ja.phase == "extract"
    assert jb.result == {"n": 2} and ja.finished_at is not None
    again = SqliteJobRunner(db).get(a)  # DB から復元
    assert again is not None and again.result == {"n": 1}
    runner.close()


@pytest.mark.parametrize(
    ("exc", "code"),
    [(AppError("NOT_ENOUGH_DATA", "few"), "NOT_ENOUGH_DATA"), (RuntimeError("boom"), "JOB_FAILED")],
)
def test_failure_recorded(db: Database, exc: Exception, code: str) -> None:
    runner = SqliteJobRunner(db)

    def fn(_: object) -> None:
        raise exc

    job = wait(runner, runner.submit("train", fn))
    assert job.state == "failed" and job.error is not None and job.error["code"] == code
    runner.close()


def test_duplicate_kind_returns_existing_id(db: Database) -> None:
    runner = SqliteJobRunner(db)
    gate = threading.Event()
    first = runner.submit("train", lambda _: gate.wait(5) and None)
    assert runner.submit("train", lambda _: None) == first
    gate.set()
    wait(runner, first)
    assert runner.submit("train", lambda _: None) != first
    runner.close()


def test_restart_fails_unfinished(db: Database) -> None:
    with db.transaction() as conn:
        for i, st in enumerate(["queued", "running", "succeeded"]):
            conn.execute(
                "INSERT INTO jobs(id, kind, state, created_at) VALUES(?,?,?,?)",
                (f"j{i}", "train", st, "2026-01-01T00:00:00+00:00"),
            )
    runner = SqliteJobRunner(db)
    states = [runner.get(f"j{i}") for i in range(3)]
    assert [s.state for s in states if s] == ["failed", "failed", "succeeded"]
    assert states[1] is not None and states[1].error is not None
    assert states[1].error["code"] == "JOB_FAILED"
