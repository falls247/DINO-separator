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


def test_rate_meter_uses_recent_work_and_skips_cached() -> None:
    """速度は量が増え始めてから測り、残りはキャッシュ済みを除いた量で出す。基準が変わると測り直す。"""
    from app.contracts.types import ProgressDetail
    from app.core.jobs import _RateMeter

    m = _RateMeter()
    for t, cached in (
        (0.0, 0),
        (5.0, 500),
        (10.0, 900),
    ):  # キャッシュ済みを数えている途中（todo 未確定）
        assert m.measure(t, cached, 1000, ProgressDetail(cached=cached))[1:] == (None, None)

    def extract(computed: int, cached: int = 900) -> ProgressDetail:
        return ProgressDetail(todo=100, computed=computed, cached=cached)

    assert m.measure(0.0, 900, 1000, extract(0)) == ("items", None, None)
    assert m.measure(30.0, 900, 1000, extract(0)) == ("items", None, None)  # モデルの読み込み
    m.measure(31.0, 910, 1000, extract(10))
    unit, rate, eta = m.measure(33.0, 930, 1000, extract(30))
    assert unit == "items" and rate == pytest.approx(10.0)  # 読み込みの 30 秒を含めない
    assert eta == pytest.approx(7.0)  # 残りは 100 - 30 枚（キャッシュ済み 900 枚は除く）
    assert m.measure(34.0, 0, 5, None)[1:] == (None, None)  # 段階が変わり基準が変わった


def test_cancel_running_and_queued(db: Database) -> None:
    """実行中は次の進捗の報告で止まり、待機中は実行されない。終わったら同じ kind を新しく投入できる。"""
    runner = SqliteJobRunner(db, flush_interval=0)
    started, go = threading.Event(), threading.Event()
    reached: list[str] = []

    def long_job(progress):  # type: ignore[no-untyped-def]
        progress(0, 2, "extract")
        started.set()
        go.wait(5)
        progress(1, 2, "extract")  # ここで止まる
        reached.append("after")
        return {}

    running = runner.submit("train", long_job)
    queued = runner.submit("classify", lambda p: reached.append("queued") or {})
    assert started.wait(5)
    assert runner.cancel(queued).state == "failed"  # type: ignore[union-attr]
    assert runner.cancel(running).cancel_requested is True  # type: ignore[union-attr]
    go.set()
    job = wait(runner, running)
    assert job.state == "failed" and job.error == {
        "code": "JOB_CANCELLED",
        "message": "cancelled by user",
    }
    assert reached == []
    assert wait(runner, queued).error["code"] == "JOB_CANCELLED"  # type: ignore[index]
    assert runner.cancel(running).state == "failed"  # type: ignore[union-attr]  終わったジョブはそのまま
    assert runner.cancel("job_missing") is None
    assert runner.submit("train", lambda p: {}) != running


def _hold_lock(db: Database, seconds: float) -> threading.Thread:
    started = threading.Event()

    def hold() -> None:
        with db.transaction():
            started.set()
            time.sleep(seconds)

    t = threading.Thread(target=hold)
    t.start()
    started.wait(2)
    return t


def test_submit_failure_leaves_no_active_row(tmp_path: Path) -> None:
    db = Database(tmp_path / "d" / "dino.sqlite3", busy_timeout=0.1)
    db.migrate()
    runner = SqliteJobRunner(db, flush_interval=0)
    t = _hold_lock(db, 0.6)
    with pytest.raises(Exception, match="locked"):
        runner.submit("train", lambda p: {})
    t.join()
    assert runner.active() == []
    job_id = runner.submit("train", lambda p: {"ok": 1})  # 再投入できる
    assert wait(runner, job_id).state == "succeeded"
    runner.close()


def test_progress_save_lock_does_not_fail_job(tmp_path: Path) -> None:
    db = Database(tmp_path / "d" / "dino.sqlite3", busy_timeout=0.1)
    db.migrate()
    runner = SqliteJobRunner(db, flush_interval=0)
    go, hold = threading.Event(), []

    def fn(progress):  # type: ignore[no-untyped-def]
        go.wait(2)
        for i in range(5):
            progress(i, 5, "scan")
            time.sleep(0.1)
        return {"done": True}

    job_id = runner.submit("train", fn)
    time.sleep(0.2)
    hold.append(_hold_lock(db, 0.6))
    go.set()
    job = wait(runner, job_id)
    hold[0].join()
    assert job.state == "succeeded" and job.result == {"done": True}
    runner.close()


def test_latest_finished_and_mark_seen(db: Database) -> None:
    """kind ごとの直近の終了ジョブを返し、表示済みの印は DB に残る。中断・中止も含む。"""
    runner = SqliteJobRunner(db)
    assert runner.latest_finished("train") is None
    first = wait(runner, runner.submit("train", lambda _: {"n": 1}))
    second = wait(runner, runner.submit("train", lambda _: {"n": 2, "failures": [{"path": "a", "reason": "x"}]}))
    other = wait(runner, runner.submit("classify", lambda _: {"n": 3}))
    latest = runner.latest_finished("train")
    assert latest is not None and latest.id == second.id and not latest.seen
    assert latest.result is not None and latest.result["failures"]
    assert runner.mark_seen(second.id).seen  # type: ignore[union-attr]
    again = SqliteJobRunner(db).latest_finished("train")  # 再起動後も表示済み
    assert again is not None and again.id == second.id and again.seen
    other_latest = runner.latest_finished("classify")
    assert other_latest is not None and other_latest.id == other.id and not other_latest.seen
    assert first.id != second.id and runner.mark_seen("none") is None
    runner.close()


def test_mark_seen_ignores_active_and_interrupted_is_unseen(db: Database) -> None:
    runner = SqliteJobRunner(db)
    gate = threading.Event()
    jid = runner.submit("train", lambda _: gate.wait(5) and None)
    runner.mark_seen(jid)  # 実行中は印を付けない
    gate.set()
    done = wait(runner, jid)
    assert not done.seen and not runner.get(jid).seen  # type: ignore[union-attr]
    runner.close()
    with db.transaction() as conn:
        conn.execute(
            "INSERT INTO jobs(id, kind, state, created_at) VALUES('stuck','classify','running','2026-01-01T00:00:00+00:00')"
        )
    restarted = SqliteJobRunner(db)
    job = restarted.latest_finished("classify")
    assert job is not None and job.id == "stuck" and not job.seen
    assert job.error is not None and job.error["message"] == "interrupted by server restart"
