"""JobRunner の実装（TA 所有）。ワーカースレッド1本で直列実行し、状態を jobs テーブルに永続化する。

- 実行中ジョブの状態・進捗はメモリが正。DB へは状態遷移時と、進捗は flush_interval 秒に1回
- 生成時に queued・running の行を failed（JOB_FAILED、再起動による中断）にする
- 同じ kind が queued・running なら既存 ID を返す
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import threading
import time
import uuid
from datetime import UTC, datetime
from sqlite3 import Row
from typing import Any

from app.contracts.errors import AppError
from app.contracts.types import JobFn, JobInfo
from app.store.db import Database

logger = logging.getLogger("dino.jobs")

INTERRUPTED_MESSAGE = "interrupted by server restart"


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def _parse(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


class SqliteJobRunner:
    def __init__(self, db: Database, flush_interval: float = 1.0) -> None:
        self._db = db
        self._flush_interval = flush_interval
        self._lock = threading.Lock()
        self._active: dict[str, JobInfo] = {}
        self._last_flush: dict[str, float] = {}
        self._queue: queue.Queue[tuple[str, JobFn] | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        db.migrate()
        self._fail_interrupted()

    # ------------------------------------------------------------ public
    def submit(self, kind: str, fn: JobFn) -> str:
        with self._lock:
            for job in self._active.values():
                if job.kind == kind:
                    return job.id
            job = JobInfo(id=f"job_{uuid.uuid4().hex[:16]}", kind=kind, created_at=_now())
            self._active[job.id] = job
            self._save(job)
            self._queue.put((job.id, fn))
            if self._worker is None:
                self._worker = threading.Thread(target=self._loop, name="job-worker", daemon=True)
                self._worker.start()
            return job.id

    def get(self, job_id: str) -> JobInfo | None:
        with self._lock:
            job = self._active.get(job_id)
            if job is not None:
                return dataclasses.replace(job)
        return self._load(job_id)

    def close(self) -> None:
        """ワーカーを止める（実行中のジョブの完了を待つ）。"""
        worker = self._worker
        if worker is not None:
            self._queue.put(None)
            worker.join(timeout=10)

    # ------------------------------------------------------------ worker
    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            job_id, fn = item
            try:
                self._run(job_id, fn)
            except Exception:  # noqa: BLE001 - ワーカーは落とさない
                logger.exception("job bookkeeping failed: %s", job_id)

    def _run(self, job_id: str, fn: JobFn) -> None:
        with self._lock:
            job = self._active[job_id]
            job.state, job.started_at = "running", _now()
            self._save(job)

        def on_progress(done: int, total: int, phase: str) -> None:
            with self._lock:
                job.done, job.total, job.phase = done, total, phase
                now = time.monotonic()
                if now - self._last_flush.get(job_id, 0.0) >= self._flush_interval:
                    self._save(job)

        result: dict[str, Any] | None = None
        error: dict[str, str] | None = None
        try:
            result = fn(on_progress)
            json.dumps(result, default=str)
        except AppError as e:
            error = {"code": e.code, "message": e.message}
        except Exception as e:  # noqa: BLE001
            logger.exception("job failed: %s (%s)", job_id, job.kind)
            error = {"code": "JOB_FAILED", "message": str(e) or type(e).__name__}
        with self._lock:
            job.finished_at = _now()
            if error is None:
                job.state, job.result = "succeeded", result
            else:
                job.state, job.error = "failed", error
            self._save(job)
            del self._active[job_id]
            self._last_flush.pop(job_id, None)

    # ------------------------------------------------------------ db
    def _fail_interrupted(self) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET state='failed', error_code='JOB_FAILED', error_message=?, "
                "finished_at=? WHERE state IN ('queued','running')",
                (INTERRUPTED_MESSAGE, _iso(_now())),
            )

    def _save(self, job: JobInfo) -> None:
        """呼び出し側が self._lock を持つ。"""
        self._last_flush[job.id] = time.monotonic()
        result_json = (
            json.dumps(job.result, ensure_ascii=False, default=str)
            if job.result is not None
            else None
        )
        err = job.error or {}
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT INTO jobs(id, kind, state, done, total, phase, error_code, error_message,"
                " result_json, created_at, started_at, finished_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(id) DO UPDATE SET state=excluded.state, done=excluded.done,"
                " total=excluded.total, phase=excluded.phase, error_code=excluded.error_code,"
                " error_message=excluded.error_message, result_json=excluded.result_json,"
                " started_at=excluded.started_at, finished_at=excluded.finished_at",
                (
                    job.id,
                    job.kind,
                    job.state,
                    job.done,
                    job.total,
                    job.phase,
                    err.get("code"),
                    err.get("message"),
                    result_json,
                    _iso(job.created_at),
                    _iso(job.started_at),
                    _iso(job.finished_at),
                ),
            )

    def _load(self, job_id: str) -> JobInfo | None:
        with self._db.connect() as conn:
            row: Row | None = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        return JobInfo(
            id=row["id"],
            kind=row["kind"],
            state=row["state"],
            done=row["done"],
            total=row["total"],
            phase=row["phase"],
            error=(
                {"code": row["error_code"], "message": row["error_message"] or ""}
                if row["error_code"]
                else None
            ),
            result=json.loads(row["result_json"]) if row["result_json"] else None,
            created_at=_parse(row["created_at"]),
            started_at=_parse(row["started_at"]),
            finished_at=_parse(row["finished_at"]),
        )


def _now() -> datetime:
    return datetime.now(UTC)
