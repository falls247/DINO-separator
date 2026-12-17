"""JobRunner の実装（TA 所有）。ワーカースレッド1本で直列実行し、状態を jobs テーブルに永続化する。

- 実行中ジョブの状態・進捗はメモリが正。DB へは状態遷移時と、進捗は flush_interval 秒に1回
- 生成時に queued・running の行を failed（JOB_FAILED、再起動による中断）にする
- 同じ kind が queued・running なら既存 ID を返す
- 中止（cancel）は協調的に行う。running のジョブは次に進捗を報告したときに AppError(JOB_CANCELLED) で
  止める。ジョブ関数は進捗を区切りごとに報告するだけでよく、それまでに書いた結果（ハッシュ・特徴）は残る
- 進捗の速度と残り時間（ProgressDetail.rate・eta_s）は、直近 RATE_WINDOW_SEC 秒の区間から出す
"""

from __future__ import annotations

import dataclasses
import json
import logging
import queue
import threading
import time
import uuid
from collections import deque
from datetime import UTC, datetime
from sqlite3 import Row
from typing import Any

from app.contracts.errors import AppError
from app.contracts.types import JobFn, JobInfo, ProgressDetail, RateUnit
from app.store.db import Database

logger = logging.getLogger("dino.jobs")

INTERRUPTED_MESSAGE = "interrupted by server restart"
CANCELLED_MESSAGE = "cancelled by user"
# 速度は直近の区間で出す（立ち上がりのモデル読み込みや、OOM でバッチを半分にしたあとの変化を早く反映する）
RATE_WINDOW_SEC = 30.0
RATE_MIN_SPAN_SEC = 2.0


def _work(
    done: int, total: int, detail: ProgressDetail | None
) -> tuple[str, RateUnit, int, int | None]:
    """速度を測る基準、単位、済んだ量、残りの量（不明なら None）。キャッシュ済みは速度にも残りにも入れない。"""
    if detail is None:
        return "done", "items", done, (total - done) if total > 0 else None
    if detail.bytes_total > 0:
        return "bytes", "bytes", detail.bytes_done, detail.bytes_total - detail.bytes_done
    n = detail.computed + detail.failed
    if detail.todo is not None:
        return "todo", "items", n, detail.todo - n
    # todo が未確定（キャッシュ済みを数えている途中、分類の塊ごと）。速度は計算した枚数だけで測り、
    # 残りは残りの全枚数で見積もる（キャッシュ済みが残っていれば長めに出る）
    return "work", "items", n, (total - done) if total > 0 else None


class _RateMeter:
    """済んだ量の増え方から速度と残り時間を出す。基準が変わるか量が減ったら測り直す。

    段階が変わっても基準が同じなら続けて測る（分類は extract と predict を交互に繰り返す）。
    """

    def __init__(self) -> None:
        self._basis: str | None = None
        self._last = 0
        self._samples: deque[tuple[float, int]] = deque()

    def measure(
        self, now: float, done: int, total: int, detail: ProgressDetail | None
    ) -> tuple[RateUnit, float | None, float | None]:
        basis, unit, work, remaining = _work(done, total, detail)
        if basis != self._basis or work < self._last:
            self._basis = basis
            self._samples.clear()
        elif work > self._last:
            # 量が増えた時点だけを記録する。最初の記録は測り直してから最初に増えた時点なので、
            # それまでの待ち（モデルの読み込み、キャッシュ済みの確認）は速度に入らない
            self._samples.append((now, work))
        self._last = work
        while len(self._samples) > 2 and now - self._samples[1][0] > RATE_WINDOW_SEC:
            self._samples.popleft()
        if len(self._samples) < 2 or now - self._samples[0][0] < RATE_MIN_SPAN_SEC:
            return unit, None, None
        t0, w0 = self._samples[0]
        rate = (work - w0) / (now - t0)
        if rate <= 0:
            return unit, None, None
        return unit, rate, (remaining / rate if remaining is not None else None)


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
            try:
                self._save(job)
            except Exception:
                del self._active[job.id]  # 実行されない queued の行を残さない
                self._last_flush.pop(job.id, None)
                raise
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

    def active(self) -> list[JobInfo]:
        with self._lock:
            jobs = [dataclasses.replace(j) for j in self._active.values()]
        return sorted(jobs, key=lambda j: j.created_at or _now())

    def latest_finished(self, kind: str) -> JobInfo | None:
        with self._db.connect() as conn:
            row: Row | None = conn.execute(
                "SELECT * FROM jobs WHERE kind=? AND state IN ('succeeded','failed')"
                " ORDER BY finished_at DESC, created_at DESC LIMIT 1",
                (kind,),
            ).fetchone()
        return self._from_row(row) if row is not None else None

    def mark_seen(self, job_id: str) -> JobInfo | None:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE jobs SET seen_at=? WHERE id=? AND seen_at IS NULL"
                " AND state IN ('succeeded','failed')",
                (_iso(_now()), job_id),
            )
        return self.get(job_id)

    def cancel(self, job_id: str) -> JobInfo | None:
        with self._lock:
            job = self._active.get(job_id)
            if job is None:
                pass  # 終わったジョブ・ないジョブは下で DB から返す
            elif job.state == "queued":
                job.state, job.finished_at = "failed", _now()
                job.error = {"code": "JOB_CANCELLED", "message": CANCELLED_MESSAGE}
                self._save(job)
                del self._active[job_id]  # ワーカーは取り出したときに飛ばす
                return dataclasses.replace(job)
            else:
                job.cancel_requested = True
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
            job = self._active.get(job_id)
            if job is None:
                return  # 待機中に中止された
            job.state, job.started_at = "running", _now()
            self._save_quietly(job)

        meter = _RateMeter()

        def on_progress(
            done: int, total: int, phase: str, detail: ProgressDetail | None = None
        ) -> None:
            now = time.monotonic()
            unit, rate, eta = meter.measure(now, done, total, detail)
            with self._lock:
                job.done, job.total, job.phase = done, total, phase
                # 速度と残り時間は、内訳を渡された段階（scan・extract・分類）だけに付ける
                job.detail = (
                    dataclasses.replace(detail, rate=rate, rate_unit=unit, eta_s=eta)
                    if detail is not None
                    else None
                )
                if now - self._last_flush.get(job_id, 0.0) >= self._flush_interval:
                    self._save_quietly(job)
                cancelled = job.cancel_requested
            if cancelled:
                raise AppError("JOB_CANCELLED", CANCELLED_MESSAGE)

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
            # 保存に失敗しても _active から外す（残すと同じ kind を投入できない）
            self._save_quietly(job)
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

    def _save_quietly(self, job: JobInfo) -> None:
        """実行中のジョブの保存。DB の一時的な失敗ではジョブを落とさない（メモリが正で、次の保存で追いつく）。"""
        try:
            self._save(job)
        except Exception:  # noqa: BLE001
            logger.warning("job save failed (will retry later): %s", job.id, exc_info=True)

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
        return self._from_row(row) if row is not None else None

    @staticmethod
    def _from_row(row: Row) -> JobInfo:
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
            seen=row["seen_at"] is not None,
            created_at=_parse(row["created_at"]),
            started_at=_parse(row["started_at"]),
            finished_at=_parse(row["finished_at"]),
        )


def _now() -> datetime:
    return datetime.now(UTC)
