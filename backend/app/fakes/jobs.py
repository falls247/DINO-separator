"""InlineJobRunner：submit の中で即時実行し、JobInfo を記録する。"""

from __future__ import annotations

import threading
from datetime import UTC, datetime

from app.contracts.errors import AppError
from app.contracts.types import JobFn, JobInfo, ProgressDetail

_EPOCH = datetime(2026, 1, 1, tzinfo=UTC)


class InlineJobRunner:
    def __init__(self) -> None:
        self._jobs: dict[str, JobInfo] = {}
        self._lock = threading.Lock()
        self._seq = 0
        self.progress_log: dict[str, list[tuple[int, int, str]]] = {}
        self.detail_log: dict[str, list[ProgressDetail | None]] = {}

    def submit(self, kind: str, fn: JobFn) -> str:
        with self._lock:
            for job in self._jobs.values():
                if job.kind == kind and job.state in ("queued", "running"):
                    return job.id
            self._seq += 1
            job = JobInfo(id=f"job_{self._seq:04d}", kind=kind, created_at=_EPOCH)
            self._jobs[job.id] = job
            self.progress_log[job.id] = []
            self.detail_log[job.id] = []
        job.state = "running"
        job.started_at = _EPOCH

        def on_progress(
            done: int, total: int, phase: str, detail: ProgressDetail | None = None
        ) -> None:
            job.done, job.total, job.phase, job.detail = done, total, phase, detail
            self.progress_log[job.id].append((done, total, phase))
            self.detail_log[job.id].append(detail)

        try:
            job.result = fn(on_progress)
            job.state = "succeeded"
        except AppError as e:
            job.state, job.error = "failed", {"code": e.code, "message": e.message}
        except Exception as e:  # noqa: BLE001
            job.state, job.error = "failed", {"code": "JOB_FAILED", "message": str(e)}
        job.finished_at = _EPOCH
        return job.id

    def get(self, job_id: str) -> JobInfo | None:
        return self._jobs.get(job_id)

    def latest_finished(self, kind: str) -> JobInfo | None:
        done = [j for j in self._jobs.values() if j.kind == kind and j.state in ("succeeded", "failed")]
        return done[-1] if done else None

    def mark_seen(self, job_id: str) -> JobInfo | None:
        job = self._jobs.get(job_id)
        if job is not None and job.state in ("succeeded", "failed"):
            job.seen = True
        return job

    def cancel(self, job_id: str) -> JobInfo | None:
        return self._jobs.get(job_id)  # submit の中で終わるので、中止できるジョブはない

    def active(self) -> list[JobInfo]:
        return [j for j in self._jobs.values() if j.state in ("queued", "running")]
