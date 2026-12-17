"""ジョブ API（所有 TA）。SSE は接続時に1件、以降は変化時に最短 200ms 間隔で送り、終了状態で閉じる。"""

from __future__ import annotations

import asyncio
import dataclasses
from collections.abc import AsyncIterator

import anyio.to_thread
from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.api import unique_id
from app.contracts.api_models import (
    JobError,
    JobKindName,
    JobProgress,
    JobProgressDetail,
    JobResponse,
)
from app.contracts.errors import AppError
from app.contracts.interfaces import JobRunner
from app.contracts.types import JobInfo
from app.deps import get_job_runner

router = APIRouter(prefix="/api", tags=["jobs"], generate_unique_id_function=unique_id)


def job_to_response(job: JobInfo) -> JobResponse:
    return JobResponse.model_validate(
        {
            "id": job.id,
            "kind": job.kind,
            "state": job.state,
            "progress": JobProgress(
                done=job.done,
                total=job.total,
                phase=job.phase,
                detail=(
                    JobProgressDetail.model_validate(dataclasses.asdict(job.detail))
                    if job.detail is not None
                    else None
                ),
            ),
            "cancel_requested": job.cancel_requested,
            "error": JobError.model_validate(job.error) if job.error else None,
            "result": job.result,
            "seen": job.seen,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
    )


SSE_INTERVAL_SEC = 0.2
_TERMINAL = ("succeeded", "failed")


def _get_job(runner: JobRunner, job_id: str) -> JobInfo:
    job = runner.get(job_id)
    if job is None:
        raise AppError("NOT_FOUND", f"job not found: {job_id}")
    return job


@router.get("/jobs", response_model=list[JobResponse])
def list_active_jobs(
    kind: JobKindName | None = None, runner: JobRunner = Depends(get_job_runner)
) -> list[JobResponse]:
    """実行中・待機中のジョブだけを返す（終わったジョブは返さない）。kind で絞り込める。"""
    return [job_to_response(j) for j in runner.active() if kind is None or j.kind == kind]


@router.get("/jobs/latest", response_model=JobResponse | None)
def read_latest_finished_job(
    kind: JobKindName, runner: JobRunner = Depends(get_job_runner)
) -> JobResponse | None:
    """kind ごとの直近の終了ジョブ（成功・失敗・中止・再起動による中断）。なければ null。"""
    job = runner.latest_finished(kind)
    return job_to_response(job) if job is not None else None


@router.post("/jobs/{job_id}/seen", response_model=JobResponse)
def mark_job_seen(job_id: str, runner: JobRunner = Depends(get_job_runner)) -> JobResponse:
    """終わったジョブの結果を表示済みにする（冪等）。実行中・待機中のジョブは変えない。"""
    job = runner.mark_seen(job_id)
    if job is None:
        raise AppError("NOT_FOUND", f"job not found: {job_id}")
    return job_to_response(job)


@router.get("/jobs/{job_id}", response_model=JobResponse)
def read_job(job_id: str, runner: JobRunner = Depends(get_job_runner)) -> JobResponse:
    return job_to_response(_get_job(runner, job_id))


@router.post("/jobs/{job_id}/cancel", response_model=JobResponse)
def cancel_job(job_id: str, runner: JobRunner = Depends(get_job_runner)) -> JobResponse:
    """中止を求める。待機中はその場で、実行中は次の区切り（進捗の報告）で failed（JOB_CANCELLED）になる。
    終わったジョブはそのまま返す。"""
    job = runner.cancel(job_id)
    if job is None:
        raise AppError("NOT_FOUND", f"job not found: {job_id}")
    return job_to_response(job)


@router.get(
    "/jobs/{job_id}/events",
    response_class=EventSourceResponse,
    responses={
        200: {
            "description": "SSE。イベント名は job、data は JobResponse の JSON",
            "content": {"text/event-stream": {}},
        }
    },
)
async def stream_job_events(
    job_id: str, runner: JobRunner = Depends(get_job_runner)
) -> EventSourceResponse:
    job = await anyio.to_thread.run_sync(_get_job, runner, job_id)

    async def events() -> AsyncIterator[dict[str, str]]:
        current: JobInfo | None = job
        last = ""
        while current is not None:
            data = job_to_response(current).model_dump_json()
            if data != last:
                last = data
                yield {"event": "job", "data": data}
            if current.state in _TERMINAL:
                return
            await asyncio.sleep(SSE_INTERVAL_SEC)
            current = await anyio.to_thread.run_sync(runner.get, job_id)

    return EventSourceResponse(events())
