"""ジョブ API（所有 TA）。T0 時点は JobRunner の記録を返す。SSE は現在の状態を1件送って閉じる。"""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends
from sse_starlette.sse import EventSourceResponse

from app.api import unique_id
from app.contracts.api_models import JobError, JobProgress, JobResponse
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
            "progress": JobProgress(done=job.done, total=job.total, phase=job.phase),
            "error": JobError.model_validate(job.error) if job.error else None,
            "result": job.result,
            "created_at": job.created_at,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
        }
    )


def _get_job(runner: JobRunner, job_id: str) -> JobInfo:
    job = runner.get(job_id)
    if job is None:
        raise AppError("NOT_FOUND", f"job not found: {job_id}")
    return job


@router.get("/jobs/{job_id}", response_model=JobResponse)
def read_job(job_id: str, runner: JobRunner = Depends(get_job_runner)) -> JobResponse:
    return job_to_response(_get_job(runner, job_id))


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
def stream_job_events(
    job_id: str, runner: JobRunner = Depends(get_job_runner)
) -> EventSourceResponse:
    job = _get_job(runner, job_id)

    async def events() -> AsyncIterator[dict[str, str]]:
        yield {"event": "job", "data": job_to_response(job).model_dump_json()}

    return EventSourceResponse(events())
