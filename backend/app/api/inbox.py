"""受信箱 API（所有 TD）。一覧は PredictionReader から候補・フラグを付け、絞り込み・並び替え・ページングする。"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.api import unique_id
from app.contracts.api_models import (
    InboxListResponse,
    ItemStatus,
    RescanResponse,
    SortKey,
    UploadResponse,
    UploadResult,
)
from app.contracts.errors import AppError
from app.deps import Container, get_container
from app.store.inbox import InboxStore, ListQuery

router = APIRouter(prefix="/api", tags=["inbox"], generate_unique_id_function=unique_id)

MAX_PAGE_SIZE = 5000  # フロントが一括取得して仮想化するため大きめに許可する


def get_inbox_store(c: Container = Depends(get_container)) -> InboxStore:
    return InboxStore(c.db, c.settings, c.path_guard)


@router.get("/inbox", response_model=InboxListResponse)
def list_inbox(
    c: Container = Depends(get_container),
    status: ItemStatus | None = None,
    flag: str | None = None,
    target: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    sort: SortKey = "score_desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int | None, Query(ge=1, le=MAX_PAGE_SIZE)] = None,
) -> InboxListResponse:
    size = page_size or min(c.settings.page_size, MAX_PAGE_SIZE)
    store = InboxStore(c.db, c.settings, c.path_guard)
    result = store.list_items(
        c.prediction_reader,
        ListQuery(status, flag, target, min_score, max_score, sort, page, size),
    )
    return InboxListResponse(
        items=result.items,
        total=result.total,
        page=page,
        page_size=size,
        counts=result.counts,
    )


@router.post("/inbox/upload", response_model=UploadResponse)
def upload_images(
    files: list[UploadFile] = File(...), store: InboxStore = Depends(get_inbox_store)
) -> UploadResponse:
    results: list[UploadResult] = []
    for f in files:
        name = f.filename or "unnamed"
        try:
            out = store.add_upload(name, f.file)
            results.append(
                UploadResult(
                    filename=name, ok=True, item_id=out.item_id, stored_filename=out.stored_filename
                )
            )
        except AppError as e:
            results.append(UploadResult(filename=name, ok=False, code=e.code, message=e.message))
        except OSError as e:
            results.append(
                UploadResult(filename=name, ok=False, code="INTERNAL", message=str(e.strerror or e))
            )
    return UploadResponse(results=results)


@router.post("/inbox/rescan", response_model=RescanResponse)
def rescan_inbox(store: InboxStore = Depends(get_inbox_store)) -> RescanResponse:
    added, removed = store.sync()
    return RescanResponse(added=added, removed=removed, total=store.count_active())
