"""受信箱 API（所有 TD）。T0 時点は InboxIndex・PredictionReader（フェイク）から一覧を組み立てる。"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, UploadFile

from app.api import unique_id
from app.contracts.api_models import (
    CandidateOut,
    InboxCounts,
    InboxItem,
    InboxListResponse,
    ItemStatus,
    RescanResponse,
    SortKey,
    UploadResponse,
    UploadResult,
)
from app.contracts.interfaces import InboxIndex, PredictionReader, Settings
from app.deps import get_inbox_index, get_prediction_reader, get_settings
from app.fakes.files import FakeInboxIndex

router = APIRouter(prefix="/api", tags=["inbox"], generate_unique_id_function=unique_id)

_ADDED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)


@router.get("/inbox", response_model=InboxListResponse)
def list_inbox(
    inbox: InboxIndex = Depends(get_inbox_index),
    reader: PredictionReader = Depends(get_prediction_reader),
    settings: Settings = Depends(get_settings),
    status: ItemStatus | None = None,
    flag: str | None = None,
    target: str | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    sort: SortKey = "score_desc",
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int | None, Query(ge=1)] = None,
) -> InboxListResponse:
    # T0 はフィルタ・ソートを行わない（TD が実装する）。フェイクの状態をそのまま返す。
    ids = sorted(inbox.active_item_ids())
    preds = reader.get_many(ids)
    states = inbox.status if isinstance(inbox, FakeInboxIndex) else {}
    reasons = inbox.hold_reason if isinstance(inbox, FakeInboxIndex) else {}
    refs = inbox.items if isinstance(inbox, FakeInboxIndex) else {}
    items: list[InboxItem] = []
    counts = {"unclassified": 0, "predicted": 0, "held": 0}
    for i in ids:
        st = states.get(i, "predicted")
        counts[st] += 1
        p = preds[i]
        items.append(
            InboxItem.model_validate(
                {
                    "id": i,
                    "filename": refs[i].abs_path.name if i in refs else f"{i}.png",
                    "width": 1200,
                    "height": 1800,
                    "size_bytes": 123456,
                    "status": st,
                    "hold_reason": reasons.get(i),
                    "flags": sorted(p.flags),
                    "candidates": [CandidateOut(**vars(c)) for c in p.candidates],
                    "model_version": p.model_version,
                    "stale": p.stale,
                    "added_at": _ADDED_AT,
                }
            )
        )
    size = page_size or settings.page_size
    return InboxListResponse(
        items=items, total=len(items), page=page, page_size=size, counts=InboxCounts(**counts)
    )


@router.post("/inbox/upload", response_model=UploadResponse)
def upload_images(files: list[UploadFile] = File(...)) -> UploadResponse:
    return UploadResponse(
        results=[
            UploadResult(
                filename=f.filename or "unnamed",
                ok=True,
                item_id=f"itm_up{n:04d}",
                stored_filename=f.filename or "unnamed",
            )
            for n, f in enumerate(files, 1)
        ]
    )


@router.post("/inbox/rescan", response_model=RescanResponse)
def rescan_inbox(inbox: InboxIndex = Depends(get_inbox_index)) -> RescanResponse:
    return RescanResponse(added=0, removed=0, total=len(inbox.active_item_ids()))
