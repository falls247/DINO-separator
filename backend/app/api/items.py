"""選別 API（所有 TD）。T0 時点は成功したことにしてサンプル応答を返す（ファイルは動かさない）。"""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, Query

from app.api import unique_id
from app.contracts.api_models import (
    ItemActionResult,
    ItemActionsRequest,
    ItemActionsResponse,
    Operation,
    OperationsResponse,
    UndoResponse,
)
from app.contracts.errors import AppError

router = APIRouter(prefix="/api", tags=["items"], generate_unique_id_function=unique_id)

_AT = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)


def _sample_operation(op_id: str = "op_0001", undone: bool = False) -> Operation:
    return Operation(
        id=op_id,
        created_at=_AT,
        type="save",
        item_id="itm_0001",
        filename="a.png",
        src_filename="a.png",
        dest_area="library",
        dest_path="分類対象A/サブX/a.png",
        undone=undone,
        undone_at=_AT if undone else None,
    )


@router.post("/items/actions", response_model=ItemActionsResponse)
def run_item_actions(body: ItemActionsRequest) -> ItemActionsResponse:
    results: list[ItemActionResult] = []
    for n, a in enumerate(body.actions, 1):
        if a.type in ("save", "save_unknown"):
            results.append(
                ItemActionResult(
                    item_id=a.item_id,
                    ok=True,
                    operation_id=f"op_{n:04d}",
                    dest_path=a.dest_path or "unknown/a.png",
                )
            )
        else:
            results.append(ItemActionResult(item_id=a.item_id, ok=True))
    return ItemActionsResponse(results=results)


@router.get("/operations", response_model=OperationsResponse)
def list_operations(
    page: int = Query(1, ge=1), page_size: int = Query(50, ge=1)
) -> OperationsResponse:
    return OperationsResponse(items=[_sample_operation()], total=1)


@router.post("/operations/{operation_id}/undo", response_model=UndoResponse)
def undo_operation(operation_id: str) -> UndoResponse:
    if not operation_id.startswith("op_"):
        raise AppError("NOT_FOUND", f"operation not found: {operation_id}")
    return UndoResponse(
        operation=_sample_operation(operation_id, undone=True),
        item_id="itm_0001",
        restored_filename="a.png",
    )
