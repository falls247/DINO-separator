"""選別 API（所有 TD）。保存・該当なし保存・保留と、操作履歴・取り消し。1件ごとに成否を返し、失敗しても他は続ける。"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query

from app.api import unique_id
from app.contracts.api_models import (
    ItemActionResult,
    ItemActionsRequest,
    ItemActionsResponse,
    OperationsResponse,
    UndoResponse,
)
from app.contracts.errors import AppError
from app.deps import Container, get_container
from app.store.operations import FileOperations, MoveOutcome

router = APIRouter(prefix="/api", tags=["items"], generate_unique_id_function=unique_id)
log = logging.getLogger(__name__)


def get_file_operations(c: Container = Depends(get_container)) -> FileOperations:
    return FileOperations(c.db, c.settings, c.path_guard)


@router.post("/items/actions", response_model=ItemActionsResponse)
def run_item_actions(
    body: ItemActionsRequest,
    c: Container = Depends(get_container),
    ops: FileOperations = Depends(get_file_operations),
) -> ItemActionsResponse:
    results: list[ItemActionResult] = []
    for a in body.actions:
        try:
            moved: MoveOutcome | None = None
            if a.type == "save":
                if not a.dest_path:
                    raise AppError("VALIDATION_ERROR", "dest_path is required for save")
                moved = ops.save(a.item_id, a.dest_path)
            elif a.type == "save_unknown":
                moved = ops.save_unknown(a.item_id)
            elif a.type == "hold":
                ops.hold(a.item_id)
            else:
                ops.unhold(a.item_id, c.prediction_reader)
            results.append(
                ItemActionResult(
                    item_id=a.item_id,
                    ok=True,
                    operation_id=moved.operation_id if moved else None,
                    dest_path=moved.dest_path if moved else None,
                )
            )
        except AppError as e:
            results.append(
                ItemActionResult(item_id=a.item_id, ok=False, code=e.code, message=e.message)
            )
        except Exception:
            log.exception("item action failed: %s %s", a.type, a.item_id)
            results.append(
                ItemActionResult(
                    item_id=a.item_id, ok=False, code="INTERNAL", message="action failed"
                )
            )
    return ItemActionsResponse(results=results)


@router.get("/operations", response_model=OperationsResponse)
def list_operations(
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    ops: FileOperations = Depends(get_file_operations),
) -> OperationsResponse:
    return ops.list_operations(page, page_size)


@router.post("/operations/{operation_id}/undo", response_model=UndoResponse)
def undo_operation(
    operation_id: str,
    c: Container = Depends(get_container),
    ops: FileOperations = Depends(get_file_operations),
) -> UndoResponse:
    return ops.undo(operation_id, c.prediction_reader)
