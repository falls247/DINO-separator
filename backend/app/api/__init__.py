"""外部 API のルーター群。各ファイルの所有トラックは 00-overview.md 5節。"""

from typing import Any

from fastapi.routing import APIRoute

from app.contracts.api_models import ErrorResponse

ERROR_RESPONSES: dict[int | str, dict[str, Any]] = {
    status: {"model": ErrorResponse, "description": desc}
    for status, desc in (
        (400, "入力が不正、またはパスが範囲外"),
        (404, "対象が存在しない"),
        (409, "状態が合わない（MODEL_NOT_READY、UNKNOWN_DEST_NOT_SET、UNDO_NOT_POSSIBLE）"),
        (413, "ファイルが大きすぎる"),
        (422, "入力検証エラー（VALIDATION_ERROR）、学習データ不足（NOT_ENOUGH_DATA）"),
        (500, "想定外のエラー"),
    )
}
"""全ルート共通のエラー応答。本文はすべて {code, message}。"""


def unique_id(route: APIRoute) -> str:
    """OpenAPI の operationId をビュー関数名にする（フロントの生成型で使う名前）。"""
    return route.name
