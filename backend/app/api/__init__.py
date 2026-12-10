"""外部 API のルーター群。各ファイルの所有トラックは 00-overview.md 5節。"""

from fastapi.routing import APIRoute


def unique_id(route: APIRoute) -> str:
    """OpenAPI の operationId をビュー関数名にする（フロントの生成型で使う名前）。"""
    return route.name
