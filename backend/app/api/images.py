"""画像配信 API（所有 TD）。T0 時点は単色の PNG を返す。レスポンスはバイナリのためモデルなし。"""

from __future__ import annotations

import io
from typing import Any

from fastapi import APIRouter, Response
from PIL import Image

from app.api import unique_id

router = APIRouter(prefix="/api", tags=["images"], generate_unique_id_function=unique_id)

_PNG: dict[int | str, dict[str, Any]] = {
    200: {"content": {"image/png": {}}, "description": "PNG（T0 はダミー画像）"}
}


def _png(size: tuple[int, int]) -> Response:
    buf = io.BytesIO()
    Image.new("RGB", size, (128, 160, 200)).save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@router.get("/images/{item_id}/thumb", response_class=Response, responses=_PNG)
def read_thumbnail(item_id: str) -> Response:
    return _png((64, 96))


@router.get("/images/{item_id}/full", response_class=Response, responses=_PNG)
def read_full_image(item_id: str) -> Response:
    return _png((256, 384))
