"""画像配信 API（所有 TD）。ID（受信箱の item_id）指定のみ。パス指定は受け付けない。"""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response
from fastapi.responses import FileResponse

from app.api import unique_id
from app.contracts.errors import AppError
from app.deps import Container, get_container
from app.store.fsops import sha256_file
from app.store.operations import FileOperations
from app.store.thumbs import get_thumbnail

router = APIRouter(prefix="/api", tags=["images"], generate_unique_id_function=unique_id)

_IMG: dict[int | str, dict[str, Any]] = {
    200: {"content": {"image/webp": {}, "image/*": {}}, "description": "画像"}
}
CACHE_CONTROL = "private, max-age=3600"


def _not_modified(request: Request, etag: str) -> bool:
    return request.headers.get("if-none-match") == etag


@router.get("/images/{item_id}/thumb", response_class=Response, responses=_IMG)
def read_thumbnail(
    item_id: str, request: Request, c: Container = Depends(get_container)
) -> Response:
    ops = FileOperations(c.db, c.settings, c.path_guard)
    path, sha = ops.current_location(item_id)
    sha = sha or sha256_file(path)
    etag = f'"{sha}-t"'
    headers = {"Cache-Control": CACHE_CONTROL, "ETag": etag}
    if _not_modified(request, etag):
        return Response(status_code=304, headers=headers)
    thumb = get_thumbnail(path, sha, c.settings.data_dir)
    return FileResponse(thumb, media_type="image/webp", headers=headers)


@router.get("/images/{item_id}/full", response_class=Response, responses=_IMG)
def read_full_image(
    item_id: str, request: Request, c: Container = Depends(get_container)
) -> Response:
    ops = FileOperations(c.db, c.settings, c.path_guard)
    path, sha = ops.current_location(item_id)
    media = mimetypes.guess_type(path.name)[0]
    if media is None or not media.startswith("image/"):
        raise AppError("INVALID_IMAGE", f"unsupported image type: {path.name}")
    st = path.stat()
    etag = f'"{sha or f"{st.st_size}-{st.st_mtime_ns}"}-f"'
    headers = {"Cache-Control": CACHE_CONTROL, "ETag": etag}
    if _not_modified(request, etag):
        return Response(status_code=304, headers=headers)
    return FileResponse(path, media_type=media, headers=headers)


_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


@router.get("/library/images/{sha256}/thumb", response_class=Response, responses=_IMG)
def read_library_thumbnail(
    sha256: str, request: Request, c: Container = Depends(get_container)
) -> Response:
    """学習画像（正解ルート配下）のサムネイル。分類結果の「似ている学習画像」に使う。"""
    sha = sha256.lower()
    if not _SHA_RE.match(sha):
        raise AppError("INVALID_IMAGE", "invalid sha256")
    etag = f'"{sha}-t"'
    headers = {"Cache-Control": CACHE_CONTROL, "ETag": etag}
    if _not_modified(request, etag):
        return Response(status_code=304, headers=headers)
    root = c.settings.library_root.resolve()
    with c.db.connect() as conn:
        rows = conn.execute("SELECT path FROM images WHERE sha256=?", (sha,)).fetchall()
    for r in rows:
        path = Path(r["path"])
        try:
            ok = path.is_file() and path.resolve().is_relative_to(root)
        except OSError:
            ok = False
        if ok:
            thumb = get_thumbnail(path, sha, c.settings.data_dir)
            return FileResponse(thumb, media_type="image/webp", headers=headers)
    raise AppError("NOT_FOUND", f"image not found: {sha}")
