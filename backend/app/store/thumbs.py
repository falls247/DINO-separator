"""サムネイル生成とキャッシュ（TD）。長辺 320px の WebP を data_dir/thumbs/ に内容ハッシュで保存する。"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageOps

from app.contracts.errors import AppError
from app.store.fsops import open_reserved, remove_file_safely, reserve_name

THUMB_SIDE = 320
THUMB_VERSION = 1  # 生成方法を変えたら上げる（キャッシュ名に入る）


def thumb_cache_path(data_dir: Path, sha256: str) -> Path:
    return data_dir / "thumbs" / sha256[:2] / f"{sha256}.v{THUMB_VERSION}.webp"


def get_thumbnail(src: Path, sha256: str, data_dir: Path) -> Path:
    """キャッシュのパスを返す。なければ作る（EXIF の回転を反映）。画像が読めなければ INVALID_IMAGE。"""
    cache = thumb_cache_path(data_dir, sha256)
    if cache.is_file():
        return cache
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(src) as opened:
            opened.draft("RGB", (THUMB_SIDE * 2, THUMB_SIDE * 2))  # JPEG は縮小デコードで速くする
            rotated = ImageOps.exif_transpose(opened)
            rotated.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.Resampling.LANCZOS)
            has_alpha = rotated.mode in ("RGBA", "LA") or "transparency" in rotated.info
            im = rotated.convert("RGBA" if has_alpha else "RGB")
            res = reserve_name(cache.parent, f".tmp-{cache.name}")
            try:
                with open_reserved(res) as out:
                    im.save(out, format="WEBP", quality=82)
                os.replace(res.path, cache)  # 上書きされるのはキャッシュだけ（ユーザーのファイルではない）
            except BaseException:
                remove_file_safely(res.path, own=res)
                raise
    except AppError:
        raise
    except Exception as e:
        raise AppError("INVALID_IMAGE", f"cannot create thumbnail: {e}") from e
    return cache
