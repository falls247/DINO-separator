"""TD のファイル操作の土台。ユーザーのファイルに触れる処理はここに集約する。

安全上の不変条件：
- 既存ファイルを上書きしない。保存先の名前は O_EXCL で予約してから使う（確認と作成を分けない）
- ファイルを削除してよいのは `remove_file_safely` だけ（TD-10）。他のモジュールは unlink・remove・rmtree を使わない
- `os.replace` で上書きされるのは、自分で予約した空ファイルだけ
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import os
import shutil
import stat
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from PIL import Image

from app.contracts.errors import AppError

IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"})
FORMAT_BY_EXT = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".webp": "WEBP",
    ".gif": "GIF",
    ".bmp": "BMP",
}
ALLOWED_FORMATS = frozenset(FORMAT_BY_EXT.values())
CHUNK = 1024 * 1024
MAX_SUFFIX = 10_000

FILE_LOCK = threading.RLock()
"""受信箱の同期・移動・取り消し・アップロードを直列化する（単一利用者のローカルアプリ前提）。"""


def is_hidden(name: str) -> bool:
    return name.startswith(".")


def has_image_ext(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def regular_stat(path: Path) -> os.stat_result | None:
    """通常ファイル（シンボリックリンクでない）なら lstat の結果、そうでなければ None。"""
    try:
        st = os.lstat(path)
    except OSError:
        return None
    return st if stat.S_ISREG(st.st_mode) else None


@dataclass(frozen=True)
class ImageHeader:
    width: int
    height: int
    format: str


def read_image_header(path: Path) -> ImageHeader:
    """Pillow でヘッダーだけ読む。EXIF の回転（5〜8）は幅・高さに反映する。読めなければ ValueError。"""
    try:
        with Image.open(path) as im:
            fmt = im.format or ""
            w, h = im.size
            orientation = im.getexif().get(0x0112, 1)
    except Exception as e:  # Pillow は形式ごとに多様な例外を投げる
        raise ValueError(f"cannot read image: {e}") from e
    if fmt not in ALLOWED_FORMATS:
        raise ValueError(f"unsupported image format: {fmt or 'unknown'}")
    if orientation in (5, 6, 7, 8):
        w, h = h, w
    if w <= 0 or h <= 0:
        raise ValueError("invalid image size")
    return ImageHeader(w, h, fmt)


# ------------------------------------------------------------------ 名前の予約
@dataclass(frozen=True)
class Reservation:
    path: Path
    dev: int
    ino: int


def numbered_name(filename: str, n: int) -> str:
    if n == 0:
        return filename
    p = Path(filename)
    return f"{p.stem} ({n}){p.suffix}"


def reserve_name(dest_dir: Path, filename: str) -> Reservation:
    """dest_dir 内に未使用の名前を O_EXCL で作って予約する。同名があれば `name (1).ext` と連番を付ける。"""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    for n in range(MAX_SUFFIX):
        path = dest_dir / numbered_name(filename, n)
        try:
            fd = os.open(path, flags, 0o644)
        except FileExistsError:
            continue
        try:
            st = os.fstat(fd)
        finally:
            os.close(fd)
        return Reservation(path, st.st_dev, st.st_ino)
    raise AppError("INTERNAL", f"no free file name for: {filename}")


def _is_own(res: Reservation) -> bool:
    st = regular_stat(res.path)
    return st is not None and st.st_dev == res.dev and st.st_ino == res.ino


def open_reserved(res: Reservation) -> BinaryIO:
    """予約したファイルを書き込み用に開く（予約した実体でなければ失敗）。"""
    if not _is_own(res):
        raise AppError("INTERNAL", "reserved file was replaced")
    return open(res.path, "r+b")


# ------------------------------------------------------------------ 削除（唯一の箇所）
def remove_file_safely(
    path: Path,
    *,
    own: Reservation | None = None,
    verified_copy: Path | None = None,
    sha256: str | None = None,
) -> bool:
    """TD で唯一のファイル削除関数。次の2つの場合だけ削除する。

    - own：自分が予約した（作成した）ファイルの片付け。inode が予約時と同じ場合だけ消す
    - verified_copy と sha256：別ドライブへの移動で、元ファイルと複製の内容が sha256 と一致することを
      再確認できた場合だけ元ファイルを消す

    どちらでもなければ何も消さず ValueError。消した場合 True。
    """
    if own is not None:
        if path != own.path or not _is_own(own):
            return False
        os.unlink(path)
        return True
    if verified_copy is None or sha256 is None:
        raise ValueError("remove_file_safely requires own or verified_copy+sha256")
    if regular_stat(path) is None or regular_stat(verified_copy) is None:
        return False
    if sha256_file(verified_copy) != sha256 or sha256_file(path) != sha256:
        return False
    os.unlink(path)
    return True


# ------------------------------------------------------------------ 移動
def _copy_into(src: Path, res: Reservation) -> None:
    with open(src, "rb") as fin, open_reserved(res) as fout:
        while chunk := fin.read(CHUNK):
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    with contextlib.suppress(OSError):  # 更新時刻を引き継げなくても内容は同じ（キャッシュが効かないだけ）
        shutil.copystat(src, res.path)


def move_without_overwrite(src: Path, dest_dir: Path, filename: str, sha256: str) -> Path:
    """src を dest_dir へ移動し、移動後のパスを返す。上書きしない（同名は連番）。

    同じファイルシステムなら改名。別なら複製して内容を検証し、元を `remove_file_safely` で消す。
    失敗時は予約した空ファイル・複製の途中のファイルだけを片付け、元ファイルには触れない。
    """
    if regular_stat(src) is None:
        raise AppError("NOT_FOUND", f"source file not found: {src.name}")
    if not dest_dir.is_dir():
        raise AppError("NOT_FOUND", f"destination folder not found: {dest_dir}")
    res = reserve_name(dest_dir, filename)
    try:
        if not _is_own(res):
            raise AppError("INTERNAL", "reserved file was replaced")
        try:
            os.replace(src, res.path)  # 上書きされるのは自分で予約した空ファイルだけ
            return res.path
        except OSError as e:
            if e.errno != errno.EXDEV:
                raise
        _copy_into(src, res)
        if not remove_file_safely(src, verified_copy=res.path, sha256=sha256):
            raise AppError("INTERNAL", "copy verification failed; source was kept")
        return res.path
    except BaseException:
        remove_file_safely(res.path, own=res)
        raise
