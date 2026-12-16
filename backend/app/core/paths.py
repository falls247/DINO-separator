"""PathGuard の実装（TA 所有）。入力パスを正規化し、許可された root の配下だけを通す。

Linux 上でも Windows 形式（C:\\、C:/、\\\\server、バックスラッシュ区切り）を拒否する。

正解ルートの中に置いたディレクトリへのリンクは、リンク先が正解ルートの外でも正解ルートの一部として扱う
（Windows 側のシンボリックリンクで別ドライブのフォルダを足す使い方のため）。辿ってよいリンク先は
link_target_ok で決め、走査（LibraryStore）と同じ規則を使う。temp はリンクを認めない。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from app.contracts.errors import AppError
from app.contracts.interfaces import Settings

_DRIVE = re.compile(r"^[A-Za-z]:")
_RESERVED = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {
    f"LPT{i}" for i in range(1, 10)
}
_FORBIDDEN_CHARS = set('<>:"/\\|?*')
MAX_NAME_LEN = 255


def overlaps(a: Path, b: Path) -> bool:
    """a と b が同じか、どちらかがもう一方の配下か。"""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


class LocalPathGuard:
    def __init__(self, settings: Settings) -> None:
        self._s = settings

    @staticmethod
    def _check_rel(rel: str) -> None:
        if rel == "":
            return
        bad = (
            not rel.strip()
            or "\x00" in rel
            or "\\" in rel
            or rel.startswith("/")
            or _DRIVE.match(rel) is not None
            or ".." in rel.split("/")
        )
        if bad:
            raise AppError("PATH_OUT_OF_ROOT", f"path is not allowed: {rel!r}")

    def _resolve(self, root: Path, rel: str) -> Path:
        self._check_rel(rel)
        base = root.resolve()
        target = (base / rel).resolve()  # シンボリックリンクを解決してから範囲確認する
        if not target.is_relative_to(base):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the root: {rel!r}")
        return target

    def _library_path(self, rel: str) -> Path:
        """解決して正解ルートの中ならその実体パス。リンクで外に出るなら、途中のリンクがすべて
        link_target_ok のときだけ、リンクを解決しない（走査と同じ）パスを返す。"""
        base = self._s.library_root.resolve()
        target = (base / rel).resolve()
        if target.is_relative_to(base):
            return target
        cur = base
        for part in rel.split("/"):
            cur = cur / part
            if cur.is_symlink() and not self.link_target_ok(cur.resolve()):
                raise AppError("PATH_OUT_OF_ROOT", f"path is outside the root: {rel!r}")
        return base / rel

    def link_target_ok(self, target: Path) -> bool:
        """正解ルートの中のディレクトリへのリンクを辿ってよいか（target は解決したリンク先）。

        辿らない：正解ルートと重なる（中なら二重計上、上位ならループ）、temp・該当なし保存先と重なる。
        """
        if overlaps(target, self._s.library_root.resolve()):
            return False
        if overlaps(target, self._s.temp_dir.resolve()):
            return False
        unknown = self.resolve_unknown_dest()
        return unknown is None or not overlaps(target, unknown)

    def resolve_library(self, rel: str) -> Path:
        self._check_rel(rel)
        return self._library_path(rel)

    def resolve_temp(self, rel: str) -> Path:
        return self._resolve(self._s.temp_dir, rel)

    def resolve_unknown_dest(self) -> Path | None:
        dest = self._s.unknown_dest
        return dest.resolve() if dest is not None else None

    def to_library_rel(self, abs_path: Path) -> str:
        base = self._s.library_root.resolve()
        plain = Path(os.path.abspath(abs_path))
        if plain.is_relative_to(base):  # リンク経由のパスはそのまま相対にする
            rel = plain.relative_to(base).as_posix()
            rel = "" if rel == "." else rel
            self._library_path(rel)
            return rel
        resolved = Path(abs_path).resolve()
        if not resolved.is_relative_to(base):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the library: {abs_path}")
        rel = resolved.relative_to(base).as_posix()
        return "" if rel == "." else rel

    def validate_folder_name(self, name: str) -> str:
        problem: str | None = None
        if not name or name != name.strip():
            problem = "empty or has leading/trailing whitespace"
        elif name in {".", ".."} or name.endswith("."):
            problem = "must not be '.', '..' or end with a dot"
        elif len(name) > MAX_NAME_LEN:
            problem = f"longer than {MAX_NAME_LEN} characters"
        elif any(c in _FORBIDDEN_CHARS or ord(c) < 0x20 for c in name):
            problem = "contains forbidden characters"
        elif name.split(".")[0].rstrip().upper() in _RESERVED:
            problem = "reserved name"
        if problem:
            raise AppError("INVALID_NAME", f"invalid folder name {name!r}: {problem}")
        return name
