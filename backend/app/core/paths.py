"""PathGuard の実装（TA 所有）。入力パスを正規化し、許可された root の配下だけを通す。

Linux 上でも Windows 形式（C:\\、C:/、\\\\server、バックスラッシュ区切り）を拒否する。
"""

from __future__ import annotations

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

    def resolve_library(self, rel: str) -> Path:
        return self._resolve(self._s.library_root, rel)

    def resolve_temp(self, rel: str) -> Path:
        return self._resolve(self._s.temp_dir, rel)

    def resolve_unknown_dest(self) -> Path | None:
        dest = self._s.unknown_dest
        return dest.resolve() if dest is not None else None

    def to_library_rel(self, abs_path: Path) -> str:
        base = self._s.library_root.resolve()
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
