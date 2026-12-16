from __future__ import annotations

from pathlib import Path

import pytest

from app.contracts.errors import AppError
from app.core.config import ConfigSettings
from app.core.paths import LocalPathGuard


@pytest.fixture
def guard(env: Path, cfg: ConfigSettings) -> LocalPathGuard:
    (env / "library" / "A").mkdir()
    (env / "outside").mkdir()
    for root in ("library", "temp"):
        (env / root / "link").symlink_to(env / "outside", target_is_directory=True)
    return LocalPathGuard(cfg)


@pytest.mark.parametrize(
    "rel",
    ["..", "../x", "A/../../x", "/etc", "C:\\x", "C:/x", "c:x", "\\\\srv\\share", "A\\B",
     " ", "a\x00b"],
)
def test_rejects_escapes(guard: LocalPathGuard, rel: str) -> None:
    for fn in (guard.resolve_library, guard.resolve_temp):
        with pytest.raises(AppError) as ei:
            fn(rel)
        assert ei.value.code == "PATH_OUT_OF_ROOT"


def test_library_follows_links_outside_but_temp_does_not(env: Path, guard: LocalPathGuard) -> None:
    """正解ルートの中のリンクは、外を指していても通し、リンクを解決しないパスを返す。temp は拒否のまま。"""
    lib = (env / "library").resolve()
    assert guard.resolve_library("link/x") == lib / "link" / "x"
    assert guard.to_library_rel(lib / "link" / "x") == "link/x"
    for rel in ("link", "link/x"):
        with pytest.raises(AppError):
            guard.resolve_temp(rel)
    (env / "library" / "up").symlink_to(env, target_is_directory=True)  # 上位（ループ）
    (env / "library" / "tmp").symlink_to(env / "temp", target_is_directory=True)
    for rel in ("up/outside", "tmp/x"):
        with pytest.raises(AppError) as ei:
            guard.resolve_library(rel)
        assert ei.value.code == "PATH_OUT_OF_ROOT"


def test_accepts_inside(env: Path, guard: LocalPathGuard) -> None:
    assert guard.resolve_library("") == (env / "library").resolve()
    assert guard.resolve_library("A/new") == (env / "library" / "A" / "new").resolve()
    assert guard.to_library_rel(env / "library" / "A") == "A"
    assert guard.to_library_rel(env / "library") == ""
    with pytest.raises(AppError):
        guard.to_library_rel(env / "outside")
    assert guard.resolve_unknown_dest() is None


@pytest.mark.parametrize(
    "name", ["", " a", "a ", "a.", "..", "a/b", "a:b", "a*", "CON", "nul.txt", "com1", "x" * 256, "a\tb"]
)
def test_invalid_folder_names(guard: LocalPathGuard, name: str) -> None:
    with pytest.raises(AppError) as ei:
        guard.validate_folder_name(name)
    assert ei.value.code == "INVALID_NAME"


def test_valid_folder_name(guard: LocalPathGuard) -> None:
    assert guard.validate_folder_name("サブ X-1") == "サブ X-1"
