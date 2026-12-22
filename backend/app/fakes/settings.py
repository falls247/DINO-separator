"""FakeSettings・FakePathGuard（一時フォルダ配下だけを扱う。ファイルには書かない）。"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import cast

from app.contracts.api_models import (
    ClassifierSettings,
    ExtractorSettings,
    HeadName,
    PathsSettings,
    SettingsBody,
    SettingsResponse,
    TrainingSettings,
    UiSettings,
    UploadSettings,
)
from app.contracts.errors import AppError


class FakeSettings:
    """メモリ上の書き換え可能な設定。属性を直接代入して値を変える。"""

    def __init__(self, base: Path | None = None) -> None:
        self.base = base if base is not None else Path(tempfile.mkdtemp(prefix="dino-fake-"))
        self.library_root: Path = self.base / "library"
        self.temp_dir: Path = self.base / "temp"
        self.unknown_dest: Path | None = None
        self.data_dir: Path = self.base / "data"
        self.model_id: str = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        self.model_path: Path | None = None
        self.long_side: int = 768
        self.tile_overlap: float = 0.2
        self.min_short_side: int = 224
        self.batch_size: int = 8
        self.top_k: int = 3
        self.tau1: float | None = None
        self.tau2: float | None = None
        self.min_class_size: int = 5
        self.second_stage: bool = True
        self.train_with_tiles: bool = False
        self.global_weight: float = 0.5
        self.mixed_confidence: float = 0.7
        self.head: str = "logreg"  # フェイクは 2段階判定（torch なしの CI と結果を揃える）
        self.patch_grid: int = 16
        self.upload_max_bytes: int = 50 * 1024 * 1024
        self.page_size: int = 200
        self.theme: str = "system"
        self.auto_prune_history: bool = False
        self._excluded: list[str] = []

    def excluded_paths(self) -> list[str]:
        return list(self._excluded)

    def set_excluded_paths(self, paths: list[str]) -> None:
        self._excluded = list(paths)


def settings_to_body(s: FakeSettings) -> SettingsBody:
    return SettingsBody(
        paths=PathsSettings(
            library_root=str(s.library_root),
            temp_dir=str(s.temp_dir),
            unknown_dest=str(s.unknown_dest) if s.unknown_dest else None,
            data_dir=str(s.data_dir),
        ),
        training=TrainingSettings(excluded=s.excluded_paths(), auto_prune_history=s.auto_prune_history),
        classifier=ClassifierSettings(
            top_k=s.top_k,
            min_class_size=s.min_class_size,
            second_stage=s.second_stage,
            tau1=s.tau1,
            tau2=s.tau2,
            train_with_tiles=s.train_with_tiles,
            global_weight=s.global_weight,
            mixed_confidence=s.mixed_confidence,
            head=cast(HeadName, s.head),
            patch_grid=s.patch_grid,
        ),
        extractor=ExtractorSettings(
            model_id=s.model_id,
            model_path=str(s.model_path) if s.model_path else None,
            long_side=s.long_side,
            tile_overlap=s.tile_overlap,
            min_short_side=s.min_short_side,
            batch_size=s.batch_size,
        ),
        upload=UploadSettings(max_size_mb=s.upload_max_bytes // (1024 * 1024)),
        ui=UiSettings(theme=s.theme, page_size=s.page_size),
    )


class FakeSettingsAdmin:
    """FakeSettings をメモリ上で読み書きする SettingsAdmin（検証はしない）。"""

    def __init__(self, settings: FakeSettings) -> None:
        self.settings = settings

    def snapshot(self) -> SettingsResponse:
        return SettingsResponse(
            settings=settings_to_body(self.settings),
            config_path=str(self.settings.base / "config.toml"),
        )

    def update(self, body: SettingsBody) -> SettingsResponse:
        s = self.settings
        reextract = (
            body.extractor.model_id != s.model_id
            or body.extractor.long_side != s.long_side
            or (body.extractor.model_path or None) != (str(s.model_path) if s.model_path else None)
        )
        s.library_root = Path(body.paths.library_root)
        s.temp_dir = Path(body.paths.temp_dir)
        s.unknown_dest = Path(body.paths.unknown_dest) if body.paths.unknown_dest else None
        s.data_dir = Path(body.paths.data_dir)
        s.set_excluded_paths(list(body.training.excluded))
        s.auto_prune_history = body.training.auto_prune_history
        c = body.classifier
        s.top_k, s.min_class_size, s.second_stage = c.top_k, c.min_class_size, c.second_stage
        s.tau1, s.tau2, s.train_with_tiles = c.tau1, c.tau2, c.train_with_tiles
        s.global_weight, s.mixed_confidence = c.global_weight, c.mixed_confidence
        s.head, s.patch_grid = c.head, c.patch_grid
        e = body.extractor
        s.model_id, s.long_side, s.tile_overlap = e.model_id, e.long_side, e.tile_overlap
        s.model_path = Path(e.model_path) if e.model_path else None
        s.min_short_side, s.batch_size = e.min_short_side, e.batch_size
        s.upload_max_bytes = body.upload.max_size_mb * 1024 * 1024
        s.theme, s.page_size = body.ui.theme, body.ui.page_size
        res = self.snapshot()
        res.requires_reextract = reextract
        return res


class FakePathGuard:
    """library_root・temp_dir・unknown_dest の配下だけを許可する。"""

    def __init__(self, settings: FakeSettings) -> None:
        self._s = settings

    @staticmethod
    def _resolve(root: Path, rel: str) -> Path:
        base = root.resolve()
        target = (base / rel).resolve()
        if not target.is_relative_to(base):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the root: {rel}")
        return target

    def resolve_library(self, rel: str) -> Path:
        """LocalPathGuard と同じく、link_target_ok なリンクを経由するパスはリンクを解決せずに返す。"""
        base = self._s.library_root.resolve()
        if ".." in rel.split("/") or rel.startswith("/"):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the root: {rel}")
        target = (base / rel).resolve()
        if target.is_relative_to(base):
            return target
        cur = base
        for part in rel.split("/"):
            cur = cur / part
            if cur.is_symlink() and not self.link_target_ok(cur.resolve()):
                raise AppError("PATH_OUT_OF_ROOT", f"path is outside the root: {rel}")
        return base / rel

    def link_target_ok(self, target: Path) -> bool:
        """正解ルート・temp・該当なし保存先と重ならないリンク先だけ。"""
        roots = [self._s.library_root.resolve(), self._s.temp_dir.resolve()]
        if self._s.unknown_dest is not None:
            roots.append(self._s.unknown_dest.resolve())
        for root in roots:
            if target == root or target.is_relative_to(root) or root.is_relative_to(target):
                return False
        return True

    def resolve_temp(self, rel: str) -> Path:
        return self._resolve(self._s.temp_dir, rel)

    def resolve_unknown_dest(self) -> Path | None:
        dest = self._s.unknown_dest
        return dest.resolve() if dest is not None else None

    def to_library_rel(self, abs_path: Path) -> str:
        base = self._s.library_root.resolve()
        resolved = abs_path.resolve()
        if not resolved.is_relative_to(base):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the library: {abs_path}")
        rel = resolved.relative_to(base).as_posix()
        return "" if rel == "." else rel

    def validate_folder_name(self, name: str) -> str:
        stripped = name.strip()
        if (
            not stripped
            or stripped in {".", ".."}
            or stripped.startswith(".")
            or any(c in stripped for c in '/\\:*?"<>|')
        ):
            raise AppError("INVALID_NAME", f"invalid folder name: {name!r}")
        return stripped
