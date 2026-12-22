"""config.toml の読み書き（TA 所有。config.toml に触るのはこのモジュールだけ）。

- 読み込み：tomllib + Pydantic（SettingsBody）で検証。欠けた項目は既定値で補う
- 書き込み：tomlkit でコメント・並び順を保ち、一時ファイル -> 置き換え。直前の内容は config.toml.bak
- 手での編集：プロパティ参照時に更新時刻・サイズを確認（stat は check_interval 秒に1回まで）
- 稼働中に不正になったら直前の有効値を使い続け、warnings に載せる。起動時に不正なら ConfigError
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
import time
import tomllib
from pathlib import Path
from typing import Any

import tomlkit
from pydantic import ValidationError

from app.contracts.api_models import SettingsBody, SettingsResponse
from app.contracts.errors import AppError
from app.core.errors import ConfigError

logger = logging.getLogger("dino.config")

ENV_CONFIG = "DINO_SEPARATOR_CONFIG"
ENV_WSL_MOUNT_ROOT = "DINO_SEPARATOR_WSL_MOUNT_ROOT"
DEFAULT_WSL_MOUNT_ROOT = "/mnt"
_WIN_ABS = re.compile(r"^([A-Za-z]):[\\/](.*)$", re.DOTALL)
_WIN_DRIVE_ONLY = re.compile(r"^[A-Za-z]:")
DEFAULT_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"

DEFAULT_TEMPLATE = f"""\
# DINO-separator 設定ファイル。UI からの変更はコメントを保ったままここへ保存される。
# 相対パスは、このファイルのあるフォルダ基準で解決される。
# Windows 形式（D:\\x\\y、D:/x/y）もそのまま書ける（WSL では /mnt/<ドライブ>/x/y に読み替える）。

[paths]
library_root = "./library"   # 正解ルート（分類済み画像のフォルダ）
temp_dir     = "./temp"      # 受信箱（未分類画像の置き場）
# unknown_dest = "./unknown" # 「該当なし」の保存先。未設定なら機能オフ
data_dir     = "./data"      # DB・特徴キャッシュ・学習済みモデル・ログ

[training]
excluded = []                # 学習対象外フォルダ（正解ルートからの相対パス）
auto_prune_history = false   # true：学習のたびに、新しい5版と使用中の版より古い版を削除する

[classifier]
top_k = 3                    # 候補数
min_class_size = 5           # 少数クラスの警告枚数
second_stage = true          # 第2段（サブフォルダ）分類
# tau1 = 0.35                # 未指定なら学習時の自動値
# tau2 = 0.40
train_with_tiles = false
global_weight = 0.5          # 全体ビューの重み（残りがタイル最大値）
mixed_confidence = 0.7
head = "mlp"                 # 学習方法。mlp：全振り分け先を一括判定（ニューラルネット） / logreg：分類対象→振り分け先の2段階判定（ロジスティック回帰）
                             # / view_mean・view_attn・view_mvt・view_mvt_xy：全体とタイルをまとめて判定（タイルが必要）
                             # / patch_mean・patch_xattn・patch_xattn2：画像の細部（パッチ格子）で判定（タイルなし。パッチを別に保存）
patch_grid = 16              # パッチ特徴の学習方法で保存するパッチ格子（各軸この数以下。16 で 1 枚約 0.5 MiB）

[extractor]
model_id = "{DEFAULT_MODEL_ID}"
# model_path = "D:/models/dinov3-vitl16"  # 重みのローカルフォルダ（HF 形式）。指定時は model_id より優先
long_side = 768              # 変更すると特徴の作り直しが必要
tile_overlap = 0.2
min_short_side = 224
batch_size = 8

[upload]
max_size_mb = 50

[ui]
theme = "system"             # light | dark | system
page_size = 200
"""


def resolve_config_path(cwd: Path | None = None) -> Path:
    """DINO_SEPARATOR_CONFIG -> 起動フォルダ直下の config.toml。"""
    env = os.environ.get(ENV_CONFIG)
    if env:
        return Path(env).expanduser().resolve()
    return ((cwd or Path.cwd()) / "config.toml").resolve()


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _default_dict() -> dict[str, Any]:
    d = tomllib.loads(DEFAULT_TEMPLATE)
    d["paths"].setdefault("unknown_dest", None)
    d["extractor"].setdefault("model_path", None)
    d["classifier"].setdefault("tau1", None)
    d["classifier"].setdefault("tau2", None)
    return d


def parse_config_text(text: str, label: str) -> SettingsBody:
    """TOML 文字列を検証して SettingsBody にする。不正なら箇所つきの ConfigError。"""
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{label}: TOML syntax error: {e}") from e
    try:
        body = SettingsBody.model_validate(_deep_merge(_default_dict(), raw))
    except ValidationError as e:
        detail = "; ".join(
            f"[{'.'.join(str(p) for p in err['loc'])}] {err['msg']}" for err in e.errors()
        )
        raise ConfigError(f"{label}: invalid value: {detail}") from e
    problems = range_problems(body)
    if problems:
        raise ConfigError(f"{label}: invalid value: {'; '.join(problems)}")
    return body


def range_problems(body: SettingsBody) -> list[str]:
    out: list[str] = []
    c = body.classifier
    if c.tau1 is not None and not 0.0 <= c.tau1 <= 1.0:
        out.append("[classifier.tau1] must be between 0 and 1")
    if c.tau2 is not None and not -1.0 <= c.tau2 <= 1.0:
        out.append("[classifier.tau2] must be between -1 and 1")
    if not body.extractor.model_id.strip():
        out.append("[extractor.model_id] must not be empty")
    for p in body.training.excluded:
        norm = p.replace("\\", "/")
        if (
            not p.strip()
            or norm.startswith("/")
            or (len(norm) > 1 and norm[1] == ":")
            or ".." in norm.split("/")
        ):
            out.append(f"[training.excluded] invalid relative path: {p!r}")
        elif any(part.startswith(".") for part in norm.strip("/").split("/")):
            # 走査は隠しフォルダに入らない（LibraryStore.set_exclusions と同じ規則）
            out.append(f"[training.excluded] hidden folder cannot be excluded: {p!r}")
    return out


def _is_nested(a: Path, b: Path) -> bool:
    return a == b or a in b.parents or b in a.parents


def windows_path_problem(value: str) -> str | None:
    """Windows 以外で読み替えられない形式（D:、D:x、UNC）なら理由を返す。"""
    if os.name == "nt":
        return None
    if value.startswith(("\\\\", "//")):
        return "UNC paths are not supported"
    if _WIN_DRIVE_ONLY.match(value) and not _WIN_ABS.match(value):
        return "drive-relative paths are not supported (use D:/folder)"
    return None


def translate_windows_path(value: str) -> str:
    """Windows 以外では `D:\\x\\y`・`D:/x/y` を `<マウント基点>/d/x/y` に読み替える。他はそのまま。"""
    if os.name == "nt":
        return value
    m = _WIN_ABS.match(value)
    if not m:
        return value
    root = os.environ.get(ENV_WSL_MOUNT_ROOT) or DEFAULT_WSL_MOUNT_ROOT
    rest = m.group(2).replace("\\", "/")
    return f"{root.rstrip('/')}/{m.group(1).lower()}/{rest}"


class ConfigSettings:
    """Settings と SettingsAdmin を1つで実装する。コンストラクタは config.toml のパス。

    check_interval は更新時刻を確認する最短間隔（秒）。テストでは 0 にする。
    """

    def __init__(self, config_path: Path, check_interval: float = 1.0) -> None:
        self._path = Path(config_path).resolve()
        self._base = self._path.parent
        self._interval = check_interval
        self._lock = threading.RLock()
        self._last_check = time.monotonic()
        self._reload_error: str | None = None
        self._sig: tuple[int, int] | None = None
        if not self._path.exists():
            self._base.mkdir(parents=True, exist_ok=True)
            self._atomic_write(DEFAULT_TEMPLATE, backup=False)
            logger.info("created default config: %s", self._path)
        self._body = self._read_file()  # 起動時の不正は ConfigError
        self._sig = self._stat_sig()
        for w in self._path_warnings(self._body):
            logger.warning("config: %s", w)

    # ------------------------------------------------------------ file io
    def _stat_sig(self) -> tuple[int, int] | None:
        try:
            st = self._path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def _read_file(self) -> SettingsBody:
        try:
            text = self._path.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as e:
            raise ConfigError(f"{self._path}: cannot read: {e}") from e
        return parse_config_text(text, str(self._path))

    def _atomic_write(self, text: str, backup: bool = True) -> None:
        tmp = self._path.with_name(self._path.name + ".tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            if backup and self._path.exists():
                shutil.copyfile(self._path, self._path.with_name(self._path.name + ".bak"))
            os.replace(tmp, self._path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def _refresh(self, force: bool = False) -> None:
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_check < self._interval:
                return
            self._last_check = now
            sig = self._stat_sig()
            if sig is None:
                self._sig = None
                self._reload_error = f"{self._path}: file not found (using last valid values)"
                return
            if sig == self._sig:
                return
            self._sig = sig
            try:
                self._body = self._read_file()
                self._reload_error = None
                logger.info("config reloaded: %s", self._path)
            except ConfigError as e:
                self._reload_error = f"{e} (using last valid values)"
                logger.warning("config reload failed: %s", e)

    def _cur(self) -> SettingsBody:
        self._refresh()
        return self._body

    def _resolve(self, value: str) -> Path:
        p = Path(translate_windows_path(value)).expanduser()
        if not p.is_absolute():
            p = self._base / p
        return Path(os.path.normpath(p))

    # ------------------------------------------------------------ Settings
    @property
    def library_root(self) -> Path:
        return self._resolve(self._cur().paths.library_root)

    @property
    def temp_dir(self) -> Path:
        return self._resolve(self._cur().paths.temp_dir)

    @property
    def unknown_dest(self) -> Path | None:
        v = self._cur().paths.unknown_dest
        return self._resolve(v) if v else None

    @property
    def data_dir(self) -> Path:
        return self._resolve(self._cur().paths.data_dir)

    @property
    def model_id(self) -> str:
        return self._cur().extractor.model_id

    @property
    def model_path(self) -> Path | None:
        v = self._cur().extractor.model_path
        return self._resolve(v) if v else None

    @property
    def long_side(self) -> int:
        return self._cur().extractor.long_side

    @property
    def tile_overlap(self) -> float:
        return self._cur().extractor.tile_overlap

    @property
    def min_short_side(self) -> int:
        return self._cur().extractor.min_short_side

    @property
    def batch_size(self) -> int:
        return self._cur().extractor.batch_size

    @property
    def top_k(self) -> int:
        return self._cur().classifier.top_k

    @property
    def tau1(self) -> float | None:
        return self._cur().classifier.tau1

    @property
    def tau2(self) -> float | None:
        return self._cur().classifier.tau2

    @property
    def min_class_size(self) -> int:
        return self._cur().classifier.min_class_size

    @property
    def second_stage(self) -> bool:
        return self._cur().classifier.second_stage

    @property
    def train_with_tiles(self) -> bool:
        return self._cur().classifier.train_with_tiles

    @property
    def global_weight(self) -> float:
        return self._cur().classifier.global_weight

    @property
    def mixed_confidence(self) -> float:
        return self._cur().classifier.mixed_confidence

    @property
    def head(self) -> str:
        return self._cur().classifier.head

    @property
    def patch_grid(self) -> int:
        return self._cur().classifier.patch_grid

    @property
    def upload_max_bytes(self) -> int:
        return self._cur().upload.max_size_mb * 1024 * 1024

    @property
    def page_size(self) -> int:
        return self._cur().ui.page_size

    @property
    def theme(self) -> str:
        return self._cur().ui.theme

    @property
    def auto_prune_history(self) -> bool:
        return self._cur().training.auto_prune_history

    def excluded_paths(self) -> list[str]:
        return list(self._cur().training.excluded)

    def set_excluded_paths(self, paths: list[str]) -> None:
        with self._lock:
            self._refresh(force=True)
            body = self._body.model_copy(deep=True)
            body.training.excluded = list(paths)
            problems = [p for p in range_problems(body) if "excluded" in p]
            problems += self._excluded_problems(body)
            if problems:
                raise AppError("INVALID_SETTINGS", "; ".join(problems))
            self._store(body)

    def _excluded_problems(self, body: SettingsBody) -> list[str]:
        """除外に temp と同じ場所（またはその配下）を指定していれば問題を返す。"""
        lib = self._resolve(body.paths.library_root).resolve()
        tmp = self._resolve(body.paths.temp_dir).resolve()
        out: list[str] = []
        for p in body.training.excluded:
            norm = p.strip().replace("\\", "/").strip("/")
            if not norm:
                continue
            target = (lib / norm).resolve()
            if target == tmp or target.is_relative_to(tmp):
                out.append(f"[training.excluded] the temp folder cannot be excluded: {p!r}")
        return out

    # ------------------------------------------------------------ SettingsAdmin
    def _path_warnings(self, body: SettingsBody, only: set[str] | None = None) -> list[str]:
        """フォルダの存在と重なりの問題を返す。only を渡すと、存在の確認はその項目だけに絞る。"""
        out: list[str] = []
        lib = self._resolve(body.paths.library_root)
        tmp = self._resolve(body.paths.temp_dir)
        unk = self._resolve(body.paths.unknown_dest) if body.paths.unknown_dest else None
        raw = (
            ("paths.library_root", body.paths.library_root),
            ("paths.temp_dir", body.paths.temp_dir),
            ("paths.unknown_dest", body.paths.unknown_dest),
            ("paths.data_dir", body.paths.data_dir),
            ("extractor.model_path", body.extractor.model_path),
        )
        for key, value in raw:
            reason = windows_path_problem(value) if value else None
            if reason and (only is None or key in only):
                out.append(f"[{key}] {reason}: {value}")
        for label, p in (("library_root", lib), ("temp_dir", tmp), ("unknown_dest", unk)):
            if p is not None and not p.is_dir() and (only is None or f"paths.{label}" in only):
                out.append(f"[paths.{label}] folder does not exist: {p}")
        if body.extractor.model_path and (only is None or "extractor.model_path" in only):
            mp = self._resolve(body.extractor.model_path)
            if not mp.is_dir():
                out.append(f"[extractor.model_path] folder does not exist: {mp}")
            elif not (mp / "config.json").is_file():
                out.append(f"[extractor.model_path] config.json not found in: {mp}")
        # temp は正解ルートの配下に置いてよい（走査で除外する）。同じ場所と、正解ルートが temp の配下は不可
        lib_r, tmp_r = lib.resolve(), tmp.resolve()
        if lib_r == tmp_r:
            out.append("[paths.temp_dir] temp_dir must not be the same folder as library_root")
        elif tmp_r in lib_r.parents:
            out.append("[paths.temp_dir] temp_dir must not contain library_root")
        if unk is not None and _is_nested(unk.resolve(), tmp.resolve()):
            out.append("[paths] unknown_dest and temp_dir must not overlap")
        return out

    def snapshot(self) -> SettingsResponse:
        with self._lock:
            self._refresh()
            warnings = [self._reload_error] if self._reload_error else []
            warnings += self._path_warnings(self._body)
            return SettingsResponse(
                settings=self._body.model_copy(deep=True),
                config_path=str(self._path),
                warnings=warnings,
                requires_reextract=False,
            )

    def update(self, body: SettingsBody) -> SettingsResponse:
        with self._lock:
            self._refresh(force=True)
            old = self._body
            # 存在しないフォルダで拒否するのは、今回値が変わった項目だけ。変わっていない項目は
            # warnings に残す（初回起動で既定の正解ルート・temp がまだない場合も、他の項目を保存できるように）
            changed = {
                key
                for key, before, after in (
                    ("paths.library_root", old.paths.library_root, body.paths.library_root),
                    ("paths.temp_dir", old.paths.temp_dir, body.paths.temp_dir),
                    ("paths.unknown_dest", old.paths.unknown_dest, body.paths.unknown_dest),
                    ("paths.data_dir", old.paths.data_dir, body.paths.data_dir),
                    ("extractor.model_path", old.extractor.model_path, body.extractor.model_path),
                )
                if before != after
            }
            problems = range_problems(body) + self._path_warnings(body, only=changed)
            if old.training.excluded != body.training.excluded or changed & {
                "paths.library_root",
                "paths.temp_dir",
            }:
                problems += self._excluded_problems(body)
            if problems:
                raise AppError("INVALID_SETTINGS", "; ".join(problems))
            self._store(body.model_copy(deep=True))
            resp = self.snapshot()
            resp.requires_reextract = (
                old.extractor.model_id != body.extractor.model_id
                or old.extractor.long_side != body.extractor.long_side
                or old.extractor.model_path != body.extractor.model_path
            )
            return resp

    # ------------------------------------------------------------ write
    def _store(self, body: SettingsBody) -> None:
        try:
            text = self._path.read_bytes().decode("utf-8")
            doc = tomlkit.parse(text)
        except Exception:  # noqa: BLE001 - 壊れていればテンプレートから作り直す（.bak に元が残る）
            doc = tomlkit.parse(DEFAULT_TEMPLATE)
        _apply_to_doc(doc, body)
        self._atomic_write(tomlkit.dumps(doc))
        self._body = body
        self._sig = self._stat_sig()
        self._reload_error = None
        self._last_check = time.monotonic()


def _apply_to_doc(doc: Any, body: SettingsBody) -> None:
    for section, values in body.model_dump().items():
        table = doc.get(section)
        if table is None or not hasattr(table, "items"):
            table = tomlkit.table()
            doc[section] = table
        for key, val in values.items():
            if val is None:
                if key in table:
                    del table[key]
                continue
            if key in table and table[key] == val:
                continue
            table[key] = val
