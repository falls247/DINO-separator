"""トラック間の内部インターフェース（T0 所有、すべて typing.Protocol）。

各 Protocol の docstring が使い方の説明。実装の差し替えは app.main.build_container() の1か所で行う。
"""

from __future__ import annotations

import builtins
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Protocol

from app.contracts.api_models import SettingsBody, SettingsResponse
from app.contracts.types import (
    FeatureNeed,
    FeatureResult,
    FeatureSignature,
    ImageFeatures,
    ImageRef,
    JobFn,
    JobInfo,
    LibrarySummary,
    ModelBundle,
    Prediction,
    ProgressFn,
    TrainingSample,
    TrainPlan,
)


class Settings(Protocol):
    """設定の読み取り（実装 TA）。値は呼ぶたびに最新（手での編集の読み直しを反映）。

    パスは絶対パスに解決済み。tau1・tau2 が None の場合は ModelBundle.thresholds を使う。
    設定ファイル（config.toml）を読み書きするのは TA だけ。
    """

    @property
    def library_root(self) -> Path: ...
    @property
    def temp_dir(self) -> Path: ...
    @property
    def unknown_dest(self) -> Path | None: ...
    @property
    def data_dir(self) -> Path: ...
    @property
    def model_id(self) -> str: ...

    @property
    def model_path(self) -> Path | None:
        """重みのローカルフォルダ（絶対パスに解決済み）。None なら model_id で Hugging Face から取得する。"""
        ...
    @property
    def long_side(self) -> int: ...
    @property
    def tile_overlap(self) -> float: ...
    @property
    def min_short_side(self) -> int: ...
    @property
    def batch_size(self) -> int: ...
    @property
    def top_k(self) -> int: ...
    @property
    def tau1(self) -> float | None: ...
    @property
    def tau2(self) -> float | None: ...
    @property
    def min_class_size(self) -> int: ...
    @property
    def second_stage(self) -> bool: ...
    @property
    def train_with_tiles(self) -> bool: ...
    @property
    def auto_prune_history(self) -> bool: ...
    @property
    def global_weight(self) -> float: ...
    @property
    def mixed_confidence(self) -> float: ...

    @property
    def head(self) -> str:
        """学習方法（api_models.HeadName）。"mlp"（全振り分け先の一括判定。ニューラルネット。既定）、"logreg"
        （分類対象→振り分け先の2段階判定。ロジスティック回帰）、"view_*"（全体とタイルをまとめて判定）、"patch_*"
        （全体画像のパッチ格子で判定）。"""
        ...

    @property
    def patch_grid(self) -> int:
        """パッチ特徴の学習方法で保存するパッチ格子（各軸この数以下）。"""
        ...
    @property
    def upload_max_bytes(self) -> int: ...
    @property
    def page_size(self) -> int: ...
    @property
    def theme(self) -> str: ...

    def excluded_paths(self) -> list[str]: ...
    def set_excluded_paths(self, paths: list[str]) -> None: ...


class SettingsAdmin(Protocol):
    """設定 API 用の読み書き（実装 TA、利用は TA の api/settings.py だけ）。
    Settings と同じ実体が両方を実装してよい。update は検証してから config.toml に書き、
    不正なら AppError(INVALID_SETTINGS) を投げる。snapshot・update の戻り値は API 応答そのもの。
    """

    def snapshot(self) -> SettingsResponse: ...

    def update(self, body: SettingsBody) -> SettingsResponse: ...


class PathGuard(Protocol):
    """パス検証（実装 TA）。範囲外は AppError(PATH_OUT_OF_ROOT)、名前不正は AppError(INVALID_NAME)。

    resolve_library("") は正解ルート自身。正解ルートの中のディレクトリへのリンクは、リンク先が
    link_target_ok なら正解ルートの一部として通し、リンクを解決しないパスを返す（走査が DB に書くパスと同じ形）。
    """

    def resolve_library(self, rel: str) -> Path: ...
    def link_target_ok(self, target: Path) -> bool: ...
    def resolve_temp(self, rel: str) -> Path: ...
    def resolve_unknown_dest(self) -> Path | None: ...
    def to_library_rel(self, abs_path: Path) -> str: ...
    def validate_folder_name(self, name: str) -> str: ...


class JobRunner(Protocol):
    """ジョブ実行（実装 TA）。

    同じ kind が queued・running なら既存 ID を返す。train・classify は GPU ジョブとして直列に実行。
    fn が AppError を投げたらそのコード、それ以外は JOB_FAILED として記録する。
    """

    def submit(self, kind: str, fn: JobFn) -> str: ...
    def get(self, job_id: str) -> JobInfo | None: ...
    def active(self) -> list[JobInfo]:
        """queued・running のジョブ（作成順）。画面の再読み込み後に進捗へ戻るために使う。"""
        ...

    def latest_finished(self, kind: str) -> JobInfo | None:
        """kind ごとの直近の終了ジョブ（succeeded・failed。中止・サーバー再起動による中断も failed）。
        画面の再読み込みのあいだに終わった結果を出すために使う。なければ None。"""
        ...

    def mark_seen(self, job_id: str) -> JobInfo | None:
        """終わったジョブの結果を表示済みにする（冪等）。実行中・待機中のジョブは変えない。ないなら None。"""
        ...

    def cancel(self, job_id: str) -> JobInfo | None:
        """中止を求める。queued はその場で failed（JOB_CANCELLED）にする。running は次に進捗を
        報告したときに AppError(JOB_CANCELLED) で止める。終わったジョブはそのまま返す。ないなら None。"""
        ...


class FeatureStore(Protocol):
    """特徴の取得とキャッシュ（実装 TB）。

    失敗は例外にせず FeatureResult.failures に入れる。キャッシュ済みの画像は再抽出しない。
    need は学習方法が要る特徴（TrainPlan.need、版なら bundle_need）。None はストアの既定の構成。
    パッチつき（need.patch_grid）は既定と別の構成で、署名・キャッシュも別。
    """

    def get_or_compute(
        self,
        refs: Sequence[ImageRef],
        on_progress: ProgressFn | None = None,
        need: FeatureNeed | None = None,
    ) -> FeatureResult: ...
    def has(self, sha256: str, need: FeatureNeed | None = None) -> bool: ...
    def signature(self, need: FeatureNeed | None = None) -> FeatureSignature: ...
    def patch_channels(self) -> int:
        """パッチ格子の1セルの次元（容量の見積もり用）。分からなければ既定のモデルの値。"""
        ...
    def release(self) -> None:
        """抽出器のモデルを GPU（VRAM）から外す。次に計算するときに読み直す。ジョブの中止で呼ぶ。"""
        ...


class Trainer(Protocol):
    """分類器の学習・評価（実装 TC）。

    返す bundle は version=0、成果物は data_dir 配下の一時フォルダ。データ不足は AppError(NOT_ENOUGH_DATA)。
    plan は学習の開始時に `plan()` で読んだ値（学習方法・タイル・パッチ格子）。None なら fit の中で設定を読む。
    """

    def plan(self) -> TrainPlan:
        """次の学習に使う設定（学習方法・タイル・パッチ格子）。ジョブの投入時に1回だけ呼ぶ。"""
        ...

    def head_unavailable(self, head: str) -> str | None:
        """この環境で学習方法 head を学習できない理由（torch がないなど）。学習できるなら None。"""
        ...

    def gpu_available(self) -> bool:
        """学習に CUDA の GPU を使えるか（表示用）。"""
        ...

    def fit(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        signature: FeatureSignature,
        on_progress: ProgressFn | None = None,
        plan: TrainPlan | None = None,
    ) -> ModelBundle: ...


class ModelStore(Protocol):
    """学習済みモデルの版管理（実装 TC）。

    save は版番号を振って返す（使用中にはしない）。activate は使用中が変わったら True。
    使用不可の版を activate すると AppError(MODEL_NOT_READY)。is_usable は、版の学習方法が要る特徴
    （bundle_need）の現在の署名と比べ、推論に torch が要る版では torch も確かめる。
    """

    def save(self, bundle: ModelBundle) -> ModelBundle: ...
    def activate(self, version: int) -> bool: ...
    def current(self) -> ModelBundle | None: ...
    def list(self) -> builtins.list[ModelBundle]: ...
    def get(self, version: int) -> ModelBundle | None: ...
    def is_usable(self, bundle: ModelBundle) -> tuple[bool, str | None]: ...


class Predictor(Protocol):
    """候補の生成（実装 TC）。τ1・τ2 は Settings の値、None なら bundle.thresholds。"""

    def predict(self, features: ImageFeatures, bundle: ModelBundle, top_k: int) -> Prediction: ...


class LibraryIndex(Protocol):
    """正解フォルダの走査（実装 TD）。呼ぶたびに再走査し、除外を反映済みの結果を返す。

    training_samples は未計算の画像のハッシュを計算する（重い。進捗は phase=scan で報告）。
    summary はファイルを開かない（ハッシュ未計算の画像は n_unhashed に数える）。
    """

    def training_samples(self, on_progress: ProgressFn | None = None) -> list[TrainingSample]: ...
    def summary(self) -> LibrarySummary: ...


class InboxIndex(Protocol):
    """受信箱の状態管理（実装 TD）。

    pending(None) は unclassified のすべて、pending(ids) は指定 ID のうち受信箱に残っているもの。
    mark_predicted は flags が空なら predicted、空でなければ held(auto)。held(user) は変えない。
    reset_predictions は predicted と held(auto) を unclassified に戻す。
    """

    def pending(self, item_ids: Sequence[str] | None) -> list[tuple[str, ImageRef]]: ...
    def mark_predicted(self, item_id: str, flags: frozenset[str]) -> None: ...
    def reset_predictions(self) -> None: ...
    def active_item_ids(self) -> set[str]: ...


class PredictionReader(Protocol):
    """分類結果の読み取り（実装 TE、利用 TD）。古い版の結果も stale=True で返す。"""

    def get_many(self, item_ids: Sequence[str]) -> dict[str, Prediction]: ...


class PredictionWriter(Protocol):
    """分類結果の書き込み（実装 TE）。

    invalidate_all は全結果を stale にし、InboxIndex.reset_predictions() を呼ぶ。
    prune は keep_item_ids にない結果を消す。
    """

    def put(self, item_id: str, prediction: Prediction) -> None: ...
    def invalidate_all(self) -> None: ...
    def prune(self, keep_item_ids: set[str]) -> None: ...
