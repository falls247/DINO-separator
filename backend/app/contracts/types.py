"""トラック間で受け渡す共通データ型（T0 所有）。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

JobState = Literal["queued", "running", "succeeded", "failed"]
JobKind = Literal["train", "classify"]
JobPhase = Literal["extract", "fit", "evaluate", "predict"]

ProgressFn = Callable[[int, int, str], None]
"""完了件数、総件数、段階（`JobPhase` の値）。"""

JobFn = Callable[[ProgressFn], dict[str, Any] | None]
"""戻り値はジョブの result に入る。"""


@dataclass(frozen=True)
class ImageRef:
    sha256: str  # 画像内容のハッシュ
    abs_path: Path  # 読み込み用の絶対パス


@dataclass(frozen=True)
class ImageFeatures:
    global_vec: np.ndarray  # 形状 (D,)、L2 正規化済み
    tile_vecs: np.ndarray  # 形状 (T, D)、L2 正規化済み。T は 0 以上


@dataclass(frozen=True)
class TrainingSample:
    ref: ImageRef
    target: str  # 分類対象名（正解ルート直下のフォルダ名）
    dest_path: str  # 振り分け先の相対パス。分類対象直下なら target と同じ


@dataclass(frozen=True)
class Candidate:
    path: str  # 振り分け先の相対パス
    target: str
    score: float  # 0〜1


@dataclass(frozen=True)
class FeatureSignature:
    model_id: str
    preprocess_version: int
    params: str = ""  # 前処理パラメータ（長辺・重なり・短辺下限）。変わると特徴も分類器も使えない


@dataclass(frozen=True)
class FeatureResult:
    features: dict[str, ImageFeatures]  # キーは sha256。成功したものだけ
    failures: dict[str, str]  # sha256 -> 失敗理由。読めない画像、VRAM 不足など


@dataclass(frozen=True)
class Prediction:
    candidates: list[Candidate]  # スコア降順
    flags: frozenset[str]  # "unknown"、"mixed"
    model_version: int
    stale: bool = False  # 分類器の版が変わり、再分類が必要


@dataclass(frozen=True)
class ModelBundle:
    version: int  # 0 は未保存（Trainer.fit の直後）
    artifact_dir: Path
    metrics: dict[str, Any]  # 構造は api_models.TrainMetrics に従う
    thresholds: dict[str, float]  # {"tau1": ..., "tau2": ...}（自動決定値）
    signature: FeatureSignature
    feature_dim: int
    n_images: int
    created_at: datetime  # UTC


@dataclass
class JobInfo:
    """ジョブの状態。JobRunner が所有・更新し、API が読む。"""

    id: str
    kind: str
    state: JobState = "queued"
    done: int = 0
    total: int = 0
    phase: str | None = None
    error: dict[str, str] | None = None  # {"code": ..., "message": ...}
    result: dict[str, Any] | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


@dataclass(frozen=True)
class LibraryWarning:
    code: str  # FEW_IMAGES | SINGLE_IMAGE_EXCLUDED | DUPLICATES
    path: str
    message: str


@dataclass(frozen=True)
class LibrarySummary:
    n_targets: int  # 分類対象数
    n_destinations: int  # 振り分け先数
    n_images: int
    warnings: list[LibraryWarning] = field(default_factory=list)
    n_unhashed: int = 0  # ハッシュ未計算の画像数（学習の開始時に計算する）
    sha256s: frozenset[str] = frozenset()  # ハッシュ計算済みの画像の sha256
