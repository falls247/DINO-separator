"""トラック間で受け渡す共通データ型（T0 所有）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

JobState = Literal["queued", "running", "succeeded", "failed"]
JobKind = Literal["train", "classify"]
JobPhase = Literal["scan", "extract", "fit", "evaluate", "predict"]
ScanStage = Literal["listing", "hashing"]
RateUnit = Literal["bytes", "items"]


@dataclass(frozen=True)
class ProgressDetail:
    """進捗の内訳（任意）。段階ごとに意味のある項目だけを埋める。

    件数は画像の枚数（重複画像も1枚ずつ数える）。
    scan：stage が listing（一覧作成中。total は未確定で 0）→ hashing。done・total・todo はハッシュが必要な
      画像だけで、done = computed + failed。cached（ハッシュ計算済みの画像）は done に含めない。
      bytes_* はハッシュが必要な画像の合計バイト数。
    extract：done = computed + cached + failed。todo は特徴の計算が必要な枚数（キャッシュ済みを
      数えたあとで確定。それまで None）。
    rate・rate_unit・eta_s は JobRunner が直近の区間の速度から埋める（呼ぶ側は埋めない）。
    """

    stage: ScanStage | None = None
    todo: int | None = None
    computed: int = 0
    cached: int = 0
    failed: int = 0
    bytes_done: int = 0
    bytes_total: int = 0
    rate: float | None = None
    rate_unit: RateUnit | None = None
    eta_s: float | None = None


class ProgressFn(Protocol):
    """完了件数、総件数、段階（`JobPhase` の値）、内訳（任意）。高頻度で呼んでよい（重い処理をしない）。"""

    def __call__(
        self, done: int, total: int, phase: str, detail: ProgressDetail | None = None, /
    ) -> None: ...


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
    # パッチ特徴（パッチ特徴の学習方法を選んだときだけ入る。FeatureNeed.patch_grid。既定は None）
    cls_vec: np.ndarray | None = None  # 形状 (H,)、CLS トークンだけを L2 正規化したもの
    patches: np.ndarray | None = None  # 形状 (h, w, H)、全体ビューのパッチ格子（レジスター除外、プーリング後、float16）
    # タイルの正規化座標 (T, 4)（x0, y0, x1, y1 を画像の幅・高さで割ったもの）。画像の大きさが分かるときだけ入る
    # （FeatureNeed.tile_boxes なら必ず入る）。tile_vecs と同じ並び
    tile_boxes: np.ndarray | None = None
    view_patches: tuple[np.ndarray, ...] | None = None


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
    # 内訳。score = score1 × score2（第2段なしは score2 = None）。内訳のない古い結果は全て None
    score1: float | None = None  # 第1段（分類対象）の確率
    score2: float | None = None  # 第2段（振り分け先）の確率
    stage2_method: str | None = None  # "logreg" | "knn" | "none" | "mlp"


@dataclass(frozen=True)
class Neighbor:
    """分類した画像に似ている学習画像。"""

    sha256: str
    dest: str  # 振り分け先（相対パス）
    similarity: float


@dataclass(frozen=True)
class PredictionDetail:
    """候補の判定根拠。"unknown"・"mixed" の理由と、似ている学習画像を持つ。"""

    max_prob: float  # 第1段の最大確率（τ1 と比べる）
    max_sim: float  # 学習画像との最大類似度（τ2 と比べる）
    tau1: float
    tau2: float
    tile_targets: list[tuple[str, float]] = field(default_factory=list)  # タイルごとの第1候補と確率
    neighbors: list[Neighbor] = field(default_factory=list)  # 類似度の降順


@dataclass(frozen=True)
class FeatureSignature:
    model_id: str
    preprocess_version: int
    params: str = ""  # 前処理パラメータ（長辺・重なり・短辺下限）。変わると特徴も分類器も使えない
    # パッチ格子（パッチつきの構成のときだけ。params にも入っている）。DB に保存せず、比較・表示に使わない。
    # Trainer が版の metrics.patch_grid に記録するために読む
    patch_grid: int | None = field(default=None, compare=False, repr=False)


# 学習方法（Settings.head、ClassifierArtifact.head）のうち、特別な特徴が要るもの。ml/trainer.py の HEADS・
# VIEW_KINDS・PATCH_KINDS と一致させる（tests/unit/tc/test_head_selection.py）
VIEW_HEADS = frozenset({"view_mean", "view_attn", "view_mvt", "view_mvt_xy"})  # 全体＋タイルを統合（タイルが必要）
BOX_HEADS = frozenset({"view_mvt_xy"})  # タイルの座標も使う
PATCH_HEADS = frozenset({"patch_mean", "patch_xattn", "patch_xattn2"})  # 全体画像のパッチ格子（タイルは使わない）
HIERARCHICAL_HEADS = frozenset({"hierarchical", "hierarchical_1", "hierarchical_mean"})


@dataclass(frozen=True)
class FeatureNeed:
    """学習方法が必要とする特徴。既定（FeatureNeed()）は全体＋タイルの特徴だけ。

    patch_grid が None でなければ、全体ビューだけを抽出し CLS とパッチ格子（各軸この数以下に縮める。0 は全パッチ）
    も保存する別の構成（署名・キャッシュも別）になる。tile_boxes が真なら、タイルの座標を必ず付ける
    （古いキャッシュには画像の大きさがないので、画像のヘッダーを読んで補う）。
    """

    patch_grid: int | None = None
    tile_boxes: bool = False
    view_patches: bool = False


@dataclass(frozen=True)
class TrainPlan:
    """学習の開始時に1回だけ読む設定（学習方法、タイル、パッチ格子）。抽出・署名・学習で同じ値を使う。"""

    head: str
    train_with_tiles: bool
    patch_grid: int = 16  # パッチ特徴の方法だけが使う

    @property
    def need(self) -> FeatureNeed:
        return FeatureNeed(
            patch_grid=self.patch_grid if self.head in PATCH_HEADS | HIERARCHICAL_HEADS else None,
            tile_boxes=self.head in BOX_HEADS | HIERARCHICAL_HEADS and self.train_with_tiles,
            view_patches=self.head in HIERARCHICAL_HEADS,
        )


def bundle_need(metrics: Mapping[str, Any]) -> FeatureNeed | None:
    """版の推論に要る特徴（ModelBundle.metrics の head・train_with_tiles・patch_grid から決める。model.joblib を
    読まない）。パッチ格子の記録がないパッチ特徴の版は None（分からない）。"""
    h = metrics.get("head") or "logreg"
    if h in PATCH_HEADS | HIERARCHICAL_HEADS:
        grid = metrics.get("patch_grid")
        return None if grid is None else FeatureNeed(
            patch_grid=int(grid), tile_boxes=h in HIERARCHICAL_HEADS, view_patches=h in HIERARCHICAL_HEADS
        )
    return FeatureNeed(tile_boxes=h in BOX_HEADS and bool(metrics.get("train_with_tiles")))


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
    detail: PredictionDetail | None = None  # 古い結果では None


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
    detail: ProgressDetail | None = None  # メモリだけに持つ（DB には書かない。終了後は None）
    cancel_requested: bool = False  # 中止を受け付けた（次の進捗の報告で止まる）。メモリだけに持つ
    error: dict[str, str] | None = None  # {"code": ..., "message": ...}
    result: dict[str, Any] | None = None
    seen: bool = (
        False  # 終わった結果を画面に出した（DB の seen_at。未表示なら起動時に完了トーストを出す）
    )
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
