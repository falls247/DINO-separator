"""外部 API の入出力モデル（T0 所有、全ルーターが共有）。

フロントは openapi.json から型を生成する。列挙値は Literal で表す。JSON の形は T0a 6節に一致させる。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.contracts.errors import ErrorCode

WarningCode = Literal["FEW_IMAGES", "SINGLE_IMAGE_EXCLUDED", "DUPLICATES"]
ItemStatus = Literal["unclassified", "predicted", "held"]
HoldReason = Literal["auto", "user"]
ItemFlag = Literal["unknown", "mixed"]
ThemeName = Literal["light", "dark", "system"]
SortKey = Literal["score_desc", "score_asc", "filename_asc", "filename_desc"]
ActionType = Literal["save", "save_unknown", "hold", "unhold"]
OperationType = Literal["save", "save_unknown"]
DestArea = Literal["library", "unknown"]
JobKindName = Literal["train", "classify"]
JobStateName = Literal["queued", "running", "succeeded", "failed"]
JobPhaseName = Literal["scan", "extract", "fit", "evaluate", "predict"]
Stage2Method = Literal["logreg", "knn", "none", "mlp"]
# 学習方法（ADR-012、ADR-013）。mlp：全振り分け先の一括判定（ニューラルネット。既定）、logreg：分類対象→振り分け先の
# 2段階判定（ロジスティック回帰）、view_*：全体とタイルをまとめて判定（タイル統合ヘッド）、patch_*：全体画像の
# パッチ格子で判定（パッチ特徴のヘッド。パッチを別に保存する）
HeadName = Literal[
    "mlp", "logreg", "view_mean", "view_attn", "view_mvt", "view_mvt_xy", "patch_mean", "patch_xattn", "patch_xattn2",
    "hierarchical", "hierarchical_1", "hierarchical_mean"
]
HeadKind = HeadName  # 版に記録される学習方法（設定で選べるものと同じ）


class ErrorResponse(BaseModel):
    code: ErrorCode
    message: str


# ---------------------------------------------------------------- settings
class PathsSettings(BaseModel):
    library_root: str
    temp_dir: str
    unknown_dest: str | None = None
    data_dir: str


class TrainingSettings(BaseModel):
    excluded: list[str] = Field(default_factory=list)
    auto_prune_history: bool = False  # true のときだけ、学習の保存時に古い版を削除する


class ClassifierSettings(BaseModel):
    top_k: int = Field(3, ge=1)
    min_class_size: int = Field(5, ge=1)
    second_stage: bool = True
    tau1: float | None = None  # null は「自動」
    tau2: float | None = None
    train_with_tiles: bool = False
    global_weight: float = Field(0.5, ge=0, le=1)
    mixed_confidence: float = Field(0.7, ge=0, le=1)
    head: HeadName = "mlp"  # 学習方法。学習画面の選択欄で変える
    # パッチ特徴の学習方法（patch_*）で保存するパッチ格子（各軸この数以下に縮める）。全パッチ（0）は容量が大きい
    # （長辺 768 で 1 枚約 4.5 MiB）ので設定からは選ばせない
    patch_grid: int = Field(16, ge=1, le=32)


class ExtractorSettings(BaseModel):
    model_id: str
    model_path: str | None = (
        None  # 重みのローカルフォルダ（HF 形式）。指定時は model_id より優先し、ネットワークに出ない
    )
    long_side: int = Field(768, ge=64)
    tile_overlap: float = Field(0.2, ge=0, lt=1)
    min_short_side: int = Field(224, ge=1)
    batch_size: int = Field(8, ge=1)


class UploadSettings(BaseModel):
    max_size_mb: int = Field(50, ge=1)


class UiSettings(BaseModel):
    theme: ThemeName = "system"
    page_size: int = Field(200, ge=1)


class SettingsBody(BaseModel):
    paths: PathsSettings
    training: TrainingSettings
    classifier: ClassifierSettings
    extractor: ExtractorSettings
    upload: UploadSettings
    ui: UiSettings


class SettingsResponse(BaseModel):
    settings: SettingsBody
    config_path: str
    warnings: list[str] = Field(default_factory=list)
    requires_reextract: bool = False  # PUT でモデル ID・長辺上限が変わったとき true


# ---------------------------------------------------------------- library
class TreeNode(BaseModel):
    path: str
    name: str
    direct_count: int
    total_count: int
    excluded: bool
    excluded_by_parent: bool
    is_unknown_dest: bool
    warnings: list[WarningCode] = Field(default_factory=list)
    children: list[TreeNode] = Field(default_factory=list)


class LibraryTreeSummary(BaseModel):
    n_targets: int
    n_destinations: int
    n_images: int
    n_unhashed: int = 0  # ハッシュ未計算の画像数（学習の開始時に計算する）


class UnreadableImage(BaseModel):
    path: str
    reason: str


class LibraryTreeResponse(BaseModel):
    root: TreeNode
    summary: LibraryTreeSummary
    unreadable: list[UnreadableImage] = Field(default_factory=list)


class ExclusionsRequest(BaseModel):
    excluded: list[str]


class ExclusionsResponse(BaseModel):
    excluded: list[str]  # 正規化済み


class CreateFolderRequest(BaseModel):
    parent: str
    name: str


class CreateFolderResponse(BaseModel):
    path: str
    created: bool


# ---------------------------------------------------------------- inbox


class CandidateOut(BaseModel):
    path: str
    target: str
    score: float
    # 内訳。score = score1 × score2。内訳のない古い結果では null
    score1: float | None = None  # 第1段（分類対象）の確率
    score2: float | None = None  # 第2段（振り分け先）の確率。第2段なしは null
    stage2_method: Stage2Method | None = None


class NeighborOut(BaseModel):
    """分類した画像に似ている学習画像。サムネイルは GET /api/library-images/{sha256}/thumb。"""

    sha256: str
    dest: str
    similarity: float


class TileTargetOut(BaseModel):
    target: str
    prob: float


class PredictionDetailOut(BaseModel):
    """候補の判定根拠。「該当なし」は max_prob < tau1 または max_sim < tau2、
    「混在」は tile_targets（タイルごとの第1候補）で示す。neighbors は類似度の降順。"""

    max_prob: float
    max_sim: float
    tau1: float
    tau2: float
    tile_targets: list[TileTargetOut] = Field(default_factory=list)
    neighbors: list[NeighborOut] = Field(default_factory=list)


class InboxItem(BaseModel):
    id: str
    filename: str
    width: int
    height: int
    size_bytes: int
    # 画像の内容のハッシュ。フロントは画像の URL に付け、同じ名前で中身が変わったらキャッシュを使わない
    sha256: str
    status: ItemStatus
    hold_reason: HoldReason | None = None
    flags: list[ItemFlag] = Field(default_factory=list)
    candidates: list[CandidateOut] = Field(default_factory=list)
    detail: PredictionDetailOut | None = None  # 内訳のない古い結果・未分類は null
    model_version: int | None = None
    stale: bool = False
    added_at: datetime


class InboxCounts(BaseModel):
    unclassified: int
    predicted: int
    held: int


class InboxListResponse(BaseModel):
    items: list[InboxItem]
    total: int
    page: int
    page_size: int
    counts: InboxCounts


class UploadResult(BaseModel):
    filename: str
    ok: bool
    item_id: str | None = None
    stored_filename: str | None = None
    code: ErrorCode | None = None
    message: str | None = None


class UploadResponse(BaseModel):
    results: list[UploadResult]


class RescanResponse(BaseModel):
    added: int
    removed: int
    total: int


# ---------------------------------------------------------------- items / operations
class ItemAction(BaseModel):
    item_id: str
    type: ActionType
    dest_path: str | None = None  # save のときだけ必要


class ItemActionsRequest(BaseModel):
    actions: list[ItemAction]


class ItemActionResult(BaseModel):
    item_id: str
    ok: bool
    operation_id: str | None = None
    dest_path: str | None = None
    code: ErrorCode | None = None
    message: str | None = None


class ItemActionsResponse(BaseModel):
    results: list[ItemActionResult]


class Operation(BaseModel):
    id: str
    created_at: datetime
    type: OperationType
    item_id: str
    filename: str
    src_filename: str
    dest_area: DestArea
    dest_path: str  # dest_area からの相対
    undone: bool = False
    undone_at: datetime | None = None


class OperationsResponse(BaseModel):
    items: list[Operation]
    total: int


class UndoResponse(BaseModel):
    operation: Operation
    item_id: str
    restored_filename: str


# ---------------------------------------------------------------- jobs / train / classify
class JobProgressDetail(BaseModel):
    """進捗の内訳（types.ProgressDetail と同じ項目）。実行中だけ返す。"""

    stage: Literal["listing", "hashing"] | None = None
    todo: int | None = None
    computed: int = 0
    cached: int = 0
    failed: int = 0
    bytes_done: int = 0
    bytes_total: int = 0
    rate: float | None = None  # rate_unit が bytes なら B/秒、items なら枚/秒
    rate_unit: Literal["bytes", "items"] | None = None
    eta_s: float | None = None  # 残り時間の目安（秒）。速度が出るまでは None


class JobProgress(BaseModel):
    done: int
    total: int
    phase: JobPhaseName | None = None
    detail: JobProgressDetail | None = None


class JobError(BaseModel):
    code: ErrorCode
    message: str


class JobResponse(BaseModel):
    id: str
    kind: JobKindName
    state: JobStateName
    progress: JobProgress
    cancel_requested: bool = False  # 中止を受け付け、止まるのを待っている
    error: JobError | None = None
    result: dict[str, Any] | None = None
    seen: bool = False  # 終わった結果を画面に出した。false なら起動時に完了トーストを1回出す
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobStartResponse(BaseModel):
    job_id: str


class TrainWarning(BaseModel):
    code: WarningCode
    path: str
    message: str


class TrainSummary(BaseModel):
    n_targets: int
    n_destinations: int
    n_images: int
    n_new_since_last: int
    n_uncached: int  # 選択中の学習方法が使う特徴（パッチ特徴の方法ならパッチつき）が未計算の画像の数
    last_model_version: int | None = None
    warnings: list[TrainWarning] = Field(default_factory=list)


class HeadStatus(BaseModel):
    head: HeadName
    available: bool  # 今の環境・設定で学習を始められる
    reason: str | None = None  # 始められない理由（画面にそのまま出す）


class TrainHeads(BaseModel):
    """学習方法ごとの、学習を始められるか（`GET /api/train/heads`）。`POST /api/train` も同じ検査で拒否する。"""

    heads: list[HeadStatus]
    torch_available: bool  # torch を import できる（一括判定・タイル統合・パッチ特徴の学習に必要）
    gpu_available: bool  # CUDA の GPU を使える（なければ CPU で学習する。遅い）
    # パッチ格子の容量の目安：1 枚あたり patch_grid² × patch_channels × 2 バイト（float16）。短い軸は格子より
    # 小さくなるので上限の見積もり
    patch_channels: int
    free_bytes: int | None = None  # data_dir の空き容量。取れなければ None


class ClassifyRequest(BaseModel):
    item_ids: list[str] | None = None  # null は未分類すべて


# ---------------------------------------------------------------- models
class PerTargetStat(BaseModel):
    target: str
    precision: float
    recall: float
    support: int


class Confusion(BaseModel):
    labels: list[str]
    matrix: list[list[int]]


class Stage1Metrics(BaseModel):
    per_target: list[PerTargetStat]
    confusion: Confusion


class Stage2Metric(BaseModel):
    target: str
    method: Stage2Method
    n_classes: int
    accuracy: float | None = None


class ClassCount(BaseModel):
    path: str
    target: str
    count: int


class UnknownRate(BaseModel):
    target: str
    unknown_rate: float


class UnknownDetection(BaseModel):
    per_target: list[UnknownRate]
    mean_rate: float


class CvScores(BaseModel):
    max_prob: list[float]
    max_sim: list[float]


class TrainMetrics(BaseModel):
    head: HeadKind | None = None  # この版の学習方法。項目のない古い版は None（2段階判定で学習したもの）
    # タイルも学習に入れたか（学習開始時の classifier.train_with_tiles）。項目のない古い版は None
    train_with_tiles: bool | None = None
    # パッチ特徴の版だけ：特徴のパッチ格子（分類でも同じ格子で抽出する）。それ以外と古い版は None
    patch_grid: int | None = None
    n_samples: int
    n_targets: int
    n_destinations: int
    cv_folds: int
    duration_sec: float
    accuracy: float  # 振り分け先の単位
    top3_accuracy: float
    stage1: Stage1Metrics
    stage2: list[Stage2Metric]
    class_counts: list[ClassCount]
    warnings: list[TrainWarning] = Field(default_factory=list)
    unknown_detection: UnknownDetection
    cv_scores: CvScores  # 最大 2,000 件


class ModelSummary(BaseModel):
    version: int
    created_at: datetime
    n_images: int
    accuracy: float | None = None
    top3_accuracy: float | None = None
    head: HeadKind | None = None  # 学習方法。古い版は None（2段階判定で学習したもの）
    train_with_tiles: bool | None = None  # タイルも学習に入れたか。古い版は None（不明）
    patch_grid: int | None = None  # パッチ特徴の版のパッチ格子。それ以外は None
    active: bool
    usable: bool
    unusable_reason: str | None = None
    model_id: str


class Thresholds(BaseModel):
    tau1: float
    tau2: float


class CvCandidate(BaseModel):
    path: str  # 振り分け先の相対パス
    target: str
    score: float


class CvResultItem(BaseModel):
    """交差検証での1画像の結果（学習時の検証側の予測）。"""

    sha256: str
    path: str  # 正解ルートからの相対パス（学習時点）
    truth_target: str
    truth_dest: str
    predicted_target: str  # 第1段の予測（混同行列の列）
    candidates: list[CvCandidate]  # 上位3候補
    max_prob: float
    max_sim: float


class CvResultsPage(BaseModel):
    version: int
    available: bool  # false：この版には画像ごとの結果がない（cv_results.json なし）
    total: int
    page: int
    page_size: int
    items: list[CvResultItem]


class ModelDetail(ModelSummary):
    metrics: TrainMetrics
    thresholds: Thresholds


TreeNode.model_rebuild()
