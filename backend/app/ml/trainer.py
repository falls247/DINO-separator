"""2段階分類器の学習・評価（TC）。入力は特徴ベクトルだけで、DINOv3 に触れない。画像は、座標つきのタイル統合ヘッド
（view_mvt_xy）のときだけヘッダーを読んで大きさを取る（タイル座標のため）。

- 学習方法は Settings.head で選ぶ（ADR-012）
  - "mlp"：振り分け先を直接分類する MLP（`mlp_head.py`）。分類対象の確率は振り分け先の確率の和
  - "view_*"：全体とタイルを画像1枚の入力として統合するヘッド（`view_heads.py`、Issue #20）。評価の流れは MLP と
    同じ `_fit_flat`
  - "patch_*"：全体画像の CLS とパッチ格子を使うヘッド（`patch_heads.py`、Issue #21。パッチつきの特徴が必要）。
    評価の流れは `_fit_flat`
  - どれも学習画面で選べる（ADR-013）。学習できるかの事前の検査は `head_unavailable`（環境）と
    pipeline の `train_problem`（タイルとの組み合わせ）
  - "logreg"：第1段は分類対象のロジスティック回帰、第2段は分類対象ごとの振り分け先（logreg / knn / none）
- 成果物は `ClassifierArtifact` を joblib で `model.joblib` に保存する。Predictor も同じクラスを使う
- 評価は層化 K 分割 CV（画像単位。タイルは親画像と同じ分割に入れ、漏れを防ぐ）
"""

from __future__ import annotations

import json
import os
import time
import uuid
import warnings
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from app.contracts.api_models import TrainMetrics
from app.contracts.errors import AppError
from app.contracts.interfaces import Settings
from app.contracts.types import (
    Candidate,
    FeatureSignature,
    ImageFeatures,
    ModelBundle,
    ProgressFn,
    TrainingSample,
    TrainPlan,
)
from app.ml.heads import (
    FEATURES_GLOBAL_TILES,
    ClassifierHead,
    HeadInput,
    MlpImageHead,
    combine_rows,
)
from app.ml.hierarchical import (
    HIERARCHICAL_KINDS,
    HierarchicalImageHead,
    HierarchicalWeights,
    fit_hierarchical_head,
    hierarchical_config,
)
from app.ml.hierarchical import effective_epochs as hierarchical_epochs
from app.ml.hierarchical import train_steps as hierarchical_train_steps
from app.ml.mlp_head import BATCH as MLP_BATCH
from app.ml.mlp_head import (
    EPOCHS_GLOBAL,
    EPOCHS_TILES,
    MlpHead,
    effective_epochs,
    fit_mlp,
    mlp_config,
    torch_available,
)
from app.ml.patch_heads import (
    PATCH_KINDS,
    PatchHeadWeights,
    PatchImageHead,
    fit_patch_head,
    patch_config,
)
from app.ml.patch_heads import effective_epochs as patch_epochs
from app.ml.patch_heads import train_steps as patch_train_steps
from app.ml.view_heads import (
    VIEW_KINDS,
    ViewHeadWeights,
    ViewImageHead,
    fit_view_head,
    normalized_tile_boxes,
    view_config,
)
from app.ml.view_heads import effective_epochs as view_epochs
from app.ml.view_heads import train_steps as view_train_steps

ARTIFACT_FILE = "model.joblib"
CV_RESULTS_FILE = "cv_results.json"
SEED = 0
C_GRID = (10.0, 100.0, 1000.0)
MAX_ITER = 150
C_SELECT_MAX = 1000  # C の選択に使う画像数の上限
MAX_CV_SCORES = 2000
MIN_TOTAL_IMAGES = 6
KNN_K = 5
KNN_TEMPERATURE = 0.05
LOTO_TRAIN_PER_TARGET = 25  # 分類対象抜き検証で、学習側に使う1分類対象あたりの上限枚数
LOTO_TEST_PER_TARGET = 100
LOTO_GROUPS = 5  # MLP の分類対象抜き検証で、分類対象を分ける組の数（組ごとに1回学習する）
BLAS_THREADS = max(1, min(4, os.cpu_count() or 1))  # 多すぎると lbfgs が遅くなる（実測）
RANK_TARGETS = 3  # 振り分け先の候補を作るとき、第2段を適用する分類対象の数の下限
HEADS = ("mlp", "logreg", *VIEW_KINDS, *PATCH_KINDS, *HIERARCHICAL_KINDS)
# 推論にも torch を使う学習方法（Transformer 系。mlp・view_mean・view_attn の推論は numpy だけ）
TORCH_INFERENCE_HEADS = frozenset({"view_mvt", "view_mvt_xy", *PATCH_KINDS, *HIERARCHICAL_KINDS})
_GPU: list[bool] = []  # gpu_available の結果（torch の import は重いので1回だけ）


def gpu_available() -> bool:
    if not _GPU:
        ok = False
        if torch_available():
            try:
                import torch

                ok = bool(torch.cuda.is_available())
            except Exception:  # noqa: BLE001 - 壊れた torch は「GPU なし」と表示する
                ok = False
        _GPU.append(ok)
    return _GPU[0]


def head_input(kind: str, use_tiles: bool, f: ImageFeatures, where: object = "") -> HeadInput:
    """推論（SklearnPredictor）で、特徴 1 枚分のヘッドの入力を作る。足りない特徴は MODEL_NOT_READY。

    学習は `SklearnTrainer._head_inputs` が同じ形の入力を作る（足りなければ JOB_FAILED。座標がなければ画像の
    ヘッダーから作る）。入力の形を変えたら両方を直す。

    パッチ特徴のヘッドは CLS と全体画像のパッチ列 (h * w, H)、座標つき（view_mvt_xy でタイルあり）は座標を足す。
    """
    if kind in HIERARCHICAL_KINDS:
        if (
            f.view_patches is None
            or f.tile_boxes is None
            or len(f.view_patches) != len(f.tile_vecs) + 1
            or len(f.tile_boxes) != len(f.tile_vecs)
        ):
            raise AppError("MODEL_NOT_READY", f"view patches and coordinates are required: {where}")
        return HeadInput(f.global_vec, f.tile_vecs, tile_boxes=f.tile_boxes, patches=f.view_patches)
    if kind in PATCH_KINDS:
        if f.cls_vec is None or f.patches is None:
            raise AppError("MODEL_NOT_READY", f"patch features are required for {kind}: {where}")
        return HeadInput(f.global_vec, f.tile_vecs, patches=[_flat(f.patches)], cls_vec=f.cls_vec)
    if kind in VIEW_KINDS and VIEW_KINDS[kind][1] and use_tiles:
        if f.tile_boxes is None:
            raise AppError("MODEL_NOT_READY", f"tile coordinates are required for {kind}: {where}")
        return HeadInput(f.global_vec, f.tile_vecs, f.tile_boxes)
    return HeadInput(f.global_vec, f.tile_vecs)


class _PlanSettings:
    """Settings のうち、学習の開始時に読んだ値（TrainPlan）だけを差し替える。"""

    def __init__(self, inner: Settings, plan: TrainPlan) -> None:
        self._inner = inner
        self._plan = plan

    @property
    def head(self) -> str:
        return self._plan.head

    @property
    def train_with_tiles(self) -> bool:
        return self._plan.train_with_tiles

    @property
    def patch_grid(self) -> int:
        return self._plan.patch_grid

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- model
@dataclass
class Stage2Model:
    method: str  # "logreg" | "knn" | "none"
    dests: list[str]  # 振り分け先（相対パス）。クラス順
    clf: LogisticRegression | None = None
    clf_classes: list[int] = field(default_factory=list)  # clf.classes_ に対応する dests の添字
    knn_idx: np.ndarray | None = None  # 参照行列 ref の行番号
    knn_labels: np.ndarray | None = None  # dests の添字

    def proba(self, rows: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """形状 (n_rows, len(dests)) の確率。"""
        n = rows.shape[0]
        out = np.zeros((n, len(self.dests)), dtype=np.float64)
        if self.method == "none":
            # clf_classes は、CV の学習側に1クラスしかなかった場合のそのクラス番号
            out[:, self.clf_classes[0] if self.clf_classes else 0] = 1.0
        elif self.method == "logreg" and self.clf is not None:
            out[:, self.clf_classes] = self.clf.predict_proba(rows)
        elif self.method == "knn" and self.knn_idx is not None and self.knn_labels is not None:
            sims = rows @ ref[self.knn_idx].T  # (n, m)
            k = min(KNN_K, sims.shape[1])
            top = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            for r in range(n):
                s = sims[r, top[r]]
                w = np.exp((s - s.max()) / KNN_TEMPERATURE)
                np.add.at(out[r], self.knn_labels[top[r]], w)
            out /= out.sum(axis=1, keepdims=True)
        else:  # pragma: no cover - 壊れた成果物
            raise AppError("INTERNAL", "invalid stage2 model")
        return out


@dataclass
class ClassifierArtifact:
    targets: list[str]
    stage1: LogisticRegression | None  # 分類対象が1つのときは None（実際は学習できない）
    stage2: dict[str, Stage2Model]
    ref: np.ndarray  # 学習画像の global 特徴 (N, D)、float16
    second_stage: bool
    train_with_tiles: bool
    c_value: float
    # ref の各行の画像（sha256）。古い版にはなく、None なら「似ている学習画像」を出さない
    ref_sha: list[str] | None = None
    ref_dest: list[str] | None = None  # ref の各行の振り分け先（相対パス）
    # 学習方法。以下の項目は追加のみで、既定値を持つ（項目のない古い model.joblib は "logreg" として読める）
    head: str = "logreg"
    mlp: MlpHead | None = None  # head == "mlp" のときの重み
    # MLP の出力の列。second_stage で学習した版は振り分け先、そうでなければ分類対象
    classes: list[str] | None = None
    class_target: list[int] | None = None  # 各列の分類対象（targets の添字）
    # ヘッドの設定（種別 head ごとに決まる。MLP は構造と学習の定数の記録で、推論には使わない）と必要な特徴の形式。
    # 項目のない古い版は None（空の設定、全体 + タイル）。旧コードが新しい版を読んでも、足した項目は無視される
    head_config: dict[str, Any] | None = None
    feature_format: str | None = None
    view: ViewHeadWeights | None = None  # head が VIEW_KINDS のときの重み
    patch: PatchHeadWeights | None = None  # head が PATCH_KINDS のときの重み
    hierarchical: HierarchicalWeights | None = None

    def ref32(self) -> np.ndarray:
        return self.ref.astype(np.float32)

    def image_head(self) -> ClassifierHead:
        """画像単位の確率を出すヘッド（学習の評価と推論が共通で使う）。2段階判定（logreg）の版は呼ばない。"""
        if self.class_target is not None:
            if self.head == "mlp" and self.mlp is not None:
                return MlpImageHead(self.mlp)
            if self.head in VIEW_KINDS and self.view is not None:
                return ViewImageHead(self.head, self.view)
            if self.head in PATCH_KINDS and self.patch is not None:
                return PatchImageHead(self.head, self.patch)
            if self.head in HIERARCHICAL_KINDS and self.hierarchical is not None:
                return HierarchicalImageHead(self.head, self.hierarchical)
        raise AppError("MODEL_NOT_READY", f"model artifact is incomplete or unsupported: {self.head}")

    def required_features(self) -> str:
        """この版を使うのに必要な特徴の形式。項目のない古い版は全体 + タイル。"""
        return self.feature_format or FEATURES_GLOBAL_TILES

    def stage1_proba(self, rows: np.ndarray) -> np.ndarray:
        assert self.stage1 is not None
        out = np.zeros((rows.shape[0], len(self.targets)), dtype=np.float64)
        out[:, [int(c) for c in self.stage1.classes_]] = self.stage1.predict_proba(rows)
        return out


def rank_destinations(
    p1: np.ndarray,
    rows: np.ndarray,
    targets: Sequence[str],
    stage2: Mapping[str, Stage2Model],
    ref: np.ndarray,
    second_stage: bool,
    global_weight: float,
    top_k: int,
) -> list[Candidate]:
    """第1段 × 第2段のスコアで、振り分け先をスコア降順に最大 top_k 件返す。"""
    order = np.argsort(-p1)[: max(top_k, RANK_TARGETS)]
    cands: list[Candidate] = []
    for ti in order:
        t = targets[int(ti)]
        score1 = float(p1[ti])
        model = stage2.get(t)
        if not second_stage or model is None:
            cands.append(Candidate(t, t, score1, score1, None, "none"))
        elif len(model.dests) == 1:
            cands.append(Candidate(model.dests[0], t, score1, score1, 1.0, "none"))
        else:
            p2 = combine_rows(model.proba(rows, ref), global_weight)
            for di, dest in enumerate(model.dests):
                s2 = float(p2[di])
                cands.append(Candidate(dest, t, score1 * s2, score1, s2, model.method))
    cands.sort(key=lambda c: (-c.score, c.path))
    return [
        Candidate(c.path, c.target, _clip01(c.score), c.score1, c.score2, c.stage2_method)
        for c in cands[:top_k]
    ]


def to_targets(p: np.ndarray, class_target: Sequence[int], n_targets: int) -> np.ndarray:
    """クラス（振り分け先）の確率を、分類対象ごとの和にする。最後の軸がクラス。"""
    out = np.zeros((*p.shape[:-1], n_targets), dtype=np.float64)
    np.add.at(out, (..., np.asarray(class_target, dtype=int)), p)
    return out


def rank_flat(
    pc: np.ndarray,
    classes: Sequence[str],
    class_target: Sequence[int],
    targets: Sequence[str],
    by_dest: bool,
    top_k: int,
) -> list[Candidate]:
    """MLP の確率（画像1枚ぶん、形状 (K,)）から候補を作る。

    by_dest が真なら振り分け先の単位（score1 = 分類対象の確率の和、score2 = score / score1）、
    偽なら分類対象の単位にまとめる。
    """
    pt = to_targets(pc, class_target, len(targets))
    cands: list[Candidate] = []
    if by_dest:
        n_dests = Counter(class_target)
        for ci in np.argsort(-pc)[:top_k]:
            ti = int(class_target[int(ci)])
            score, s1 = float(pc[ci]), float(pt[ti])
            if n_dests[ti] == 1:
                cands.append(Candidate(classes[int(ci)], targets[ti], score, s1, 1.0, "none"))
            else:
                s2 = score / s1 if s1 > 0 else 0.0
                cands.append(Candidate(classes[int(ci)], targets[ti], score, s1, s2, "mlp"))
    else:
        for ti in np.argsort(-pt)[:top_k]:
            t = targets[int(ti)]
            cands.append(Candidate(t, t, float(pt[ti]), float(pt[ti]), None, "none"))
    cands.sort(key=lambda c: (-c.score, c.path))
    return [
        Candidate(c.path, c.target, _clip01(c.score), c.score1, c.score2, c.stage2_method)
        for c in cands
    ]


def _clip01(v: float) -> float:
    return float(min(max(v, 0.0), 1.0))


# --------------------------------------------------------------------------- helpers
def _rel_to_root(path: Path, root: Path) -> str:
    for r in (root, root.resolve()):
        try:
            return path.relative_to(r).as_posix()
        except ValueError:
            continue
    return path.as_posix()

def _inv_weights(y: np.ndarray) -> dict[Any, float]:
    classes, counts = np.unique(y, return_counts=True)
    total = counts.sum()
    return {c: float(total / (len(classes) * n)) for c, n in zip(classes, counts, strict=True)}


def _lr(c: float, y: np.ndarray) -> LogisticRegression:
    return LogisticRegression(
        C=c, max_iter=MAX_ITER, class_weight=_inv_weights(y), random_state=SEED, tol=1e-4
    )


def _fit_lr(c: float, x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    clf = _lr(c, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 収束警告は評価に影響しない範囲で無視
        clf.fit(x, y)
    return clf


def _flat(grid: np.ndarray) -> np.ndarray:
    """パッチ格子 (h, w, H) を行優先の列 (h * w, H) に。メモリマップは読まずに形だけ変える。"""
    return grid.reshape(-1, grid.shape[-1])


def _percentile(values: np.ndarray, q: float, default: float) -> float:
    return float(np.percentile(values, q)) if values.size else default


class _Image:
    """学習に使う1画像。"""

    __slots__ = ("abs_path", "boxes", "cls", "dest", "g", "idx", "patches", "sha", "target", "tiles", "view_patches")

    def __init__(self, idx: int, s: TrainingSample, f: ImageFeatures) -> None:
        self.idx = idx
        self.sha = s.ref.sha256
        self.target = s.target
        self.dest = s.dest_path
        self.abs_path = s.ref.abs_path
        self.g = np.asarray(f.global_vec, dtype=np.float32)
        t = np.asarray(f.tile_vecs, dtype=np.float32)
        self.tiles = (
            t.reshape(-1, self.g.shape[0]) if t.size else np.zeros((0, self.g.shape[0]), np.float32)
        )
        self.cls = f.cls_vec  # パッチつきの特徴ストアの特徴だけが持つ。patches はメモリマップのまま持つ（コピーしない）
        self.patches = f.patches
        self.view_patches = f.view_patches
        self.boxes = f.tile_boxes  # 特徴ストアが画像の大きさを知っていればタイルの座標

    def rows(self) -> np.ndarray:
        return np.vstack([self.g[None, :], self.tiles]) if len(self.tiles) else self.g[None, :]


# --------------------------------------------------------------------------- trainer
class SklearnTrainer:
    """Trainer の実装。`fit` は data_dir 配下の一時フォルダに成果物を書き、version=0 の bundle を返す。"""

    def __init__(self, settings: Settings) -> None:
        self._s = settings

    # ---- data preparation
    def _prepare(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        min_class_size: int,
        head: str = "logreg",
    ) -> tuple[list[_Image], list[dict[str, str]]]:
        warns: list[dict[str, str]] = []
        seen: dict[str, str] = {}
        kept: list[TrainingSample] = []
        for s in sorted(samples, key=lambda s: (s.target, s.dest_path, s.ref.sha256)):
            if s.ref.sha256 not in features:
                continue
            if s.ref.sha256 in seen:
                other = seen[s.ref.sha256]
                msg = "identical image already used"
                if other != s.dest_path:
                    msg = f"identical image also in {other}; ignored here"
                warns.append({"code": "DUPLICATES", "path": s.dest_path, "message": msg})
                continue
            seen[s.ref.sha256] = s.dest_path
            kept.append(s)
        # 画像1枚だけのクラスを外す
        counts = Counter(s.dest_path for s in kept)
        final: list[TrainingSample] = []
        for s in kept:
            if counts[s.dest_path] < 2:
                warns.append(
                    {
                        "code": "SINGLE_IMAGE_EXCLUDED",
                        "path": s.dest_path,
                        "message": "only 1 image; excluded from training",
                    }
                )
            else:
                final.append(s)
        counts = Counter(s.dest_path for s in final)
        for dest, n in sorted(counts.items()):
            if n < min_class_size:
                # 文言は画面（WarningSummary.tsx の describe）が正規表現で読む。変えたら両方を直す
                note = "stage2 uses kNN" if head == "logreg" else "accuracy may be low"
                warns.append(
                    {
                        "code": "FEW_IMAGES",
                        "path": dest,
                        "message": f"{n} images (< {min_class_size}); {note}",
                    }
                )
        images = [_Image(i, s, features[s.ref.sha256]) for i, s in enumerate(final)]
        return images, warns

    def _head_inputs(self, images: Sequence[_Image], kind: str, use_tiles: bool) -> list[HeadInput]:
        """画像ごとのヘッドの入力。座標を使うヘッドでは、画像の大きさから preprocess と同じ格子の座標を足す。

        パッチ特徴のヘッドでは CLS と全体画像のパッチ列 (h * w, H) を渡す（タイルは使わない）。
        """
        if kind in HIERARCHICAL_KINDS:
            if not use_tiles:
                raise AppError("JOB_FAILED", "hierarchical heads require tiles; set train_with_tiles to true")
            result = []
            for im in images:
                if (
                    im.view_patches is None
                    or im.boxes is None
                    or len(im.boxes) != len(im.tiles)
                    or len(im.view_patches) != len(im.tiles) + 1
                ):
                    raise AppError("JOB_FAILED", f"view patches and coordinates are required: {im.abs_path}")
                result.append(HeadInput(im.g, im.tiles, tile_boxes=im.boxes, patches=im.view_patches))
            return result
        if kind in PATCH_KINDS:
            if use_tiles:
                raise AppError("JOB_FAILED", "patch heads use the whole image only; set train_with_tiles to false")
            out = []
            for im in images:
                if im.cls is None or im.patches is None:
                    raise AppError(
                        "JOB_FAILED", f"patch features are required (feature store with patch_grid): {im.abs_path}"
                    )
                out.append(HeadInput(im.g, im.tiles, patches=[_flat(im.patches)], cls_vec=im.cls))
            return out
        if kind not in VIEW_KINDS or not VIEW_KINDS[kind][1] or not use_tiles:
            return [HeadInput(im.g, im.tiles) for im in images]
        s = self._s
        out = []
        for im in images:
            if im.boxes is not None and len(im.boxes) == len(im.tiles):  # 特徴ストアが付けた座標
                out.append(HeadInput(im.g, im.tiles, im.boxes))
                continue
            try:
                boxes = normalized_tile_boxes(im.abs_path, float(s.tile_overlap), int(s.min_short_side))
            except OSError as e:
                raise AppError("JOB_FAILED", f"cannot read image size for tile coordinates: {im.abs_path}") from e
            if len(boxes) != len(im.tiles):
                # 特徴を計算したときと前処理の設定（tile_overlap・min_short_side）が違う
                raise AppError("JOB_FAILED", f"tile layout does not match the cached features: {im.abs_path}")
            out.append(HeadInput(im.g, im.tiles, boxes))
        return out

    def _write_cv_results(
        self,
        path: Path,
        images: Sequence[_Image],
        targets: Sequence[str],
        pred_t: np.ndarray,
        max_prob: np.ndarray,
        max_sim: np.ndarray,
        cands: Mapping[int, Sequence[Candidate]],
    ) -> None:
        """交差検証の画像ごとの結果（検証側の予測）を保存する。版のフォルダごと消える。"""
        root = Path(self._s.library_root)
        items = []
        for k, im in enumerate(images):
            items.append(
                {
                    "sha256": im.sha,
                    "path": _rel_to_root(im.abs_path, root),
                    "truth_target": im.target,
                    "truth_dest": im.dest,
                    "predicted_target": targets[int(pred_t[k])],
                    "candidates": [
                        {"path": c.path, "target": c.target, "score": round(c.score, 5)}
                        for c in cands.get(k, ())
                    ],
                    "max_prob": round(float(max_prob[k]), 5),
                    "max_sim": round(float(max_sim[k]), 5),
                }
            )
        path.write_text(
            json.dumps({"version": 1, "items": items}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )

    # ---- public
    def plan(self) -> TrainPlan:
        s = self._s
        return TrainPlan(
            head=str(s.head),
            train_with_tiles=bool(s.train_with_tiles),
            patch_grid=int(getattr(s, "patch_grid", 16)),
        )

    def head_unavailable(self, head: str) -> str | None:
        if head not in HEADS:
            return f"未知の学習方法: {head}"
        if head != "logreg" and not torch_available():
            # 黙ってロジスティック回帰に切り替えない（同じ設定で結果が変わるのを避ける）
            return (
                "この学習方法には torch が必要（`uv sync` で依存グループ ml を入れるか、"
                "学習方法を「ロジスティック回帰（2段階）」に変える）"
            )
        return None

    def gpu_available(self) -> bool:
        return gpu_available()

    def fit(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        signature: FeatureSignature,
        on_progress: ProgressFn | None = None,
        plan: TrainPlan | None = None,
    ) -> ModelBundle:
        if plan is not None:  # 開始時に読んだ値で学習する（途中で設定が変わっても混ざらない）
            return SklearnTrainer(cast(Settings, _PlanSettings(self._s, plan))).fit(
                samples, features, signature, on_progress
            )
        head = str(self._s.head)
        if head not in HEADS:
            raise AppError("INTERNAL", f"unknown classifier head: {head!r} (choose from {HEADS})")
        reason = self.head_unavailable(head)
        if reason is not None:
            raise AppError("JOB_FAILED", reason)
        with threadpool_limits(limits=BLAS_THREADS):
            if head != "logreg":
                return self._fit_flat(samples, features, signature, on_progress, head)
            return self._fit_logreg(samples, features, signature, on_progress)

    def _fit_logreg(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        signature: FeatureSignature,
        on_progress: ProgressFn | None,
    ) -> ModelBundle:
        t0 = time.monotonic()
        s = self._s
        min_class_size = int(s.min_class_size)
        images, warns = self._prepare(samples, features, min_class_size)
        targets = sorted({im.target for im in images})
        if len(targets) < 2 or len(images) < MIN_TOTAL_IMAGES:
            raise AppError(
                "NOT_ENOUGH_DATA",
                f"need at least 2 targets and {MIN_TOTAL_IMAGES} images "
                f"(got {len(targets)} targets, {len(images)} images)",
            )
        use_tiles = bool(s.train_with_tiles)
        second_stage = bool(s.second_stage)
        gw = float(s.global_weight)

        n = len(images)
        t_idx = {t: i for i, t in enumerate(targets)}
        y_t = np.array([t_idx[im.target] for im in images])
        g_mat = np.stack([im.g for im in images])

        # 分割：分類対象で層化。枚数が少ない分類対象に合わせて分割数を減らす
        t_counts = np.bincount(y_t)
        n_splits = int(max(2, min(5, int(np.min(t_counts)))))
        folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(g_mat, y_t))

        total_steps = (len(C_GRID) + 1) * n_splits + 1 + n_splits + len(targets)
        step = 0

        def tick(phase: str) -> None:
            nonlocal step
            step += 1
            if on_progress:
                on_progress(step, total_steps, phase)

        def train_rows(idxs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            xs, ys = [g_mat[idxs]], [y_t[idxs]]
            if use_tiles:
                for i in idxs:
                    tl = images[int(i)].tiles
                    if len(tl):
                        xs.append(tl)
                        ys.append(np.full(len(tl), y_t[i]))
            return np.vstack(xs), np.concatenate(ys)

        def predict_p1(clf: LogisticRegression, idxs: np.ndarray) -> np.ndarray:
            """held-out 画像ごとの第1段の確率（全体ビューとタイルを合成）。形状 (len(idxs), T)。"""
            rows = [images[int(i)].rows() for i in idxs]
            allp = clf.predict_proba(np.vstack(rows))
            full = np.zeros((allp.shape[0], len(targets)))
            full[:, clf.classes_] = allp
            out = np.zeros((len(idxs), len(targets)))
            pos = 0
            for k, r in enumerate(rows):
                out[k] = combine_rows(full[pos : pos + len(r)], gw)
                pos += len(r)
            return out

        # ---- C の選択：5 分割 CV で比べる。多いときは部分標本（C_SELECT_MAX 枚）で比べて時間を抑える
        sub_idx = np.arange(n)
        if n > C_SELECT_MAX:
            sub_idx = np.sort(np.random.default_rng(SEED).choice(n, C_SELECT_MAX, replace=False))
        c_best = C_GRID[0]
        if len(C_GRID) > 1:
            sub_y = y_t[sub_idx]
            sub_counts = np.bincount(sub_y, minlength=len(targets))
            sub_ok = len(sub_idx) == n or np.min(sub_counts[sub_counts > 0]) >= 2
            sel_folds = (
                folds
                if len(sub_idx) == n
                else (
                    [
                        (sub_idx[a], sub_idx[b])
                        for a, b in StratifiedKFold(
                            int(max(2, min(5, int(np.min(sub_counts[sub_counts > 0]))))),
                            shuffle=True,
                            random_state=SEED,
                        ).split(g_mat[sub_idx], sub_y)
                    ]
                    if sub_ok
                    else folds
                )
            )
            best_key: tuple[float, float] | None = None
            for c in C_GRID:
                oof_c = np.zeros((n, len(targets)))
                for tr, te in sel_folds:
                    x, y = train_rows(tr)
                    oof_c[te] = predict_p1(_fit_lr(c, x, y), te)
                    tick("fit")
                rows_i = np.unique(np.concatenate([te for _, te in sel_folds]))
                p = oof_c[rows_i]
                acc = float((p.argmax(axis=1) == y_t[rows_i]).mean())
                ll = float(
                    -np.log(np.clip(p[np.arange(len(rows_i)), y_t[rows_i]], 1e-9, 1.0)).mean()
                )
                if best_key is None or (acc, -ll) > best_key:  # 同点なら小さい C（先に試したもの）
                    best_key, c_best = (acc, -ll), c
        # 選んだ C で全体の CV を回し、検証側の確率を評価に使う
        oof_p1 = np.zeros((n, len(targets)))
        for tr, te in folds:
            x, y = train_rows(tr)
            oof_p1[te] = predict_p1(_fit_lr(c_best, x, y), te)
            tick("fit")

        # ---- 最終の第1段
        x_all, y_all = train_rows(np.arange(n))
        stage1 = _fit_lr(c_best, x_all, y_all)
        tick("fit")

        # ---- 第2段（最終）
        dests_by_target: dict[str, list[str]] = defaultdict(list)
        for im in images:
            if im.dest not in dests_by_target[im.target]:
                dests_by_target[im.target].append(im.dest)
        for t in dests_by_target:
            dests_by_target[t].sort()
        dest_counts = Counter(im.dest for im in images)

        def method_for(t: str) -> str:
            if not second_stage or len(dests_by_target[t]) == 1:
                return "none"
            if any(dest_counts[d] < min_class_size for d in dests_by_target[t]):
                return "knn"
            return "logreg"

        def build_stage2(t: str, idxs: np.ndarray) -> Stage2Model:
            """idxs（画像番号）のうち分類対象 t の画像で第2段を作る。"""
            dests = dests_by_target[t]
            method = method_for(t)
            sub = np.array([i for i in idxs if images[int(i)].target == t], dtype=int)
            labels = np.array([dests.index(images[int(i)].dest) for i in sub], dtype=int)
            if method == "none" or len(set(labels.tolist())) < 2:
                if method != "none" and len(
                    sub
                ):  # 学習側に1クラスしかない（CV の分割で起こりうる）
                    return Stage2Model("none", dests, None, [int(labels[0])] if len(labels) else [])
                return Stage2Model("none", dests)
            if method == "knn":
                return Stage2Model("knn", dests, knn_idx=sub, knn_labels=labels)
            xs, ys = [g_mat[sub]], [labels]
            if use_tiles:
                for i, lab in zip(sub, labels, strict=True):
                    tl = images[int(i)].tiles
                    if len(tl):
                        xs.append(tl)
                        ys.append(np.full(len(tl), lab))
            y2 = np.concatenate(ys)
            clf = _fit_lr(c_best, np.vstack(xs), y2)
            return Stage2Model("logreg", dests, clf=clf, clf_classes=[int(k) for k in clf.classes_])

        ref16 = g_mat.astype(np.float16)
        ref_eval = ref16.astype(np.float32)
        all_idx = np.arange(n)
        stage2_final = {t: build_stage2(t, all_idx) for t in targets}

        # ---- 第2段・振り分け先の評価（分割ごとに、自分の分類対象の第2段だけ分割版にする）
        top3_hits = 0
        top1_hits = 0
        s2_hits: dict[str, list[int]] = defaultdict(list)
        max_sim = np.zeros(n)
        cv_cands: dict[int, list[Candidate]] = {}
        for tr, te in folds:
            fold_s2 = {t: build_stage2(t, tr) for t in targets}
            sim_mat = g_mat[te] @ g_mat[tr].T
            max_sim[te] = sim_mat.max(axis=1)
            for i in te:
                im = images[int(i)]
                rows = im.rows()
                s2 = dict(stage2_final)
                s2[im.target] = fold_s2[im.target]
                cands = rank_destinations(
                    oof_p1[i], rows, targets, s2, ref_eval, second_stage, gw, 3
                )
                truth = im.dest if second_stage else im.target
                cv_cands[int(i)] = cands
                paths = [c.path for c in cands]
                top1_hits += int(bool(paths) and paths[0] == truth)
                top3_hits += int(truth in paths)
                m = fold_s2[im.target]
                if second_stage and m.method != "none":
                    p2 = combine_rows(m.proba(rows, ref_eval), gw)
                    s2_hits[im.target].append(int(m.dests[int(np.argmax(p2))] == im.dest))
            tick("evaluate")

        # ---- しきい値
        pred_t = oof_p1.argmax(axis=1)
        max_prob = oof_p1.max(axis=1)
        correct = pred_t == y_t
        auto_tau1 = _percentile(max_prob[correct], 5.0, 0.0)
        auto_tau2 = _percentile(max_sim, 5.0, 0.0)
        tau1 = float(s.tau1) if s.tau1 is not None else auto_tau1
        tau2 = float(s.tau2) if s.tau2 is not None else auto_tau2

        # ---- 分類対象抜き検証
        rng = np.random.default_rng(SEED)
        unknown_rates: list[dict[str, Any]] = []
        for ti, t in enumerate(targets):
            others = [t2 for t2 in range(len(targets)) if t2 != ti]
            tr_idx: list[int] = []
            for o in others:
                members = np.flatnonzero(y_t == o)
                if len(members) > LOTO_TRAIN_PER_TARGET:
                    members = rng.choice(members, LOTO_TRAIN_PER_TARGET, replace=False)
                tr_idx.extend(members.tolist())
            te_idx = np.flatnonzero(y_t == ti)
            if len(te_idx) > LOTO_TEST_PER_TARGET:
                te_idx = rng.choice(te_idx, LOTO_TEST_PER_TARGET, replace=False)
            tr_arr = np.array(sorted(tr_idx))
            sims = (g_mat[te_idx] @ g_mat[np.flatnonzero(y_t != ti)].T).max(axis=1)
            if len(others) >= 2:
                x, y = train_rows(tr_arr)
                clf = _fit_lr(c_best, x, y)
                probs = predict_p1(clf, te_idx).max(axis=1)
            else:
                probs = np.ones(len(te_idx))
            rate = float(np.mean((probs < tau1) | (sims < tau2)))
            unknown_rates.append({"target": t, "unknown_rate": rate})
            tick("evaluate")

        stage2_metrics = []
        for t in targets:
            hits = s2_hits.get(t)
            m = stage2_final[t]
            stage2_metrics.append(
                {
                    "target": t,
                    "method": m.method,
                    "n_classes": len(dests_by_target[t]) if second_stage else 1,
                    "accuracy": float(np.mean(hits)) if hits else None,
                }
            )
        artifact = ClassifierArtifact(
            targets=targets,
            stage1=stage1,
            stage2=stage2_final,
            ref=ref16,
            second_stage=second_stage,
            train_with_tiles=use_tiles,
            c_value=c_best,
            ref_sha=[im.sha for im in images],
            ref_dest=[im.dest for im in images],
        )
        return self._finish(
            artifact,
            images,
            y_t,
            oof_p1,
            max_sim,
            cv_cands,
            (top1_hits, top3_hits),
            n_splits,
            stage2_metrics,
            warns,
            unknown_rates,
            rng,
            (auto_tau1, auto_tau2),
            signature,
            t0,
        )

    def _finish(
        self,
        artifact: ClassifierArtifact,
        images: Sequence[_Image],
        y_t: np.ndarray,
        oof_pt: np.ndarray,
        max_sim: np.ndarray,
        cv_cands: Mapping[int, Sequence[Candidate]],
        hits: tuple[int, int],
        n_splits: int,
        stage2_metrics: list[dict[str, Any]],
        warns: list[dict[str, str]],
        unknown_rates: list[dict[str, Any]],
        rng: np.random.Generator,
        auto_tau: tuple[float, float],
        signature: FeatureSignature,
        t0: float,
    ) -> ModelBundle:
        """指標を組み立て、成果物と cv_results.json を一時フォルダに書く（学習方法に共通）。

        oof_pt は検証側の分類対象の確率 (n, T)、hits は (第1候補の正解数, 上位3候補の正解数)。
        """
        s = self._s
        targets = artifact.targets
        n = len(images)
        pred_t = oof_pt.argmax(axis=1)
        max_prob = oof_pt.max(axis=1)
        dest_counts = Counter(im.dest for im in images)
        dest_target = {im.dest: im.target for im in images}
        per_target = []
        for ti, t in enumerate(targets):
            tp = int(((pred_t == ti) & (y_t == ti)).sum())
            n_pred = int((pred_t == ti).sum())
            support = int((y_t == ti).sum())
            per_target.append(
                {
                    "target": t,
                    "precision": tp / n_pred if n_pred else 0.0,
                    "recall": tp / support if support else 0.0,
                    "support": support,
                }
            )
        cm = confusion_matrix(y_t, pred_t, labels=list(range(len(targets))))
        sel = np.arange(n)
        if n > MAX_CV_SCORES:
            sel = np.sort(rng.choice(n, MAX_CV_SCORES, replace=False))
        metrics = TrainMetrics.model_validate(
            {
                "head": artifact.head,
                "train_with_tiles": artifact.train_with_tiles,
                # 分類でも同じ格子で抽出する（bundle_need）。特徴ストアの署名が持つ、実際に使った格子
                "patch_grid": signature.patch_grid if artifact.head in PATCH_KINDS or artifact.head in HIERARCHICAL_KINDS else None,
                "n_samples": n,
                "n_targets": len(targets),
                "n_destinations": len(dest_counts),
                "cv_folds": n_splits,
                "duration_sec": round(time.monotonic() - t0, 3),
                "accuracy": hits[0] / n,
                "top3_accuracy": hits[1] / n,
                "stage1": {
                    "per_target": per_target,
                    "confusion": {"labels": targets, "matrix": cm.tolist()},
                },
                "stage2": stage2_metrics,
                "class_counts": [
                    {"path": d, "target": dest_target[d], "count": c}
                    for d, c in sorted(dest_counts.items())
                ],
                "warnings": warns,
                "unknown_detection": {
                    "per_target": unknown_rates,
                    "mean_rate": float(np.mean([r["unknown_rate"] for r in unknown_rates])),
                },
                "cv_scores": {
                    "max_prob": [round(float(v), 5) for v in max_prob[sel]],
                    "max_sim": [round(float(v), 5) for v in max_sim[sel]],
                },
            }
        ).model_dump()

        out_dir = Path(s.data_dir) / "models" / "_tmp" / f"fit-{uuid.uuid4().hex[:12]}"
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, out_dir / ARTIFACT_FILE, compress=3)
        self._write_cv_results(
            out_dir / CV_RESULTS_FILE, images, targets, pred_t, max_prob, max_sim, cv_cands
        )
        return ModelBundle(
            version=0,
            artifact_dir=out_dir,
            metrics=metrics,
            thresholds={"tau1": auto_tau[0], "tau2": auto_tau[1]},
            signature=signature,
            feature_dim=int(images[0].g.shape[0]),
            n_images=n,
            created_at=datetime.now(UTC),
        )

    # ---- MLP・タイル統合ヘッド
    def _fit_flat(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        signature: FeatureSignature,
        on_progress: ProgressFn | None,
        kind: str = "mlp",
    ) -> ModelBundle:
        """振り分け先（second_stage が偽なら分類対象）を1つのヘッドで直接分類する。評価の定義は2段階判定と同じ。

        kind は "mlp"（ビューを独立した行として学習）か VIEW_KINDS（画像1枚を1サンプルとして学習）。
        交差検証・しきい値・分類対象抜き検証・成果物の保存は共通で、学習と画像単位の確率だけが種別で変わる。
        """
        t0 = time.monotonic()
        s = self._s
        images, warns = self._prepare(samples, features, int(s.min_class_size), head=kind)
        targets = sorted({im.target for im in images})
        if len(targets) < 2 or len(images) < MIN_TOTAL_IMAGES:
            raise AppError(
                "NOT_ENOUGH_DATA",
                f"need at least 2 targets and {MIN_TOTAL_IMAGES} images "
                f"(got {len(targets)} targets, {len(images)} images)",
            )
        use_tiles = bool(s.train_with_tiles)
        second_stage = bool(s.second_stage)
        gw = float(s.global_weight)

        n = len(images)
        t_idx = {t: i for i, t in enumerate(targets)}
        y_t = np.array([t_idx[im.target] for im in images])
        labels = [im.dest if second_stage else im.target for im in images]
        classes = sorted(set(labels))
        c_idx = {c: i for i, c in enumerate(classes)}
        y_c = np.array([c_idx[c] for c in labels])
        class_target = [0] * len(classes)
        for c, ti in zip(y_c, y_t, strict=True):
            class_target[int(c)] = int(ti)
        cols_of: dict[int, list[int]] = defaultdict(list)  # 分類対象 → その振り分け先の列
        for ci, ti in enumerate(class_target):
            cols_of[ti].append(ci)
        g_mat = np.stack([im.g for im in images])
        n_tiles = np.array([len(im.tiles) for im in images])

        t_counts = np.bincount(y_t)
        n_splits = int(max(2, min(5, int(np.min(t_counts)))))
        folds = list(StratifiedKFold(n_splits, shuffle=True, random_state=SEED).split(g_mat, y_t))
        base_epochs = EPOCHS_TILES if use_tiles else EPOCHS_GLOBAL
        all_idx = np.arange(n)

        def mlp_rows(idxs: np.ndarray) -> int:
            return len(idxs) + (int(n_tiles[idxs].sum()) if use_tiles else 0)

        def epochs_for(idxs: np.ndarray) -> int:
            if kind in HIERARCHICAL_KINDS:
                return hierarchical_epochs(len(idxs))
            if kind in PATCH_KINDS:
                return patch_epochs(len(idxs))
            if kind != "mlp":
                return view_epochs(len(idxs))
            return effective_epochs(mlp_rows(idxs), base_epochs)

        inputs = self._head_inputs(images, kind, use_tiles)

        # 分類対象抜き検証の組。分類対象を LOTO_GROUPS 組に分け、1組ずつ丸ごと学習から外す
        rng = np.random.default_rng(SEED)
        groups = [
            g for g in np.array_split(rng.permutation(len(targets)), min(LOTO_GROUPS, len(targets)))
        ]
        loto_train = [np.flatnonzero(~np.isin(y_t, g)) for g in groups]
        # 学習側に分類対象が 2 つ以上残る組だけ学習する（残らなければ「該当なしにならない」と数える）
        loto_fit = [len(targets) - len(g) >= 2 for g in groups]

        total_steps = (
            sum(epochs_for(tr) for tr, _ in folds)
            + epochs_for(all_idx)
            + sum(epochs_for(tr) for tr, ok in zip(loto_train, loto_fit, strict=True) if ok)
            + n_splits
        )
        step = 0

        def tick(phase: str) -> None:
            nonlocal step
            step += 1
            if on_progress:
                on_progress(step, total_steps, phase)

        def fit_head(idxs: np.ndarray, report: bool) -> ClassifierHead:
            on_epoch = (lambda: tick("fit")) if report else None
            if kind in HIERARCHICAL_KINDS:
                return fit_hierarchical_head(
                    kind, [inputs[int(i)] for i in idxs], y_c[idxs], len(classes),
                    epochs=epochs_for(idxs), seed=SEED, on_epoch=on_epoch,
                )
            if kind in PATCH_KINDS:
                return fit_patch_head(
                    kind,
                    [inputs[int(i)] for i in idxs],
                    y_c[idxs],
                    len(classes),
                    epochs=epochs_for(idxs),
                    seed=SEED,
                    on_epoch=on_epoch,
                )
            if kind != "mlp":
                return fit_view_head(
                    kind,
                    [inputs[int(i)] for i in idxs],
                    y_c[idxs],
                    len(classes),
                    with_tiles=use_tiles,
                    epochs=epochs_for(idxs),
                    seed=SEED,
                    on_epoch=on_epoch,
                )
            xs, ys = [g_mat[idxs]], [y_c[idxs]]
            if use_tiles:
                for i in idxs:
                    tl = images[int(i)].tiles
                    if len(tl):
                        xs.append(tl)
                        ys.append(np.full(len(tl), y_c[i]))
            mlp = fit_mlp(
                np.vstack(xs),
                np.concatenate(ys),
                len(classes),
                epochs=epochs_for(idxs),
                seed=SEED,
                on_epoch=on_epoch,
            )
            return MlpImageHead(mlp)

        def image_proba(head: ClassifierHead, idxs: np.ndarray) -> np.ndarray:
            """画像ごとのクラスの確率 (len(idxs), K)。予測と同じ ClassifierHead の計算を呼ぶ。"""
            outs = head.predict_images([inputs[int(i)] for i in idxs], gw, use_tiles)
            return np.stack([o.image_proba for o in outs])

        # ---- 交差検証（検証側の確率を評価としきい値に使う）と最終の学習
        oof_pc = np.zeros((n, len(classes)))
        max_sim = np.zeros(n)
        for tr, te in folds:
            oof_pc[te] = image_proba(fit_head(tr, True), te)
            max_sim[te] = (g_mat[te] @ g_mat[tr].T).max(axis=1)
            tick("evaluate")
        final = fit_head(all_idx, True)
        oof_pt = to_targets(oof_pc, class_target, len(targets))

        # ---- 振り分け先の評価
        top1_hits = top3_hits = 0
        s2_hits: dict[str, list[int]] = defaultdict(list)
        cv_cands: dict[int, list[Candidate]] = {}
        for i, im in enumerate(images):
            cands = rank_flat(oof_pc[i], classes, class_target, targets, second_stage, 3)
            cv_cands[i] = cands
            paths = [c.path for c in cands]
            top1_hits += int(bool(paths) and paths[0] == labels[i])
            top3_hits += int(labels[i] in paths)
            cols = cols_of[int(y_t[i])]
            if second_stage and len(cols) > 1:  # 正解の分類対象の振り分け先だけで比べる
                s2_hits[im.target].append(int(cols[int(np.argmax(oof_pc[i, cols]))] == y_c[i]))

        # ---- しきい値
        max_prob = oof_pt.max(axis=1)
        correct = oof_pt.argmax(axis=1) == y_t
        auto_tau1 = _percentile(max_prob[correct], 5.0, 0.0)
        auto_tau2 = _percentile(max_sim, 5.0, 0.0)
        tau1 = float(s.tau1) if s.tau1 is not None else auto_tau1
        tau2 = float(s.tau2) if s.tau2 is not None else auto_tau2

        # ---- 分類対象抜き検証
        # 外した組の分類対象は、振り分け先がすべて学習から消える。残りは全画像で学習する
        # （2段階判定の「分類対象ごと 25 枚」の小さな学習では、MLP の確率が τ1 を決めたモデルと合わない。実測）
        rate_of: dict[int, float] = {}
        for g, tr, ok in zip(groups, loto_train, loto_fit, strict=True):
            head = fit_head(tr, True) if ok else None
            for ti in g:
                te_idx = np.flatnonzero(y_t == ti)
                if len(te_idx) > LOTO_TEST_PER_TARGET:
                    te_idx = rng.choice(te_idx, LOTO_TEST_PER_TARGET, replace=False)
                sims = (g_mat[te_idx] @ g_mat[np.flatnonzero(y_t != ti)].T).max(axis=1)
                if head is not None:
                    pt = to_targets(image_proba(head, te_idx), class_target, len(targets))
                    probs = pt.max(axis=1)
                else:
                    probs = np.ones(len(te_idx))
                rate_of[int(ti)] = float(np.mean((probs < tau1) | (sims < tau2)))
        unknown_rates: list[dict[str, Any]] = [
            {"target": t, "unknown_rate": rate_of[ti]} for ti, t in enumerate(targets)
        ]

        stage2_metrics = []
        for ti, t in enumerate(targets):
            hits = s2_hits.get(t)
            multi = second_stage and len(cols_of[ti]) > 1
            stage2_metrics.append(
                {
                    "target": t,
                    "method": "mlp" if multi else "none",
                    "n_classes": len(cols_of[ti]) if second_stage else 1,
                    "accuracy": float(np.mean(hits)) if hits else None,
                }
            )
        # 最後の学習の更新回数も記録する（MLP はビューを行として数え、タイル統合ヘッドは画像を数える）
        if kind == "mlp":
            rows_all = mlp_rows(all_idx)
            steps = epochs_for(all_idx) * max(1, -(-rows_all // MLP_BATCH))
            head_config = {**mlp_config(), "train_steps": steps}
        elif kind in PATCH_KINDS:
            head_config = {**patch_config(kind), "train_steps": patch_train_steps(n)}
        elif kind in HIERARCHICAL_KINDS:
            head_config = {**hierarchical_config(kind), "train_steps": hierarchical_train_steps(n)}
        else:
            head_config = {**view_config(kind), "train_steps": view_train_steps(n)}
        artifact = ClassifierArtifact(
            targets=targets,
            stage1=None,
            stage2={},
            ref=g_mat.astype(np.float16),
            second_stage=second_stage,
            train_with_tiles=use_tiles,
            c_value=0.0,
            ref_sha=[im.sha for im in images],
            ref_dest=[im.dest for im in images],
            head=kind,
            mlp=final.mlp if isinstance(final, MlpImageHead) else None,
            classes=classes,
            class_target=class_target,
            head_config=head_config,
            feature_format=final.feature_format,
            view=final.weights if isinstance(final, ViewImageHead) else None,
            patch=final.weights if isinstance(final, PatchImageHead) else None,
            hierarchical=final.weights if isinstance(final, HierarchicalImageHead) else None,
        )
        return self._finish(
            artifact,
            images,
            y_t,
            oof_pt,
            max_sim,
            cv_cands,
            (top1_hits, top3_hits),
            n_splits,
            stage2_metrics,
            warns,
            unknown_rates,
            rng,
            (auto_tau1, auto_tau2),
            signature,
            t0,
        )
