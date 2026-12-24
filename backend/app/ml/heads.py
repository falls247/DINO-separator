"""分類ヘッドの共通インターフェース（TC）。学習の評価と推論が、同じ「画像1枚の確率」の計算を呼ぶ。

- 入力 `HeadInput`：全体特徴、可変長のタイル特徴。座標・パッチ・有効位置マスク・CLS は任意（MLP は使わない。
  座標は view_mvt_xy、パッチと CLS は patch_* が使う。必要とする特徴の形式は `ClassifierHead.feature_format` で宣言する）
- 出力 `HeadOutput`：画像単位の確率 `image_proba` と、ビュー（タイル）別の確率 `view_proba`。
  `view_proba` が None のヘッドは「混在の疑い」を判定しない（`detect_mixed` が空を返す）
- 成果物には種別（`ClassifierArtifact.head`）と設定（`head_config`）、特徴の形式（`feature_format`）を保存する
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.ml.mlp_head import MlpHead

# 特徴の形式。ImageFeatures（全体 + タイル）は FEATURES_GLOBAL_TILES。タイル座標つき（view_mvt_xy）は
# FEATURES_GLOBAL_TILES_BOXES、パッチつき（patch_*）は FEATURES_GLOBAL_PATCHES。特徴ストアは版の要る特徴
# （FeatureNeed）を指定されるとどれも渡せる。推論は、渡された特徴が実際に持っているか（座標・パッチ）も確かめる
FEATURES_GLOBAL_TILES = "global+tiles"
FEATURES_GLOBAL_TILES_BOXES = "global+tiles+boxes"
FEATURES_GLOBAL_PATCHES = "global+patches"  # CLS と全体画像のパッチ格子
FEATURES_VIEW_PATCHES = "global+tile-patches+boxes"
PROVIDED_FEATURES = frozenset(
    {FEATURES_GLOBAL_TILES, FEATURES_GLOBAL_TILES_BOXES, FEATURES_GLOBAL_PATCHES, FEATURES_VIEW_PATCHES}
)


@dataclass(frozen=True)
class HeadInput:
    global_vec: np.ndarray  # (D,)
    tile_vecs: np.ndarray  # (T, D)。T は 0 以上
    tile_boxes: np.ndarray | None = None  # (T, 4) 座標（任意）
    patches: Sequence[np.ndarray] | None = None  # 全体＋タイルごとの (P, D)（任意）
    patch_mask: Sequence[np.ndarray] | None = None  # 各パッチの有効位置 (P,)（任意）
    cls_vec: np.ndarray | None = (
        None  # (D,) CLS トークンだけの特徴（任意。パッチ特徴のヘッドが使う）
    )

    def rows(self) -> np.ndarray:
        """全体ビュー、タイルの順に積んだ (1 + T, D)。"""
        g = np.asarray(self.global_vec, dtype=np.float32).reshape(1, -1)
        t = np.asarray(self.tile_vecs, dtype=np.float32)
        return np.vstack([g, t.reshape(-1, g.shape[1])]) if t.size else g


@dataclass(frozen=True)
class HeadOutput:
    image_proba: np.ndarray  # (K,) 画像単位のクラス確率
    view_proba: np.ndarray | None  # (T, K) タイル別のクラス確率。ビュー別を出さないヘッドは None


class ClassifierHead(Protocol):
    kind: str
    feature_format: str  # 必要な特徴の形式

    def predict_images(
        self, inputs: Sequence[HeadInput], global_weight: float, with_tiles: bool
    ) -> list[HeadOutput]:
        """画像ごとの出力。with_tiles が偽なら画像の確率は全体ビューだけで決める（view_proba は出す）。"""
        ...


def combine_rows(p: np.ndarray, global_weight: float) -> np.ndarray:
    """p[0] が全体ビュー、p[1:] がタイル。重み付きにして和を 1 に戻す。"""
    if p.shape[0] == 1:
        return np.asarray(p[0])
    mixed = np.asarray(global_weight * p[0] + (1.0 - global_weight) * p[1:].max(axis=0))
    total = float(mixed.sum())
    return mixed / total if total > 0 else mixed


def mix_rows(p: np.ndarray, global_weight: float, with_tiles: bool) -> np.ndarray:
    """行ごとの確率を画像1枚にまとめる。with_tiles が偽なら全体ビュー（p[0]）だけを使う。"""
    return combine_rows(p, global_weight) if with_tiles else np.asarray(p[0])


class MlpImageHead:
    """MlpHead を ClassifierHead として使う。行ごとの確率を1回の行列積でまとめて出す。"""

    kind = "mlp"
    feature_format = FEATURES_GLOBAL_TILES

    def __init__(self, mlp: MlpHead) -> None:
        self.mlp = mlp

    def predict_images(
        self, inputs: Sequence[HeadInput], global_weight: float, with_tiles: bool
    ) -> list[HeadOutput]:
        rows = [x.rows() for x in inputs]
        if not rows:
            return []
        allp = self.mlp.proba(np.vstack(rows))
        out: list[HeadOutput] = []
        pos = 0
        for r in rows:
            p = allp[pos : pos + len(r)]
            pos += len(r)
            out.append(
                HeadOutput(mix_rows(p, global_weight, with_tiles), p[1:] if len(p) > 1 else None)
            )
        return out


def detect_mixed(view_target_proba: np.ndarray | None, confidence: float) -> list[int] | None:
    """「混在の疑い」の判定。タイル別の分類対象の確率 (T, n_targets) から、タイルごとの最有力の分類対象を返す。

    ビュー別の確率がない・タイルが 2 枚未満・確信のあるタイル（最大確率 ≥ confidence）の最有力が
    1 種類以下なら None（混在とは判定しない）。
    """
    if view_target_proba is None or len(view_target_proba) < 2:
        return None
    best = view_target_proba.argmax(axis=1)
    confident = view_target_proba.max(axis=1) >= confidence
    if len(set(best[confident].tolist())) < 2:
        return None
    return [int(b) for b in best]
