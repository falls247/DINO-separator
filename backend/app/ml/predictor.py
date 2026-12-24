"""候補の生成（TC）。成果物の読み込みは版ごとにキャッシュする。

画像単位の確率を出すヘッド（`ClassifierArtifact.image_head()`）も成果物と一緒にキャッシュする（torch のヘッドを
画像ごとに組み直さない）。座標・パッチが要る版の特徴は、分類ジョブが版の要る特徴（bundle_need）で取って渡す。
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np

from app.contracts.errors import AppError
from app.contracts.interfaces import Settings
from app.contracts.types import (
    ImageFeatures,
    ModelBundle,
    Neighbor,
    Prediction,
    PredictionDetail,
)
from app.ml.heads import PROVIDED_FEATURES, ClassifierHead, combine_rows, detect_mixed
from app.ml.trainer import (
    ARTIFACT_FILE,
    ClassifierArtifact,
    head_input,
    rank_destinations,
    rank_flat,
    to_targets,
)

CACHE_SIZE = 3
N_NEIGHBORS = 5  # 「似ている学習画像」の最大枚数


class SklearnPredictor:
    """Predictor の実装。τ1・τ2 は Settings の値、None なら bundle.thresholds。"""

    def __init__(self, settings: Settings) -> None:
        self._s = settings
        self._cache: OrderedDict[
            tuple[int, Path], tuple[float, ClassifierArtifact, np.ndarray, list[ClassifierHead]]
        ] = OrderedDict()
        self._lock = threading.Lock()

    def _image_head(self, bundle: ModelBundle, art: ClassifierArtifact) -> ClassifierHead:
        """版のヘッド（成果物と同じキャッシュの項目に持つ）。最初に呼んだときに作る。"""
        with self._lock:
            hit = self._cache.get((bundle.version, bundle.artifact_dir))
            if hit is not None and hit[1] is art and hit[3]:
                return hit[3][0]
        head = art.image_head()  # 未知の種別・不完全な成果物は MODEL_NOT_READY
        with self._lock:
            hit = self._cache.get((bundle.version, bundle.artifact_dir))
            if hit is not None and hit[1] is art and not hit[3]:
                hit[3].append(head)
        return head

    def _load(self, bundle: ModelBundle) -> tuple[ClassifierArtifact, np.ndarray]:
        path = bundle.artifact_dir / ARTIFACT_FILE
        key = (bundle.version, bundle.artifact_dir)
        try:
            mtime = path.stat().st_mtime
        except OSError as e:
            raise AppError("MODEL_NOT_READY", f"model artifact is missing: {path}") from e
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and hit[0] == mtime:
                self._cache.move_to_end(key)
                return hit[1], hit[2]
        art: ClassifierArtifact = joblib.load(path)
        ref = art.ref32()
        with self._lock:
            self._cache[key] = (mtime, art, ref, [])
            while len(self._cache) > CACHE_SIZE:
                self._cache.popitem(last=False)
        return art, ref

    def predict(self, features: ImageFeatures, bundle: ModelBundle, top_k: int) -> Prediction:
        art, ref = self._load(bundle)
        s = self._s
        g = np.asarray(features.global_vec, dtype=np.float32).reshape(1, -1)
        if g.shape[1] != ref.shape[1]:
            raise AppError("MODEL_NOT_READY", "feature dimension does not match the model")
        tiles = np.asarray(features.tile_vecs, dtype=np.float32)
        tiles = tiles.reshape(-1, g.shape[1]) if tiles.size else tiles.reshape(0, g.shape[1])
        rows = np.vstack([g, tiles])
        gw = float(s.global_weight)

        by_dest = art.second_stage and bool(s.second_stage)
        if art.required_features() not in PROVIDED_FEATURES:
            raise AppError("MODEL_NOT_READY", f"feature format does not match: {art.required_features()}")
        # 項目のない古い版は logreg（2段階判定。ClassifierArtifact の既定値）
        view_pt: np.ndarray | None  # タイル別の分類対象の確率。None なら混在を判定しない
        if art.head != "logreg":  # 未知の種別は image_head が MODEL_NOT_READY にする
            head = self._image_head(bundle, art)
            if art.classes is None or art.class_target is None:
                raise AppError("MODEL_NOT_READY", "model artifact is incomplete")
            with_tiles = bool(art.train_with_tiles)
            feats = ImageFeatures(
                g[0], tiles, cls_vec=features.cls_vec, patches=features.patches, tile_boxes=features.tile_boxes,
                view_patches=features.view_patches,
            )
            inp = head_input(art.head, with_tiles, feats, f"model version {bundle.version}")
            out = head.predict_images([inp], gw, with_tiles)[0]
            pc = out.image_proba
            p1 = to_targets(pc, art.class_target, len(art.targets))
            view_pt = (
                None
                if out.view_proba is None
                else to_targets(out.view_proba, art.class_target, len(art.targets))
            )
            cands = rank_flat(pc, art.classes, art.class_target, art.targets, by_dest, top_k)
        else:
            p_rows = art.stage1_proba(rows)
            p1 = combine_rows(p_rows, gw)
            view_pt = p_rows[1:] if len(p_rows) > 1 else None
            cands = rank_destinations(p1, rows, art.targets, art.stage2, ref, by_dest, gw, top_k)

        tau1 = s.tau1 if s.tau1 is not None else bundle.thresholds.get("tau1", 0.0)
        tau2 = s.tau2 if s.tau2 is not None else bundle.thresholds.get("tau2", 0.0)
        flags: set[str] = set()
        sims = ref @ g[0]
        max_sim = float(sims.max())
        max_prob = float(p1.max())
        if max_prob < tau1 or max_sim < tau2:
            flags.add("unknown")
        tile_targets: list[tuple[str, float]] = []
        mixed = detect_mixed(view_pt, float(s.mixed_confidence))
        if mixed is not None and view_pt is not None:
            flags.add("mixed")
            tile_targets = [(art.targets[b], float(view_pt[i, b])) for i, b in enumerate(mixed)]
        detail = PredictionDetail(
            max_prob=max_prob,
            max_sim=max_sim,
            tau1=float(tau1),
            tau2=float(tau2),
            tile_targets=tile_targets,
            neighbors=_neighbors(art, sims),
        )
        return Prediction(
            candidates=cands,
            flags=frozenset(flags),
            model_version=bundle.version,
            detail=detail,
        )


def _neighbors(art: ClassifierArtifact, sims: np.ndarray) -> list[Neighbor]:
    """類似度の高い学習画像を上位から返す。行と画像の対応がない古い版では空。"""
    shas = art.ref_sha
    if not shas or len(shas) != len(sims):
        return []
    k = min(N_NEIGHBORS, len(sims))
    top = np.argpartition(-sims, k - 1)[:k]
    top = top[np.argsort(-sims[top], kind="stable")]
    dests = art.ref_dest
    return [
        Neighbor(shas[int(i)], dests[int(i)] if dests else "", float(sims[int(i)])) for i in top
    ]
