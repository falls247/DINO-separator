"""FakeTrainer・FakePredictor・FakeModelStore：固定の候補と評価値を返す。"""

from __future__ import annotations

import builtins
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.contracts.api_models import TrainMetrics
from app.contracts.errors import AppError
from app.contracts.types import (
    Candidate,
    FeatureSignature,
    ImageFeatures,
    ModelBundle,
    Neighbor,
    Prediction,
    PredictionDetail,
    ProgressFn,
    TrainingSample,
    TrainPlan,
)

FAKE_CREATED_AT = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)

FAKE_CANDIDATES = [
    Candidate("分類対象A/サブX", "分類対象A", 0.82, 0.9, 0.9111, "knn"),
    Candidate("分類対象A", "分類対象A", 0.11, 0.9, 0.1222, "knn"),
    Candidate("分類対象B/サブY", "分類対象B", 0.04, 0.05, 0.8, "logreg"),
]
FAKE_DETAIL = PredictionDetail(
    max_prob=0.9,
    max_sim=0.87,
    tau1=0.6,
    tau2=0.5,
    tile_targets=[("分類対象A", 0.93), ("分類対象B", 0.71)],
    neighbors=[
        Neighbor("a" * 64, "分類対象A/サブX", 0.87),
        Neighbor("b" * 64, "分類対象A/サブX", 0.81),
    ],
)


def fake_metrics(samples: Sequence[TrainingSample]) -> dict[str, Any]:
    """samples の内訳から TrainMetrics に適合する辞書を作る（値は固定の仮値）。"""
    by_dest = Counter((s.dest_path, s.target) for s in samples)
    targets = sorted({s.target for s in samples}) or ["分類対象A", "分類対象B"]
    n = len(samples)
    metrics = TrainMetrics.model_validate(
        {
            "n_samples": n,
            "n_targets": len(targets),
            "n_destinations": len(by_dest),
            "cv_folds": 5,
            "duration_sec": 1.5,
            "accuracy": 0.93,
            "top3_accuracy": 0.99,
            "stage1": {
                "per_target": [
                    {"target": t, "precision": 0.9, "recall": 0.95, "support": 10} for t in targets
                ],
                "confusion": {
                    "labels": targets,
                    "matrix": [
                        [10 if i == j else 0 for j in range(len(targets))]
                        for i in range(len(targets))
                    ],
                },
            },
            "stage2": [
                {"target": t, "method": "logreg", "n_classes": 2, "accuracy": 0.88} for t in targets
            ],
            "class_counts": [
                {"path": p, "target": t, "count": c} for (p, t), c in sorted(by_dest.items())
            ],
            "warnings": [],
            "unknown_detection": {
                "per_target": [{"target": t, "unknown_rate": 0.8} for t in targets],
                "mean_rate": 0.8,
            },
            "cv_scores": {"max_prob": [0.9, 0.8, 0.4], "max_sim": [0.8, 0.7, 0.3]},
        }
    )
    return metrics.model_dump()


class FakeTrainer:
    """unavailable：学習方法 → 学習できない理由（投入前の検査のテスト用）。plan は 2段階判定・タイルなし。"""

    def __init__(
        self,
        artifact_root: Path | None = None,
        feature_dim: int = 64,
        unavailable: Mapping[str, str] | None = None,
        plan: TrainPlan | None = None,
    ) -> None:
        self.artifact_root = artifact_root or Path("fake-artifacts")
        self.feature_dim = feature_dim
        self.unavailable = dict(unavailable or {})
        self._plan = plan or TrainPlan(head="logreg", train_with_tiles=False)
        self.last_plan: TrainPlan | None = None  # 直近の fit に渡された plan

    def plan(self) -> TrainPlan:
        return self._plan

    def head_unavailable(self, head: str) -> str | None:
        return self.unavailable.get(head)

    def gpu_available(self) -> bool:
        return False

    def fit(
        self,
        samples: Sequence[TrainingSample],
        features: Mapping[str, ImageFeatures],
        signature: FeatureSignature,
        on_progress: ProgressFn | None = None,
        plan: TrainPlan | None = None,
    ) -> ModelBundle:
        self.last_plan = plan
        if len(samples) < 2:
            raise AppError("NOT_ENOUGH_DATA", "at least 2 images are required")
        if on_progress:
            on_progress(0, 1, "fit")
            on_progress(1, 1, "evaluate")
        return ModelBundle(
            version=0,
            artifact_dir=self.artifact_root / "tmp",
            metrics=fake_metrics(samples),
            thresholds={"tau1": 0.35, "tau2": 0.4},
            signature=signature,
            feature_dim=self.feature_dim,
            n_images=len(samples),
            created_at=FAKE_CREATED_AT,
        )


class FakePredictor:
    """固定の候補を top_k 件返す。bundle.thresholds は使わない。"""

    def __init__(self, flags: frozenset[str] = frozenset()) -> None:
        self.flags = flags

    def predict(self, features: ImageFeatures, bundle: ModelBundle, top_k: int) -> Prediction:
        return Prediction(
            candidates=list(FAKE_CANDIDATES[:top_k]),
            flags=self.flags,
            model_version=bundle.version,
            detail=FAKE_DETAIL,
        )


class FakeModelStore:
    def __init__(self, bundles: Sequence[ModelBundle] = (), usable: bool = True) -> None:
        self._bundles: dict[int, ModelBundle] = {b.version: b for b in bundles}
        self._current: int | None = None
        self._usable = usable

    def save(self, bundle: ModelBundle) -> ModelBundle:
        version = max(self._bundles, default=0) + 1
        saved = ModelBundle(
            version=version,
            artifact_dir=bundle.artifact_dir,
            metrics=bundle.metrics,
            thresholds=bundle.thresholds,
            signature=bundle.signature,
            feature_dim=bundle.feature_dim,
            n_images=bundle.n_images,
            created_at=bundle.created_at,
        )
        self._bundles[version] = saved
        return saved

    def activate(self, version: int) -> bool:
        bundle = self._bundles.get(version)
        if bundle is None:
            raise AppError("NOT_FOUND", f"model version not found: {version}")
        ok, reason = self.is_usable(bundle)
        if not ok:
            raise AppError("MODEL_NOT_READY", reason or "model is not usable")
        changed = self._current != version
        self._current = version
        return changed

    def current(self) -> ModelBundle | None:
        return self._bundles.get(self._current) if self._current is not None else None

    def list(self) -> builtins.list[ModelBundle]:
        return [self._bundles[v] for v in sorted(self._bundles, reverse=True)]

    def get(self, version: int) -> ModelBundle | None:
        return self._bundles.get(version)

    def is_usable(self, bundle: ModelBundle) -> tuple[bool, str | None]:
        return (True, None) if self._usable else (False, "feature signature mismatch")


def sample_bundle(version: int = 1, n_images: int = 1500) -> ModelBundle:
    """FakeModelStore の初期値などに使うサンプルの bundle。"""
    refs_metrics = fake_metrics([])
    return ModelBundle(
        version=version,
        artifact_dir=Path("fake-artifacts") / f"v{version}",
        metrics=refs_metrics,
        thresholds={"tau1": 0.35, "tau2": 0.4},
        signature=FeatureSignature("facebook/dinov3-vitl16-pretrain-lvd1689m", 1),
        feature_dim=1024,
        n_images=n_images,
        created_at=FAKE_CREATED_AT,
    )
