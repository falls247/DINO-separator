"""モデル版 API（所有 TC）。一覧・詳細・切り替え。切り替えで使用中が変わったら予測結果を無効化する。"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, Query

from app.api import unique_id
from app.contracts.api_models import (
    CvResultsPage,
    ModelDetail,
    ModelSummary,
    Thresholds,
    TrainMetrics,
)
from app.contracts.errors import AppError
from app.contracts.interfaces import ModelStore, PredictionWriter
from app.contracts.types import ModelBundle
from app.deps import get_model_store, get_prediction_writer

router = APIRouter(prefix="/api", tags=["models"], generate_unique_id_function=unique_id)


def _summary_fields(store: ModelStore, b: ModelBundle) -> dict[str, object]:
    usable, reason = store.is_usable(b)
    current = store.current()
    return {
        "version": b.version,
        "created_at": b.created_at,
        "n_images": b.n_images,
        "accuracy": b.metrics.get("accuracy"),
        "top3_accuracy": b.metrics.get("top3_accuracy"),
        "head": b.metrics.get("head"),
        "train_with_tiles": b.metrics.get("train_with_tiles"),
        "patch_grid": b.metrics.get("patch_grid"),
        "active": current is not None and current.version == b.version,
        "usable": usable,
        "unusable_reason": reason,
        "model_id": b.signature.model_id,
    }


def to_summary(store: ModelStore, b: ModelBundle) -> ModelSummary:
    return ModelSummary.model_validate(_summary_fields(store, b))


def _get(store: ModelStore, version: int) -> ModelBundle:
    bundle = store.get(version)
    if bundle is None:
        raise AppError("NOT_FOUND", f"model version not found: {version}")
    return bundle


@router.get("/models", response_model=list[ModelSummary])
def list_models(store: ModelStore = Depends(get_model_store)) -> list[ModelSummary]:
    return [to_summary(store, b) for b in store.list()]


@router.get("/models/{version}", response_model=ModelDetail)
def read_model(version: int, store: ModelStore = Depends(get_model_store)) -> ModelDetail:
    b = _get(store, version)
    if not b.metrics:
        raise AppError("MODEL_NOT_READY", f"metrics of model {version} are missing")
    return ModelDetail.model_validate(
        {
            **_summary_fields(store, b),
            "metrics": TrainMetrics.model_validate(b.metrics),
            "thresholds": Thresholds.model_validate(b.thresholds),
        }
    )


CV_RESULTS_FILE = "cv_results.json"  # ml/trainer.py と同じ名前（api から ml を import しない）


def _load_cv_items(store: ModelStore, version: int) -> list[dict[str, Any]] | None:
    """版の cv_results.json の items。ファイルがない（古い版）・壊れていれば None。"""
    b = _get(store, version)
    try:
        data = json.loads((b.artifact_dir / CV_RESULTS_FILE).read_text(encoding="utf-8"))
        items = data["items"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return items if isinstance(items, list) else None


@router.get("/models/{version}/cv-results", response_model=CvResultsPage)
def read_cv_results(
    version: int,
    truth: str | None = None,
    predicted: str | None = None,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
    store: ModelStore = Depends(get_model_store),
) -> CvResultsPage:
    """交差検証の画像ごとの結果。truth・predicted は分類対象名（混同行列の行・列）で絞る。

    正解と予測が同じセル（対角）は最大確率の低い順、それ以外は高い順（確信して間違えたものから）。
    """
    items = _load_cv_items(store, version)
    if items is None:
        return CvResultsPage(
            version=version, available=False, total=0, page=page, page_size=page_size, items=[]
        )
    rows = [
        it
        for it in items
        if (truth is None or it["truth_target"] == truth)
        and (predicted is None or it["predicted_target"] == predicted)
    ]
    diagonal = truth is not None and truth == predicted
    rows.sort(key=lambda it: (it["max_prob"] if diagonal else -it["max_prob"], it["path"]))
    start = (page - 1) * page_size
    return CvResultsPage.model_validate(
        {
            "version": version,
            "available": True,
            "total": len(rows),
            "page": page,
            "page_size": page_size,
            "items": rows[start : start + page_size],
        }
    )


@router.post("/models/{version}/activate", response_model=ModelSummary)
def activate_model(
    version: int,
    store: ModelStore = Depends(get_model_store),
    writer: PredictionWriter = Depends(get_prediction_writer),
) -> ModelSummary:
    b = _get(store, version)
    if store.activate(version):
        writer.invalidate_all()
    return to_summary(store, b)
