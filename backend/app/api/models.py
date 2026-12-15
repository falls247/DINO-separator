"""モデル版 API（所有 TC）。一覧・詳細・切り替え。切り替えで使用中が変わったら予測結果を無効化する。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import ModelDetail, ModelSummary, Thresholds, TrainMetrics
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
