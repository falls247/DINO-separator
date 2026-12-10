"""分類 API（所有 TE）。T0 時点はフェイクの組み合わせで分類ジョブを実行する。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import ClassifyRequest, JobStartResponse
from app.contracts.errors import AppError
from app.contracts.interfaces import (
    FeatureStore,
    InboxIndex,
    JobRunner,
    ModelStore,
    PredictionWriter,
    Predictor,
    Settings,
)
from app.contracts.types import ProgressFn
from app.deps import (
    get_feature_store,
    get_inbox_index,
    get_job_runner,
    get_model_store,
    get_prediction_writer,
    get_predictor,
    get_settings,
)

router = APIRouter(prefix="/api", tags=["classify"], generate_unique_id_function=unique_id)


@router.post("/classify", response_model=JobStartResponse)
def start_classify(
    body: ClassifyRequest,
    runner: JobRunner = Depends(get_job_runner),
    inbox: InboxIndex = Depends(get_inbox_index),
    features: FeatureStore = Depends(get_feature_store),
    predictor: Predictor = Depends(get_predictor),
    models: ModelStore = Depends(get_model_store),
    writer: PredictionWriter = Depends(get_prediction_writer),
    settings: Settings = Depends(get_settings),
) -> JobStartResponse:
    bundle = models.current()
    if bundle is None:
        raise AppError("MODEL_NOT_READY", "no active model")

    def job(on_progress: ProgressFn) -> dict[str, Any]:
        writer.prune(inbox.active_item_ids())
        pending = inbox.pending(body.item_ids)
        result = features.get_or_compute([ref for _, ref in pending], on_progress)
        n = 0
        for item_id, ref in pending:
            feat = result.features.get(ref.sha256)
            if feat is None:
                continue
            pred = predictor.predict(feat, bundle, settings.top_k)
            writer.put(item_id, pred)
            inbox.mark_predicted(item_id, pred.flags)
            n += 1
        return {"n_classified": n, "n_failed": len(result.failures), "failures": []}

    return JobStartResponse(job_id=runner.submit("classify", job))
