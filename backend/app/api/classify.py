"""分類 API（所有 TE）。ジョブの中身は app.pipeline.jobs。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import ClassifyRequest, JobStartResponse
from app.contracts.interfaces import (
    FeatureStore,
    InboxIndex,
    JobRunner,
    ModelStore,
    PredictionWriter,
    Predictor,
    Settings,
)
from app.deps import (
    get_feature_store,
    get_inbox_index,
    get_job_runner,
    get_model_store,
    get_prediction_writer,
    get_predictor,
    get_settings,
)
from app.pipeline.jobs import make_classify_job, usable_model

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
    usable_model(models)  # なし・使用不可なら MODEL_NOT_READY（ジョブは投入しない）
    job = make_classify_job(settings, inbox, features, predictor, models, writer, body.item_ids)
    return JobStartResponse(job_id=runner.submit("classify", job))
