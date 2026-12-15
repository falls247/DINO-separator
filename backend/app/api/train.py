"""学習 API（所有 TE）。ジョブの中身は app.pipeline.jobs。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import JobStartResponse, TrainSummary
from app.contracts.interfaces import (
    FeatureStore,
    JobRunner,
    LibraryIndex,
    ModelStore,
    PredictionWriter,
    Settings,
    Trainer,
)
from app.deps import (
    get_feature_store,
    get_job_runner,
    get_library_index,
    get_model_store,
    get_prediction_writer,
    get_settings,
    get_trainer,
)
from app.pipeline.jobs import build_train_summary, make_train_job

router = APIRouter(prefix="/api", tags=["train"], generate_unique_id_function=unique_id)


@router.post("/train", response_model=JobStartResponse)
def start_train(
    runner: JobRunner = Depends(get_job_runner),
    settings: Settings = Depends(get_settings),
    library: LibraryIndex = Depends(get_library_index),
    features: FeatureStore = Depends(get_feature_store),
    trainer: Trainer = Depends(get_trainer),
    models: ModelStore = Depends(get_model_store),
    writer: PredictionWriter = Depends(get_prediction_writer),
) -> JobStartResponse:
    job = make_train_job(settings, library, features, trainer, models, writer)
    return JobStartResponse(job_id=runner.submit("train", job))


@router.get("/train/summary", response_model=TrainSummary)
def read_train_summary(
    library: LibraryIndex = Depends(get_library_index),
    features: FeatureStore = Depends(get_feature_store),
    models: ModelStore = Depends(get_model_store),
) -> TrainSummary:
    return build_train_summary(library, features, models)
