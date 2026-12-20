"""学習 API（所有 TE）。ジョブの中身は app.pipeline.jobs。"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import JobStartResponse, TrainHeads, TrainSummary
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
from app.pipeline.jobs import build_train_heads, build_train_summary, check_train, make_train_job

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
    # 学習方法を学習できない（torch がない、タイルとの組み合わせ、パッチの容量）なら、ジョブを作らずに 400
    plan = check_train(settings, library, features, trainer)
    job = make_train_job(settings, library, features, trainer, models, writer, plan)
    return JobStartResponse(job_id=runner.submit("train", job))


@router.get("/train/summary", response_model=TrainSummary)
def read_train_summary(
    library: LibraryIndex = Depends(get_library_index),
    features: FeatureStore = Depends(get_feature_store),
    trainer: Trainer = Depends(get_trainer),
    models: ModelStore = Depends(get_model_store),
) -> TrainSummary:
    return build_train_summary(library, features, models, trainer.plan().need)


@router.get("/train/heads", response_model=TrainHeads)
def read_train_heads(
    settings: Settings = Depends(get_settings),
    trainer: Trainer = Depends(get_trainer),
    features: FeatureStore = Depends(get_feature_store),
) -> TrainHeads:
    """学習方法ごとの、学習を始められるか（理由つき）。GPU・torch の有無とパッチの容量の目安。"""
    return build_train_heads(settings, trainer, features)
