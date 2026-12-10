"""学習 API（所有 TE）。T0 時点はフェイクの組み合わせで学習ジョブを実行する。"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from app.api import unique_id
from app.contracts.api_models import JobStartResponse, TrainSummary, TrainWarning
from app.contracts.interfaces import (
    FeatureStore,
    JobRunner,
    LibraryIndex,
    ModelStore,
    PredictionWriter,
    Trainer,
)
from app.contracts.types import ProgressFn
from app.deps import (
    get_feature_store,
    get_job_runner,
    get_library_index,
    get_model_store,
    get_prediction_writer,
    get_trainer,
)

router = APIRouter(prefix="/api", tags=["train"], generate_unique_id_function=unique_id)


@router.post("/train", response_model=JobStartResponse)
def start_train(
    runner: JobRunner = Depends(get_job_runner),
    library: LibraryIndex = Depends(get_library_index),
    features: FeatureStore = Depends(get_feature_store),
    trainer: Trainer = Depends(get_trainer),
    models: ModelStore = Depends(get_model_store),
    writer: PredictionWriter = Depends(get_prediction_writer),
) -> JobStartResponse:
    def job(on_progress: ProgressFn) -> dict[str, Any]:
        samples = library.training_samples()
        result = features.get_or_compute([s.ref for s in samples], on_progress)
        used = [s for s in samples if s.ref.sha256 in result.features]
        bundle = trainer.fit(used, result.features, features.signature(), on_progress)
        saved = models.save(bundle)
        models.activate(saved.version)
        writer.invalidate_all()
        return {
            "model_version": saved.version,
            "n_images": len(used),
            "n_failed": len(result.failures),
            "failures": [
                {"path": sha, "reason": reason}
                for sha, reason in list(result.failures.items())[:100]
            ],
        }

    return JobStartResponse(job_id=runner.submit("train", job))


@router.get("/train/summary", response_model=TrainSummary)
def read_train_summary(
    library: LibraryIndex = Depends(get_library_index),
    models: ModelStore = Depends(get_model_store),
) -> TrainSummary:
    s = library.summary()
    current = models.current()
    return TrainSummary(
        n_targets=s.n_targets,
        n_destinations=s.n_destinations,
        n_images=s.n_images,
        n_new_since_last=0,
        n_uncached=0,
        last_model_version=current.version if current else None,
        warnings=[TrainWarning.model_validate(vars(w)) for w in s.warnings],
    )
