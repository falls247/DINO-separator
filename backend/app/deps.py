"""依存性注入（T0 所有）。実装は Container に持たせ、ルーターは Depends で取得関数を使う。

差し替えは app.main.build_container() の1か所だけで行う。
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Request

from app.contracts.interfaces import (
    FeatureStore,
    InboxIndex,
    JobRunner,
    LibraryIndex,
    ModelStore,
    PathGuard,
    PredictionReader,
    PredictionWriter,
    Predictor,
    Settings,
    SettingsAdmin,
    Trainer,
)
from app.store.db import Database


@dataclass
class Container:
    settings: Settings
    settings_admin: SettingsAdmin
    path_guard: PathGuard
    job_runner: JobRunner
    feature_store: FeatureStore
    trainer: Trainer
    model_store: ModelStore
    predictor: Predictor
    library_index: LibraryIndex
    inbox_index: InboxIndex
    prediction_reader: PredictionReader
    prediction_writer: PredictionWriter
    db: Database


def get_container(request: Request) -> Container:
    container: Container = request.app.state.container
    return container


def get_settings(c: Container = Depends(get_container)) -> Settings:
    return c.settings


def get_settings_admin(c: Container = Depends(get_container)) -> SettingsAdmin:
    return c.settings_admin


def get_path_guard(c: Container = Depends(get_container)) -> PathGuard:
    return c.path_guard


def get_job_runner(c: Container = Depends(get_container)) -> JobRunner:
    return c.job_runner


def get_feature_store(c: Container = Depends(get_container)) -> FeatureStore:
    return c.feature_store


def get_trainer(c: Container = Depends(get_container)) -> Trainer:
    return c.trainer


def get_model_store(c: Container = Depends(get_container)) -> ModelStore:
    return c.model_store


def get_predictor(c: Container = Depends(get_container)) -> Predictor:
    return c.predictor


def get_library_index(c: Container = Depends(get_container)) -> LibraryIndex:
    return c.library_index


def get_inbox_index(c: Container = Depends(get_container)) -> InboxIndex:
    return c.inbox_index


def get_prediction_reader(c: Container = Depends(get_container)) -> PredictionReader:
    return c.prediction_reader


def get_prediction_writer(c: Container = Depends(get_container)) -> PredictionWriter:
    return c.prediction_writer


def get_db(c: Container = Depends(get_container)) -> Database:
    return c.db
