"""アプリの組み立て。T0 時点はすべてフェイク。TA が起動処理・エラー処理を、TE が実物への配線を置き換える。"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api import (
    classify,
    images,
    inbox,
    items,
    jobs,
    library,
    models,
    settings,
    train,
    unique_id,
)
from app.contracts.errors import AppError
from app.deps import Container
from app.fakes import (
    FakeFeatureStore,
    FakeInboxIndex,
    FakeLibraryIndex,
    FakeModelStore,
    FakePathGuard,
    FakePredictionStore,
    FakePredictor,
    FakeSettings,
    FakeSettingsAdmin,
    FakeTrainer,
    InlineJobRunner,
)
from app.fakes.ml import sample_bundle
from app.store.db import Database


def build_container(base: Path | None = None) -> Container:
    """実装の差し替えはここ1か所だけで行う（T0 時点はすべてフェイク）。

    base はフェイクの作業フォルダ（省略時は一時フォルダ）。
    """
    fake_settings = FakeSettings(base)
    inbox_index = FakeInboxIndex()
    predictions = FakePredictionStore(inbox_index)
    model_store = FakeModelStore([sample_bundle(1)])
    model_store.activate(1)
    db = Database(fake_settings.data_dir / "dino.sqlite3")
    db.migrate()
    return Container(
        settings=fake_settings,
        settings_admin=FakeSettingsAdmin(fake_settings),
        path_guard=FakePathGuard(fake_settings),
        job_runner=InlineJobRunner(),
        feature_store=FakeFeatureStore(),
        trainer=FakeTrainer(fake_settings.data_dir / "models"),
        model_store=model_store,
        predictor=FakePredictor(),
        library_index=FakeLibraryIndex(),
        inbox_index=inbox_index,
        prediction_reader=predictions,
        prediction_writer=predictions,
        db=db,
    )


def _error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"code": code, "message": message})


def _install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return _error(exc.status_code, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(p) for p in first.get("loc", ()))
        return _error(422, "VALIDATION_ERROR", f"{loc}: {first.get('msg', 'invalid request')}")

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            return _error(404, "NOT_FOUND", "not found")
        return _error(exc.status_code, "INTERNAL", str(exc.detail))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        return _error(500, "INTERNAL", "internal server error")


def create_app(container: Container | None = None) -> FastAPI:
    app = FastAPI(title="DINO-separator", version="0.1.0", generate_unique_id_function=unique_id)
    app.state.container = container if container is not None else build_container()
    _install_error_handlers(app)
    for module in (settings, jobs, models, library, inbox, items, images, train, classify):
        app.include_router(module.router)
    return app
