"""アプリの組み立て。T0 時点はすべてフェイク。TA が起動処理・エラー処理を、TE が実物への配線を置き換える。"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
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
from app.core.errors import ConfigError
from app.core.logging import setup_logging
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

logger = logging.getLogger("dino.main")

DEFAULT_PORT = 8765
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"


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
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            "unhandled exception: %s %s", request.method, request.url.path, exc_info=exc
        )
        return _error(500, "INTERNAL", "internal server error")


def _install_static(app: FastAPI, static_dir: Path) -> None:
    """ビルド済みフロントを / で配信する。/api は対象外、未知のパスは SPA のため index.html。"""
    root = static_dir.resolve()
    index = root / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    def _spa(full_path: str) -> FileResponse:
        if full_path == "api" or full_path.startswith("api/"):
            raise AppError("NOT_FOUND", "not found")
        candidate = (root / full_path).resolve()
        if full_path and candidate.is_file() and candidate.is_relative_to(root):
            return FileResponse(candidate)
        return FileResponse(index)


def create_app(container: Container | None = None, static_dir: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        c: Container = app.state.container
        c.db.migrate()
        yield
        close = getattr(c.job_runner, "close", None)
        if callable(close):
            close()

    app = FastAPI(
        title="DINO-separator",
        version="0.1.0",
        generate_unique_id_function=unique_id,
        lifespan=lifespan,
    )
    app.state.container = container if container is not None else build_container()
    _install_error_handlers(app)
    if os.environ.get("DINO_SEPARATOR_DEV") == "1":
        app.add_middleware(
            CORSMiddleware,
            allow_origins=DEV_ORIGINS,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    for module in (settings, jobs, models, library, inbox, items, images, train, classify):
        app.include_router(module.router)
    dist = static_dir if static_dir is not None else DEFAULT_STATIC_DIR
    if (dist / "index.html").is_file():
        _install_static(app, dist)
    return app


def run() -> None:
    """`uv run dino-separator` の入口。127.0.0.1 固定、ポートは DINO_SEPARATOR_PORT（既定 8765）。"""
    import uvicorn

    try:
        port = int(os.environ.get("DINO_SEPARATOR_PORT", DEFAULT_PORT))
    except ValueError:
        sys.exit("DINO_SEPARATOR_PORT must be an integer")
    try:
        container = build_container()
    except ConfigError as e:
        sys.exit(f"config error: {e}")
    setup_logging(container.settings.data_dir / "logs")
    app = create_app(container)
    uvicorn.run(app, host="127.0.0.1", port=port)
