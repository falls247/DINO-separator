"""アプリの組み立て。build_container() が実物の配線、build_fake_container() がテスト・サンプル生成用のフェイク配線。"""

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
    ERROR_RESPONSES,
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
from app.core.config import ConfigSettings, resolve_config_path
from app.core.errors import ConfigError
from app.core.jobs import SqliteJobRunner
from app.core.logging import setup_logging
from app.core.paths import LocalPathGuard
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
from app.maintenance import clean_model_tmp
from app.ml.features import CachedFeatureStore
from app.ml.model_store import SqliteModelStore
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import SklearnTrainer
from app.pipeline.fake_extractor import ColorExtractor, FakeModelIdSettings
from app.pipeline.predictions import SqlitePredictionStore
from app.security import HostOriginGuardMiddleware, build_allowed_hosts, build_allowed_origins
from app.store.db import Database
from app.store.inbox import InboxStore
from app.store.library import LibraryStore

logger = logging.getLogger("dino.main")

ENV_FAKE_FEATURES = "DINO_SEPARATOR_FAKE_FEATURES"
DEFAULT_PORT = 8765
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
DEFAULT_STATIC_DIR = Path(__file__).resolve().parents[2] / "frontend" / "dist"


def build_container(config_path: Path | None = None) -> Container:
    """実物の配線。実装の差し替えはここ1か所だけで行う。

    config_path 省略時は resolve_config_path()（DINO_SEPARATOR_CONFIG または ./config.toml）。
    設定が不正なら ConfigError。DINO_SEPARATOR_FAKE_FEATURES=1 なら特徴抽出だけ軽い抽出器にする
    （model_id は "fake:color"。実モデルのキャッシュ・分類器とは混ざらない）。
    """
    cfg = ConfigSettings(config_path or resolve_config_path(), check_interval=1.0)
    db = Database(cfg.data_dir / "dino.sqlite3")
    db.migrate()
    path_guard = LocalPathGuard(cfg)
    if os.environ.get(ENV_FAKE_FEATURES) == "1":
        fake_cfg = FakeModelIdSettings(cfg)
        features = CachedFeatureStore(fake_cfg, db, extractor=ColorExtractor())
        trainer = SklearnTrainer(fake_cfg)  # 学習方法を logreg（2段階判定）に固定する
        logger.warning("%s=1: using the light color extractor instead of DINOv3", ENV_FAKE_FEATURES)
    else:
        features = CachedFeatureStore(cfg, db)
        trainer = SklearnTrainer(cfg)
    inbox_index = InboxStore(db, cfg, path_guard)  # TD のルーターは要求ごとに作る。同じ DB を共有する
    predictions = SqlitePredictionStore(db, inbox_index)
    return Container(
        settings=cfg,
        settings_admin=cfg,
        path_guard=path_guard,
        job_runner=SqliteJobRunner(db),
        feature_store=features,
        trainer=trainer,
        model_store=SqliteModelStore(cfg, db, features.signature),
        predictor=SklearnPredictor(cfg),
        library_index=LibraryStore(db, cfg, path_guard),
        inbox_index=inbox_index,
        prediction_reader=predictions,
        prediction_writer=predictions,
        db=db,
    )


def build_fake_container(base: Path | None = None) -> Container:
    """全部フェイクの配線（テスト・サンプル生成用）。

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
        clean_model_tmp(Path(c.settings.data_dir))  # 中断した fit の一時フォルダ（ジョブは起動時にすべて中断扱い）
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
    dev = os.environ.get("DINO_SEPARATOR_DEV") == "1"
    if dev:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=DEV_ORIGINS,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    # 最後に足す＝最外殻。CORS の事前確認（OPTIONS）より前に不正 Host を弾く
    dev_origins = DEV_ORIGINS if dev else []
    port = _listen_port()
    app.add_middleware(
        HostOriginGuardMiddleware,
        allowed_hosts=build_allowed_hosts(port, dev_origins),
        allowed_origins=build_allowed_origins(port, dev_origins),
    )
    for module in (settings, jobs, models, library, inbox, items, images, train, classify):
        app.include_router(module.router, responses=ERROR_RESPONSES)
    dist = static_dir if static_dir is not None else DEFAULT_STATIC_DIR
    if (dist / "index.html").is_file():
        _install_static(app, dist)
    return app


def _listen_port() -> int:
    try:
        return int(os.environ.get("DINO_SEPARATOR_PORT", DEFAULT_PORT))
    except ValueError:
        return DEFAULT_PORT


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
