"""実物の TA〜TD・TC と CachedFeatureStore＋軽い抽出器を HTTP でつなぐ通しテスト（GPU 不要）。

すべて tmp_path の中で行う。ジョブは実物の SqliteJobRunner（別スレッド）なので、完了までポーリングする。
"""

from __future__ import annotations

import io
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import BaseModel, TypeAdapter

from app.contracts import api_models as m
from app.deps import Container
from app.main import build_container, create_app
from app.pipeline.fake_extractor import FAKE_MODEL_ID, ColorExtractor

# 分類対象 A（サブフォルダ A/x あり）、B、除外する D。色で分けられる合成画像
COLORS = {"A": (200, 40, 40), "A/x": (220, 150, 30), "B": (40, 40, 200), "D": (40, 200, 40)}
PER_DEST = 8


def png(color: tuple[int, int, int], seed: int) -> bytes:
    jitter = (seed * 5) % 17 - 8
    c = tuple(max(0, min(255, v + jitter)) for v in color)
    im = Image.new("RGB", (48, 36), c)  # type: ignore[arg-type]
    im.putpixel((seed % 48, seed // 48 % 36), (seed % 251, 1, 2))  # 画像ごとに sha256 を変える
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class Env:
    root: Path
    container: Container
    client: TestClient

    @property
    def library(self) -> Path:
        return self.root / "library"

    @property
    def extractor(self) -> ColorExtractor:
        ex = self.container.feature_store._shared.injected  # type: ignore[attr-defined]
        assert isinstance(ex, ColorExtractor)
        return ex

    def get(self, url: str, model: type[BaseModel] | Any, status: int = 200) -> Any:
        return self.check(self.client.get(url), model, status)

    def post(self, url: str, model: type[BaseModel] | Any, status: int = 200, **kw: Any) -> Any:
        return self.check(self.client.post(url, **kw), model, status)

    @staticmethod
    def check(resp: Any, model: type[BaseModel] | Any, status: int = 200) -> Any:
        """応答が api_models（＝OpenAPI 定義）の型に合うことを検査する。"""
        assert resp.status_code == status, resp.text
        body = resp.json()
        if model is not None:
            TypeAdapter(model).validate_python(body)
        return body

    def job(self, job_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            body = self.get(f"/api/jobs/{job_id}", m.JobResponse)
            if body["state"] in ("succeeded", "failed"):
                assert isinstance(body, dict)
                return body
            time.sleep(0.05)
        raise AssertionError("job timeout")

    def train(self) -> dict[str, Any]:
        job = self.job(self.post("/api/train", m.JobStartResponse)["job_id"])
        assert job["state"] == "succeeded", job
        result: dict[str, Any] = job["result"]
        return result

    def classify(self, item_ids: list[str] | None = None) -> dict[str, Any]:
        resp = self.post("/api/classify", m.JobStartResponse, json={"item_ids": item_ids})
        job = self.job(resp["job_id"])
        assert job["state"] == "succeeded", job
        result: dict[str, Any] = job["result"]
        return result

    def upload(self, name: str, color: tuple[int, int, int], seed: int) -> str:
        files = [("files", (name, png(color, seed), "image/png"))]
        body = self.post("/api/inbox/upload", m.UploadResponse, files=files)
        assert body["results"][0]["ok"], body
        return str(body["results"][0]["item_id"])

    def inbox(self) -> dict[str, dict[str, Any]]:
        body = self.get("/api/inbox?page_size=500", m.InboxListResponse)
        return {it["id"]: it for it in body["items"]}

    def save(self, item_id: str, dest: str) -> dict[str, Any]:
        act = {"actions": [{"item_id": item_id, "type": "save", "dest_path": dest}]}
        body = self.post("/api/items/actions", m.ItemActionsResponse, json=act)
        assert body["results"][0]["ok"], body
        result: dict[str, Any] = body["results"][0]
        return result


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    monkeypatch.setenv("DINO_SEPARATOR_FAKE_FEATURES", "1")  # DinoExtractor を作らない
    (tmp_path / "config.toml").write_text(
        '[paths]\nlibrary_root = "./library"\ntemp_dir = "./temp"\ndata_dir = "./data"\n',
        encoding="utf-8",
    )
    (tmp_path / "temp").mkdir()
    seed = 0
    for dest, color in COLORS.items():
        for _ in range(PER_DEST):
            seed += 1
            p = tmp_path / "library" / dest / f"{seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(png(color, seed))
    container = build_container(tmp_path / "config.toml")
    with TestClient(create_app(container)) as client:
        yield Env(tmp_path, container, client)


def test_train_classify_save_retrain_flow(env: Env) -> None:
    c = env.client
    assert env.container.feature_store.signature().model_id == FAKE_MODEL_ID
    env.get("/api/settings", m.SettingsResponse)
    env.get("/api/library/tree", m.LibraryTreeResponse)
    ex = c.put("/api/library/exclusions", json={"excluded": ["D"]})
    env.check(ex, m.ExclusionsResponse)

    summary = env.get("/api/train/summary", m.TrainSummary)
    assert summary["n_images"] == PER_DEST * 3 and summary["n_uncached"] == PER_DEST * 3
    assert summary["last_model_version"] is None

    # --- 学習。2回目の要約ではキャッシュ済みになる
    first = env.train()
    assert first["model_version"] == 1 and first["n_images"] == PER_DEST * 3
    assert first["n_failed"] == 0
    assert env.get("/api/train/summary", m.TrainSummary)["n_uncached"] == 0
    detail = env.get("/api/models/1", m.ModelDetail)
    assert detail["active"] and detail["usable"] and detail["accuracy"] > 0.9

    # --- アップロード → 分類。色の近い候補が先頭に来る
    a_id = env.upload("a.png", COLORS["A"], 901)
    b_id = env.upload("b.png", COLORS["B"], 902)
    res = env.classify()
    assert res["n_classified"] == 2 and res["n_failed"] == 0
    items = env.inbox()
    assert items[a_id]["candidates"][0]["target"] == "A"
    assert items[b_id]["candidates"][0]["target"] == "B"
    assert items[a_id]["model_version"] == 1 and items[a_id]["stale"] is False
    assert items[a_id]["status"] in ("predicted", "held")

    # --- 保存 → 再学習。保存した画像は学習に入り、特徴は再抽出されない
    saved = env.save(a_id, "A")
    assert (env.library / "A" / "a.png").is_file()
    assert a_id not in env.inbox()
    before = env.extractor.embedded_images
    second = env.train()
    assert second["model_version"] == 2 and second["n_images"] == PER_DEST * 3 + 1
    assert env.extractor.embedded_images == before

    # --- 新しい版で分類結果は stale になり、受信箱は未分類へ戻る。再分類で版 2 になる
    stale = env.inbox()[b_id]
    assert stale["stale"] is True and stale["status"] == "unclassified"
    assert env.classify()["n_classified"] == 1
    fresh = env.inbox()[b_id]
    assert fresh["model_version"] == 2 and fresh["stale"] is False

    # --- 版の切り替え（1 へ戻す）でも stale になる。同じ版への切り替えは何も変えない
    env.post("/api/models/1/activate", m.ModelSummary)
    assert env.inbox()[b_id]["stale"] is True
    env.post("/api/models/1/activate", m.ModelSummary)
    env.classify()
    assert env.inbox()[b_id]["model_version"] == 1

    # --- 取り消し：保存 → 再学習 → 取り消しで、予測結果のない項目は受信箱で未分類に戻り、再分類できる
    c_id = env.upload("c.png", COLORS["B"], 903)
    env.classify([c_id])
    saved_b = env.save(c_id, "B")
    env.train()  # 版 3。移動済み項目の結果はここで消える
    undone = env.post(f"/api/operations/{saved_b['operation_id']}/undo", m.UndoResponse)
    assert undone["item_id"] == c_id
    back = env.inbox()[c_id]
    assert back["status"] == "unclassified" and back["candidates"] == []
    assert env.classify([c_id])["n_classified"] == 1
    again = env.inbox()[c_id]
    assert again["candidates"][0]["target"] == "B" and again["model_version"] == 3
    env.get("/api/operations", m.OperationsResponse)
    assert saved["operation_id"]

    # --- 前処理パラメータ（長辺）を変えると、署名が変わって分類器は使用不可になる
    body = c.get("/api/settings").json()["settings"]
    body["extractor"]["long_side"] = 512
    put = env.check(c.put("/api/settings", json=body), m.SettingsResponse)
    assert put["requires_reextract"] is True
    models = env.get("/api/models", list[m.ModelSummary])
    assert all(not x["usable"] for x in models)
    err = c.post("/api/classify", json={"item_ids": None})
    assert err.status_code == 409 and err.json()["code"] == "MODEL_NOT_READY"


def test_classify_without_model_is_model_not_ready(env: Env) -> None:
    resp = env.client.post("/api/classify", json={"item_ids": None})
    assert resp.status_code == 409
    assert resp.json()["code"] == "MODEL_NOT_READY"
    assert env.get("/api/models", list[m.ModelSummary]) == []


def test_train_job_progress_scan_then_extract(env: Env) -> None:
    """学習ジョブは scan → extract の順に内訳つきで報告する。2回目は全画像がキャッシュ済み。"""
    from app.pipeline.jobs import make_train_job

    c = env.container
    n = len(COLORS) * PER_DEST

    def run() -> list[Any]:
        events: list[Any] = []
        job = make_train_job(
            c.settings, c.library_index, c.feature_store, c.trainer, c.model_store,
            c.prediction_writer,
        )
        job(lambda *a: events.append(a))
        return events

    events = run()
    phases = [p for i, (_, _, p, *_) in enumerate(events) if i == 0 or events[i - 1][2] != p]
    assert phases[:3] == ["scan", "extract", "fit"]
    scan = [e for e in events if e[2] == "scan"]
    assert scan[-1][0] == scan[-1][1] == n and scan[-1][3].computed == n
    extract = [e for e in events if e[2] == "extract"]
    last = extract[-1][3]
    assert extract[-1][0] == extract[-1][1] == n
    assert (last.todo, last.computed, last.cached, last.failed) == (n, n, 0, 0)

    extract = [e for e in run() if e[2] == "extract"]
    assert (extract[-1][3].cached, extract[-1][3].computed) == (n, 0)


def test_active_jobs_api_returns_running_job(env: Env) -> None:
    """再読み込み後に進捗へ戻れるよう、実行中のジョブを kind で引ける。終わったら返さない。"""
    import threading

    release = threading.Event()
    job_id = env.container.job_runner.submit("train", lambda _p: (release.wait(5), {})[1])
    try:
        body = env.get("/api/jobs?kind=train", list[m.JobResponse])
        assert [j["id"] for j in body] == [job_id]
        assert env.get("/api/jobs?kind=classify", list[m.JobResponse]) == []
    finally:
        release.set()
    env.job(job_id)
    assert env.get("/api/jobs", list[m.JobResponse]) == []


def test_cancel_train_keeps_hashes_and_model(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """ハッシュ計算の途中で中止しても計算済みのハッシュは残り、新しい版は作られず、モデルを外す。"""
    import app.store.library as library_mod
    from app.contracts.errors import AppError
    from app.contracts.types import ProgressDetail
    from app.pipeline.jobs import make_train_job

    monkeypatch.setattr(library_mod, "REPORT_SECONDS", 0.0)
    monkeypatch.setattr(library_mod, "FLUSH_EVERY", 10**6)  # 中止で書かれることを確かめる
    c = env.container

    def cancel_at_3(_d: int, _t: int, _p: str, detail: ProgressDetail | None = None) -> None:
        if detail is not None and detail.stage == "hashing" and detail.computed >= 3:
            raise AppError("JOB_CANCELLED", "cancelled by user")

    job = make_train_job(
        c.settings, c.library_index, c.feature_store, c.trainer, c.model_store, c.prediction_writer
    )
    closed: list[int] = []
    monkeypatch.setattr(ColorExtractor, "close", lambda self: closed.append(1))
    with pytest.raises(AppError):
        job(cancel_at_3)
    assert closed == [1]  # 中止でモデルを GPU から外す（特徴抽出の前の scan で中止しても）
    with c.db.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 3
    assert c.model_store.list() == []

    res = env.client.post("/api/jobs/job_missing/cancel")
    assert res.status_code == 404 and res.json()["code"] == "NOT_FOUND"
    assert env.train()["model_version"] == 1  # 中止のあとも普通に学習できる
