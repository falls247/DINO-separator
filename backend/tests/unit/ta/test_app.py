from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import ConfigSettings
from app.core.jobs import SqliteJobRunner
from app.core.paths import LocalPathGuard
from app.deps import Container
from app.main import build_fake_container, create_app
from app.store.db import Database


@pytest.fixture
def container(env: Path, cfg: ConfigSettings) -> Container:
    c = build_fake_container(env / "fake")
    db = Database(cfg.data_dir / "dino.sqlite3")
    c.settings, c.settings_admin = cfg, cfg
    c.path_guard = LocalPathGuard(cfg)
    c.job_runner = SqliteJobRunner(db, flush_interval=0)
    c.db = db
    return c


def test_settings_api_and_error_format(container: Container) -> None:
    client = TestClient(create_app(container, static_dir=Path("/nonexistent")))
    body = client.get("/api/settings").json()
    assert body["config_path"].endswith("config.toml")
    body["settings"]["classifier"]["top_k"] = 4
    assert client.put("/api/settings", json=body["settings"]).status_code == 200
    body["settings"]["classifier"]["tau1"] = 9
    r = client.put("/api/settings", json=body["settings"])
    assert r.status_code == 400 and set(r.json()) == {"code", "message"}
    assert r.json()["code"] == "INVALID_SETTINGS"
    r = client.put("/api/settings", json={"settings": 1})
    assert r.status_code == 422 and r.json()["code"] == "VALIDATION_ERROR"
    r = client.get("/api/jobs/none")
    assert r.status_code == 404 and r.json()["code"] == "NOT_FOUND"


def test_unexpected_error_is_500_internal(container: Container) -> None:
    app = create_app(container, static_dir=Path("/nonexistent"))

    @app.get("/api/_boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    r = TestClient(app, raise_server_exceptions=False).get("/api/_boom")
    assert r.status_code == 500
    assert r.json() == {"code": "INTERNAL", "message": "internal server error"}


def test_sse_midway_connect_and_close_on_finish(container: Container) -> None:
    app = create_app(container, static_dir=Path("/nonexistent"))
    client = TestClient(app)
    gate = threading.Event()

    def fn(progress):  # type: ignore[no-untyped-def]
        progress(3, 10, "extract")
        gate.wait(5)
        progress(10, 10, "fit")
        return {"ok": True}

    job_id = container.job_runner.submit("train", fn)
    events: list[dict[str, object]] = []
    with client.stream("GET", f"/api/jobs/{job_id}/events") as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        name = ""
        for line in r.iter_lines():
            if line.startswith("event:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                assert name == "job"
                events.append(json.loads(line.split(":", 1)[1]))
                if len(events) == 1:
                    gate.set()
    assert events[0]["state"] in ("queued", "running")
    assert events[-1]["state"] == "succeeded" and events[-1]["result"] == {"ok": True}


def test_cors_and_static(
    container: Container, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>spa</html>")
    (dist / "a.js").write_text("js")
    origin = {"Origin": "http://localhost:5173"}
    monkeypatch.delenv("DINO_SEPARATOR_DEV", raising=False)
    c = TestClient(create_app(container, static_dir=dist))
    assert c.get("/a.js").text == "js"
    assert "spa" in c.get("/some/route").text
    assert "spa" in c.get("/../secret").text
    r = c.get("/api/nothing")
    assert r.status_code == 404 and r.json()["code"] == "NOT_FOUND"
    assert "access-control-allow-origin" not in c.get("/api/settings", headers=origin).headers
    monkeypatch.setenv("DINO_SEPARATOR_DEV", "1")
    c = TestClient(create_app(container, static_dir=dist))
    h = c.get("/api/settings", headers=origin).headers
    assert h["access-control-allow-origin"] == "http://localhost:5173"
    assert (
        "access-control-allow-origin"
        not in c.get("/api/settings", headers={"Origin": "http://evil.example"}).headers
    )


def test_host_and_origin_guard(
    container: Container, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html>spa</html>")
    monkeypatch.delenv("DINO_SEPARATOR_DEV", raising=False)
    monkeypatch.setenv("DINO_SEPARATOR_PORT", "8765")
    c = TestClient(create_app(container, static_dir=dist), base_url="http://127.0.0.1:8765")
    # Host: 想定外（DNS リバインディング）は GET・静的配信も 403
    assert c.get("/api/settings", headers={"Host": "evil.example:8765"}).status_code == 403
    assert c.get("/", headers={"Host": "evil.example"}).status_code == 403
    assert c.get("/api/settings", headers={"Host": "127.0.0.1:9999"}).status_code == 403
    assert c.get("/api/settings", headers={"Host": "localhost:8765"}).status_code == 200
    # Origin: 状態変更要求は自分自身以外を拒否、Origin 無しと GET は通す
    for bad in ("http://evil.example", "null", "http://localhost:5173"):
        r = c.post("/api/inbox/rescan", headers={"Origin": bad})
        assert r.status_code == 403 and r.json()["code"] == "FORBIDDEN"
    assert c.get("/api/settings", headers={"Origin": "http://evil.example"}).status_code == 200
    assert (
        c.post("/api/inbox/rescan", headers={"Origin": "http://127.0.0.1:8765"}).status_code != 403
    )
    assert c.post("/api/inbox/rescan").status_code != 403
    # 開発時は Vite 経由（Host・Origin とも localhost:5173）を許可
    monkeypatch.setenv("DINO_SEPARATOR_DEV", "1")
    d = TestClient(create_app(container, static_dir=dist), base_url="http://localhost:5173")
    vite = {"Origin": "http://localhost:5173"}
    assert d.post("/api/inbox/rescan", headers=vite).status_code != 403
    assert d.post("/api/inbox/rescan", headers={"Origin": "http://evil.example"}).status_code == 403
    # ポート変更に追従
    monkeypatch.setenv("DINO_SEPARATOR_PORT", "9000")
    monkeypatch.delenv("DINO_SEPARATOR_DEV")
    p = TestClient(create_app(container, static_dir=dist), base_url="http://127.0.0.1:9000")
    assert p.get("/api/settings").status_code == 200
    assert p.get("/api/settings", headers={"Host": "127.0.0.1:8765"}).status_code == 403


def test_latest_finished_job_api(container: Container) -> None:
    client = TestClient(create_app(container, static_dir=Path("/nonexistent")))
    assert client.get("/api/jobs/latest", params={"kind": "train"}).json() is None
    assert client.get("/api/jobs/latest").status_code == 422  # kind は必須
    runner = container.job_runner
    jid = runner.submit("train", lambda _: {"n_failed": 1, "failures": [{"path": "a.png", "reason": "bad"}]})
    for _ in range(300):
        if runner.get(jid).state == "succeeded":  # type: ignore[union-attr]
            break
        threading.Event().wait(0.01)
    body = client.get("/api/jobs/latest", params={"kind": "train"}).json()
    assert body["id"] == jid and body["seen"] is False and body["result"]["n_failed"] == 1
    assert client.post(f"/api/jobs/{jid}/seen").json()["seen"] is True
    assert client.get("/api/jobs/latest", params={"kind": "train"}).json()["seen"] is True
    assert client.post("/api/jobs/none/seen").status_code == 404
