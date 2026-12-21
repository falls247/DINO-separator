from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.export_openapi import SAMPLES_DIR, collect_samples
from app.main import build_fake_container, create_app
from app.store.db import Database


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(build_fake_container(tmp_path)))


def test_all_apis_return_sample_responses(client: TestClient) -> None:
    results = collect_samples(client)
    assert len(results) == 27
    for name, status, _ in results:
        assert status == 200, name
        assert (SAMPLES_DIR / f"{name}.json").exists(), f"missing sample: {name}"
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/api/train/summary", "/api/train/heads", "/api/jobs/{job_id}/events", "/api/operations"} <= paths


@pytest.mark.parametrize(
    ("method", "url", "kwargs", "status", "code"),
    [
        ("get", "/api/jobs/nope", {}, 404, "NOT_FOUND"),
        ("get", "/api/models/999", {}, 404, "NOT_FOUND"),
        ("put", "/api/library/exclusions", {"json": {}}, 422, "VALIDATION_ERROR"),
        (
            "post",
            "/api/library/folders",
            {"json": {"parent": "..", "name": "x"}},
            400,
            "PATH_OUT_OF_ROOT",
        ),
        (
            "post",
            "/api/library/folders",
            {"json": {"parent": "", "name": "a/b"}},
            400,
            "INVALID_NAME",
        ),
        ("get", "/api/nothing", {}, 404, "NOT_FOUND"),
    ],
)
def test_error_format(
    client: TestClient, method: str, url: str, kwargs: dict[str, object], status: int, code: str
) -> None:
    resp = client.request(method, url, **kwargs)  # type: ignore[arg-type]
    assert resp.status_code == status
    body = resp.json()
    assert set(body) == {"code", "message"}
    assert body["code"] == code


def test_migrations_apply_in_order_once(tmp_path: Path) -> None:
    mig = tmp_path / "mig"
    mig.mkdir()
    (mig / "000_T0_init.sql").write_text(
        "CREATE TABLE IF NOT EXISTS schema_migrations (name TEXT PRIMARY KEY, applied_at TEXT NOT NULL);"
    )
    (mig / "100_TA_jobs.sql").write_text("CREATE TABLE jobs (id TEXT PRIMARY KEY);")
    (mig / "010_T0_extra.sql").write_text("CREATE TABLE extra (id INTEGER);")
    db = Database(tmp_path / "x.sqlite3", mig)
    assert db.migrate() == ["000_T0_init.sql", "010_T0_extra.sql", "100_TA_jobs.sql"]
    assert db.migrate() == []
    (mig / "050_TB_features.sql").write_text("CREATE TABLE features (id INTEGER);")
    assert db.migrate() == ["050_TB_features.sql"]
    with db.connect() as conn:
        names = [
            r["name"] for r in conn.execute("SELECT name FROM schema_migrations ORDER BY rowid")
        ]
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert names[0] == "000_T0_init.sql" and len(names) == 4


def test_stabilize_replaces_random_ids_and_timestamps() -> None:
    from app.export_openapi import FIXED_TIMESTAMP, _stabilize

    ids: dict[str, str] = {}
    text = '{"a": "itm_aaaaaaaaaaaaaaaa", "b": "op_bbbbbbbbbbbbbbbb", "t": "2026-12-17T00:31:55.332444Z"}'
    out = _stabilize(text, ids)
    assert "itm_aaaa" not in out and "op_bbbb" not in out and ".332444" not in out
    assert FIXED_TIMESTAMP in out
    # 同じ ID は同じ連番、別ファイルでも ids を共有すれば対応が保たれる
    assert _stabilize('"itm_aaaaaaaaaaaaaaaa"', ids) == '"itm_0000000000000001"'
