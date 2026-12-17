from __future__ import annotations

import os
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.core.config import ConfigSettings
from app.maintenance import _delete_in, clean_model_tmp, main, prune_all
from app.store.db import Database
from app.store.thumbs import thumb_cache_path

SHA_KEEP_INBOX = "a" * 64
SHA_KEEP_OP = "b" * 64
SHA_OLD_OP = "c" * 64
SHA_GONE = "d" * 64


def _iso(days: int) -> str:
    return (datetime.now(UTC) - timedelta(days=days)).isoformat()


def _thumb(data_dir: Path, sha: str) -> Path:
    p = thumb_cache_path(data_dir, sha)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x" * 10)
    return p


@pytest.fixture
def env(tmp_path: Path):
    data = tmp_path / "data"
    lib = tmp_path / "lib"
    lib.mkdir()
    db = Database(data / "dino.sqlite3")
    db.migrate()
    settings = SimpleNamespace(library_root=lib, model_id="m/x", model_path=None, data_dir=data)
    return data, lib, db, settings


def _seed(db: Database, lib: Path) -> None:
    with db.transaction() as c:
        c.execute(
            "INSERT INTO inbox_items(id, path, filename, sha256, size_bytes, mtime_ns, width, height, moved, added_at)"
            " VALUES('i1','/t/a.png','a.png',?,1,1,1,1,0,'t'),('i2','/t/g.png','g.png',?,1,1,1,1,1,'t')",
            (SHA_KEEP_INBOX, SHA_GONE),
        )
        for sha in (SHA_OLD_OP, SHA_KEEP_OP):  # seq の大きい SHA_KEEP_OP が直近
            c.execute(
                "INSERT INTO operations(id, state, created_at, type, item_id, src_path, src_filename, dest_area, sha256,"
                " prev_status) VALUES(?, 'done', 't', 'save', 'i2', '/s', 's', 'library', ?, 'unclassified')",
                (f"op_{sha[0]}", sha),
            )
        for jid, state, fin in (("old", "succeeded", _iso(40)), ("new", "failed", _iso(1)), ("run", "running", None)):
            c.execute(
                "INSERT INTO jobs(id, kind, state, created_at, finished_at) VALUES(?,?,?,?,?)",
                (jid, "train", state, _iso(50), fin),
            )
        c.executemany(
            "INSERT INTO images(path, sha256, size_bytes, mtime_ns, width, height) VALUES(?,?,1,1,1,1)",
            [(str(lib / "in.png"), "1" * 64), ("/elsewhere/out.png", "2" * 64)],
        )


def test_prune_all_removes_only_unused_data(env) -> None:
    data, lib, db, settings = env
    _seed(db, lib)
    keep = [_thumb(data, SHA_KEEP_INBOX), _thumb(data, SHA_KEEP_OP)]
    drop = [_thumb(data, SHA_GONE), _thumb(data, SHA_OLD_OP)]
    user_file = lib / "in.png"
    user_file.write_bytes(b"user")
    tmp_fit = data / "models" / "_tmp" / "fit-1"
    tmp_fit.mkdir(parents=True)
    (tmp_fit / "model.joblib").write_bytes(b"z" * 5)

    dry = prune_all(settings, data, dry_run=True, keep_operations=1)
    assert dry["thumbs"] == {"count": 2, "bytes": 20}
    assert dry["models_tmp"] == {"count": 1, "bytes": 5}
    assert dry["jobs"]["count"] == 1 and "images" not in dry
    assert all(p.exists() for p in keep + drop) and tmp_fit.exists()  # dry-run は何も消さない

    prune_all(settings, data, keep_operations=1)
    assert all(p.exists() for p in keep) and not any(p.exists() for p in drop)
    assert not tmp_fit.exists() and user_file.read_bytes() == b"user"
    with db.connect() as c:
        assert {r["id"] for r in c.execute("SELECT id FROM jobs")} == {"new", "run"}
        assert c.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 2  # 既定では images は消さない

    res = prune_all(settings, data, images_outside_root=True)
    assert res["images"]["count"] == 1
    with db.connect() as c:
        assert [r["path"] for r in c.execute("SELECT path FROM images")] == [str(lib / "in.png")]
    assert user_file.exists()


def test_stale_thumb_tmp_only_when_old(env) -> None:
    data, _lib, db, settings = env
    fresh = _thumb(data, SHA_GONE).with_name(".tmp-fresh.webp")
    fresh.write_bytes(b"1")
    old = fresh.with_name(".tmp-old.webp")
    old.write_bytes(b"1")
    os.utime(old, (time.time() - 7200,) * 2)
    prune_all(settings, data)
    assert fresh.exists() and not old.exists()


def test_delete_in_refuses_outside_and_does_not_follow_links(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep")
    with pytest.raises(ValueError):
        _delete_in(data, outside)
    link = data / "link"
    link.symlink_to(outside)
    _delete_in(data, link)
    assert not link.exists() and outside.read_text() == "keep"
    (data / "models" / "_tmp").mkdir(parents=True)
    (data / "models" / "_tmp" / "lnk").symlink_to(tmp_path)
    clean_model_tmp(data)
    assert tmp_path.exists() and outside.exists()


def test_cli_dry_run_reads_model_identity_from_config(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "config.toml"
    ConfigSettings(cfg)  # 既定の config.toml を作る
    data = tmp_path / "d"
    assert main(["prune", "--config", str(cfg), "--data-dir", str(data), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "dry-run" in out and "features" in out and "images" in out and "対象外" in out
    assert main(["prune", "--config", str(tmp_path / "none.toml")]) == 2
