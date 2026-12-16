"""移動・取り消し・削除禁止の安全性テスト。"""

from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

import app.store.fsops as fsops
from app.contracts.errors import AppError
from app.store.fsops import move_without_overwrite, sha256_file
from tests.unit.td.conftest import Env, make_image


def _tree_files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_save_moves_file_and_enters_training(env: Env) -> None:
    make_image(env.temp / "a.png", 1)
    make_image(env.library / "A" / "sub" / "old.png", 2)
    iid = env.act("x", "hold")  # 存在しない ID は項目単位で失敗するだけ
    assert iid["ok"] is False and iid["code"] == "NOT_FOUND"
    item = env.item_id("a.png")
    before = (env.temp / "a.png").read_bytes()
    res = env.act(item, "save", "A/sub")
    assert res["ok"] and res["dest_path"] == "A/sub/a.png" and res["operation_id"].startswith("op_")
    assert not (env.temp / "a.png").exists()
    assert (env.library / "A/sub/a.png").read_bytes() == before
    assert {s.ref.abs_path.name for s in env.lib_store().training_samples()} == {"old.png", "a.png"}
    # 移動済みの行は一覧から外れるが DB には残る
    assert env.client.get("/api/inbox").json()["total"] == 0
    ops = env.client.get("/api/operations").json()
    assert ops["total"] == 1 and ops["items"][0]["dest_path"] == "A/sub/a.png"


def test_same_name_gets_number_and_never_overwrites(env: Env) -> None:
    dest = env.library / "A"
    make_image(dest / "a.png", 100)
    make_image(dest / "a (1).png", 101)
    snapshot = _tree_files(dest)
    for seed in (1, 2):
        make_image(env.temp / "a.png", seed)
        res = env.act(env.item_id("a.png"), "save", "A")
        assert res["ok"]
    assert {res["dest_path"]} == {"A/a (3).png"}
    files = _tree_files(dest)
    assert all(files[k] == v for k, v in snapshot.items())  # 既存は不変
    assert len(files) == 4


@pytest.mark.parametrize("kind", ["dotdot", "abs_outside", "symlink_to_temp", "root", "hidden", "temp"])
def test_out_of_root_destinations_are_rejected(env: Env, kind: str) -> None:
    make_image(env.temp / "a.png", 1)
    outside = env.tmp / "outside"
    outside.mkdir()
    (env.library / "A").mkdir()
    os.symlink(env.temp, env.library / "A" / "link")  # temp を指すリンクは辿らない
    dest = {
        "dotdot": "../outside",
        "abs_outside": str(outside),
        "symlink_to_temp": "A/link",
        "root": "",
        "hidden": ".git",
        "temp": "../temp",
    }[kind]
    res = env.act(env.item_id("a.png"), "save", dest)
    assert res["ok"] is False
    assert res["code"] in {"PATH_OUT_OF_ROOT", "INVALID_NAME", "NOT_FOUND", "VALIDATION_ERROR"}
    assert (env.temp / "a.png").exists()
    assert list(outside.iterdir()) == [] and not (env.temp / "a (1).png").exists()
    assert env.client.get("/api/operations").json()["total"] == 0


def test_save_into_linked_folder_and_undo(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """正解ルートの外を指すリンクの中へ保存でき、学習ではリンク名で1回だけ出る（ハッシュも再計算しない）。取り消せる。"""
    make_image(env.temp / "a.png", 1)
    outside = env.tmp / "outside"
    (outside / "sub").mkdir(parents=True)
    os.symlink(outside, env.library / "L")
    res = env.act(env.item_id("a.png"), "save", "L/sub")
    assert res["ok"] is True
    assert (outside / "sub" / "a.png").exists() and not (env.temp / "a.png").exists()
    import app.store.library as library_mod

    monkeypatch.setattr(library_mod, "sha256_file", lambda p: pytest.fail(f"rehashed {p}"))
    samples = env.lib_store().training_samples()
    assert [(s.dest_path, s.ref.abs_path) for s in samples] == [
        ("L/sub", env.library.resolve() / "L" / "sub" / "a.png")
    ]
    status, body = _undo(env, res["operation_id"])
    assert status == 200 and (env.temp / "a.png").exists()
    assert list((outside / "sub").iterdir()) == []


def test_batch_continues_after_failure(env: Env) -> None:
    for i in range(3):
        make_image(env.temp / f"{i}.png", i)
    (env.library / "A").mkdir()
    ids = [env.item_id(f"{i}.png") for i in range(3)]
    body = {
        "actions": [
            {"item_id": ids[0], "type": "save", "dest_path": "A"},
            {"item_id": ids[1], "type": "save", "dest_path": "../x"},
            {"item_id": ids[2], "type": "save"},  # dest_path なし
            {"item_id": ids[2], "type": "hold"},
        ]
    }
    results = env.client.post("/api/items/actions", json=body).json()["results"]
    assert [r["ok"] for r in results] == [True, False, False, True]
    assert results[2]["code"] == "VALIDATION_ERROR"
    items = {i["id"]: i for i in env.client.get("/api/inbox").json()["items"]}
    assert items[ids[2]]["status"] == "held" and items[ids[2]]["hold_reason"] == "user"


def _undo(env: Env, op_id: str) -> tuple[int, dict]:  # type: ignore[type-arg]
    res = env.client.post(f"/api/operations/{op_id}/undo")
    return res.status_code, res.json()


def test_undo_restores_file_and_state(env: Env) -> None:
    make_image(env.temp / "a.png", 1)
    (env.library / "A").mkdir()
    item = env.item_id("a.png")
    env.container.inbox_index.mark_predicted(item, frozenset({"unknown"}))  # type: ignore[attr-defined]
    original = (env.temp / "a.png").read_bytes()
    op = env.act(item, "save", "A")["operation_id"]
    # temp 側に同名の別ファイルができた状態で取り消す
    make_image(env.temp / "a.png", 2)
    status, body = _undo(env, op)
    assert status == 200 and body["item_id"] == item and body["restored_filename"] == "a (1).png"
    assert (env.temp / "a (1).png").read_bytes() == original
    assert not (env.library / "A/a.png").exists()
    assert body["operation"]["undone"] is True
    items = {i["id"]: i for i in env.client.get("/api/inbox").json()["items"]}
    assert item in items and items[item]["filename"] == "a (1).png"
    # 再取り消し、存在しない ID
    assert _undo(env, op)[1]["code"] == "UNDO_NOT_POSSIBLE"
    assert _undo(env, "op_none")[0] == 404


@pytest.mark.parametrize("damage", ["missing", "changed"])
def test_undo_refuses_when_destination_changed(env: Env, damage: str) -> None:
    make_image(env.temp / "a.png", 1)
    (env.library / "A").mkdir()
    op = env.act(env.item_id("a.png"), "save", "A")["operation_id"]
    dest = env.library / "A" / "a.png"
    if damage == "missing":
        dest.rename(env.tmp / "moved_by_user.png")
        kept = env.tmp / "moved_by_user.png"
    else:
        make_image(dest, 77)
        kept = dest
    content = kept.read_bytes()
    status, body = _undo(env, op)
    assert status == 409 and body["code"] == "UNDO_NOT_POSSIBLE"
    assert kept.read_bytes() == content and not (env.temp / "a.png").exists()


@pytest.mark.parametrize("inside", [True, False])
def test_unknown_dest_move_and_undo(env: Env, inside: bool) -> None:
    make_image(env.temp / "u.png", 5)
    make_image(env.library / "A" / "k.png", 6)
    item = env.item_id("u.png")
    res = env.act(item, "save_unknown")
    assert res["code"] == "UNKNOWN_DEST_NOT_SET" and (env.temp / "u.png").exists()
    env.settings.unknown_dest = env.library / "該当なし" if inside else env.tmp / "unknown_out"
    res = env.act(item, "save_unknown")
    assert res["ok"] and res["dest_path"] == "u.png"
    assert (env.settings.unknown_dest / "u.png").exists() and not (env.temp / "u.png").exists()
    assert {s.ref.abs_path.name for s in env.lib_store().training_samples()} == {"k.png"}
    with env.container.db.connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM images WHERE path LIKE '%u.png'").fetchone()[0]
    assert n == (1 if inside else 0)  # 正解ルートの外は images に登録しない
    status, body = _undo(env, res["operation_id"])
    assert status == 200 and (env.temp / "u.png").exists()
    assert not (env.settings.unknown_dest / "u.png").exists()


def test_unknown_dest_overlapping_temp_is_rejected(env: Env) -> None:
    make_image(env.temp / "u.png", 5)
    env.settings.unknown_dest = env.temp / "sub"
    res = env.act(env.item_id("u.png"), "save_unknown")
    assert res["ok"] is False and (env.temp / "u.png").exists()


# ---------------------------------------------------------------- fsops 直接
def test_cross_device_copy_verifies_then_removes_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_image(tmp_path / "src" / "a.png", 1)
    dest_dir = tmp_path / "dst"
    dest_dir.mkdir()
    (dest_dir / "a.png").write_bytes(b"existing")
    sha = sha256_file(src)

    def exdev(*_: object) -> None:
        raise OSError(errno.EXDEV, "cross-device")

    monkeypatch.setattr(fsops.os, "replace", exdev)
    out = move_without_overwrite(src, dest_dir, "a.png", sha)
    assert out.name == "a (1).png" and sha256_file(out) == sha and not src.exists()
    assert (dest_dir / "a.png").read_bytes() == b"existing"


def test_cross_device_failure_keeps_source_and_cleans_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_image(tmp_path / "src" / "a.png", 1)
    dest_dir = tmp_path / "dst"
    dest_dir.mkdir()
    original = src.read_bytes()
    sha = sha256_file(src)
    monkeypatch.setattr(
        fsops.os, "replace", lambda *_: (_ for _ in ()).throw(OSError(errno.EXDEV, "x"))
    )
    monkeypatch.setattr(fsops, "_copy_into", lambda s, r: r.path.write_bytes(b"corrupt"))
    with pytest.raises(AppError):
        move_without_overwrite(src, dest_dir, "a.png", sha)
    assert src.read_bytes() == original and list(dest_dir.iterdir()) == []


def test_remove_refuses_foreign_files(tmp_path: Path) -> None:
    a = make_image(tmp_path / "a.png", 1)
    res = fsops.reserve_name(tmp_path, "r.png")
    os.link(tmp_path / "r.png", tmp_path / "keep.png")  # inode の再利用を避ける
    (tmp_path / "r.png").unlink()
    (tmp_path / "r.png").write_bytes(b"user data")  # 予約後に別のファイルに入れ替わった
    assert fsops.remove_file_safely(tmp_path / "r.png", own=res) is False
    assert fsops.remove_file_safely(a, verified_copy=a, sha256="0" * 64) is False
    with pytest.raises(ValueError):
        fsops.remove_file_safely(a)
    assert a.exists() and (tmp_path / "r.png").read_bytes() == b"user data"


def test_only_one_function_deletes_files() -> None:
    """削除系の呼び出しが TD のコードに現れるのは fsops.remove_file_safely の中だけ。"""
    import ast

    root = Path(fsops.__file__).parent.parent
    files = [root / "store" / n for n in ("fsops.py", "library.py", "inbox.py", "operations.py", "thumbs.py")]
    files += [root / "api" / n for n in ("library.py", "inbox.py", "items.py", "images.py")]
    banned = {"unlink", "remove", "rmdir", "rmtree", "rename", "move", "truncate", "removedirs"}
    hits: list[tuple[str, str]] = []
    for f in files:
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            for call in [c for c in ast.walk(fn) if isinstance(c, ast.Call)]:
                name = getattr(call.func, "attr", getattr(call.func, "id", ""))
                if name in banned:
                    hits.append((f.name, fn.name))
    assert set(hits) == {("fsops.py", "remove_file_safely")}, hits
