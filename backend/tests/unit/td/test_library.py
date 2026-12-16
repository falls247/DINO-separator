from __future__ import annotations

import os
from pathlib import Path

import pytest

import app.store.library as library_mod
from app.contracts.types import ProgressDetail
from tests.unit.td.conftest import Env, make_image


def _node(tree: dict, path: str) -> dict:  # type: ignore[type-arg]
    def walk(n: dict) -> dict | None:  # type: ignore[type-arg]
        if n["path"] == path:
            return n
        for c in n["children"]:
            if (r := walk(c)) is not None:
                return r
        return None

    found = walk(tree["root"])
    assert found is not None, path
    return found


def test_scan_tree_counts_and_skips(env: Env) -> None:
    lib = env.library
    for i in range(3):
        make_image(lib / "分類 A" / f"a{i}.png", i)
    make_image(lib / "分類 A" / "サブ(1)" / "x.jpg", 10)
    make_image(lib / "分類 A" / "サブ(1)" / "y.webp", 11)
    make_image(lib / "B&C" / "z.bmp", 12)
    make_image(lib / "B&C" / "g.gif", 13)
    (lib / "空").mkdir()
    make_image(lib / ".hidden" / "h.png", 14)  # 隠しフォルダ
    make_image(lib / "分類 A" / ".h.png", 15)  # 隠しファイル
    make_image(lib / "root.png", 16)  # 正解ルート直下
    (lib / "分類 A" / "broken.png").write_bytes(b"not an image")
    (lib / "分類 A" / "note.txt").write_text("x")
    os.symlink(lib / "B&C", lib / "link")

    res = env.client.get("/api/library/tree")
    assert res.status_code == 200
    tree = res.json()
    # ツリーはファイルを開かないので、壊れた画像も拡張子で数える
    assert tree["summary"] == {"n_targets": 2, "n_destinations": 3, "n_images": 8, "n_unhashed": 8}
    assert tree["unreadable"] == []
    root = tree["root"]
    assert root["total_count"] == 8
    assert [c["path"] for c in root["children"]] == ["B&C", "分類 A", "空"]
    a = _node(tree, "分類 A")
    assert (a["direct_count"], a["total_count"]) == (4, 6)
    assert _node(tree, "空")["total_count"] == 0
    assert _node(tree, "分類 A/サブ(1)")["warnings"] == ["FEW_IMAGES"]
    # 学習用の走査は中身を読み、壊れた画像を外す
    samples = env.lib_store().training_samples()
    assert len(samples) == 7
    assert all(s.ref.abs_path.name != "broken.png" for s in samples)


def test_exclusion_applies_to_children_and_samples(env: Env) -> None:
    lib = env.library
    for i in range(2):
        make_image(lib / "A" / f"a{i}.png", i)
        make_image(lib / "A" / "sub" / f"s{i}.png", 10 + i)
        make_image(lib / "B" / f"b{i}.png", 20 + i)
    res = env.client.put(
        "/api/library/exclusions", json={"excluded": ["A/", "A\\sub", "gone/x", ""]}
    )
    assert res.status_code == 200
    assert res.json()["excluded"] == ["A", "A/sub", "gone/x"]  # 消えたフォルダも受け付ける
    assert env.settings.excluded_paths() == ["A", "A/sub", "gone/x"]
    tree = env.client.get("/api/library/tree").json()
    assert _node(tree, "A")["excluded"] is True
    sub = _node(tree, "A/sub")
    assert sub["excluded_by_parent"] is True and sub["warnings"] == []
    samples = env.lib_store().training_samples()
    assert {s.target for s in samples} == {"B"}
    # サブフォルダだけ除外
    env.settings.set_excluded_paths(["A/sub"])
    assert {s.dest_path for s in env.lib_store().training_samples()} == {"A", "B"}


@pytest.mark.parametrize("bad", ["..", "../x", "A/../../x"])
def test_exclusion_rejects_outside_paths(env: Env, bad: str) -> None:
    res = env.client.put("/api/library/exclusions", json={"excluded": [bad]})
    assert res.status_code == 400
    assert res.json()["code"] == "PATH_OUT_OF_ROOT"
    assert env.settings.excluded_paths() == []


def test_hash_is_reused_when_unchanged(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    for i in range(3):
        make_image(env.library / "A" / f"{i}.png", i)
    store = env.lib_store()
    calls: list[Path] = []
    real = library_mod.sha256_file
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: (calls.append(p), real(p))[1])
    first = store.training_samples()
    assert len(calls) == 3
    assert [s.ref.sha256 for s in store.training_samples()] == [s.ref.sha256 for s in first]
    assert len(calls) == 3  # 2回目は再計算しない
    make_image(
        env.library / "A" / "0.png", 99
    )  # 内容変更（更新時刻・サイズが変わる前提で時刻を進める）
    os.utime(env.library / "A" / "0.png", ns=(1, 1))
    store.training_samples()
    assert len(calls) == 4


def test_duplicates_and_few_warnings(env: Env) -> None:
    lib = env.library
    for i in range(5):
        make_image(lib / "A" / f"{i}.png", i)
    make_image(lib / "B" / "dup.png", 0)  # A/0.png と同じ内容
    make_image(lib / "B" / "other.png", 50)
    before = env.lib_store().summary()
    assert before.n_unhashed == 7 and not any(w.code == "DUPLICATES" for w in before.warnings)
    env.lib_store().training_samples()  # ハッシュを計算すると重複が分かる
    summary = env.lib_store().summary()
    assert summary.n_unhashed == 0 and len(summary.sha256s) == 6
    codes = {(w.code, w.path) for w in summary.warnings}
    assert ("DUPLICATES", "A") in codes and ("DUPLICATES", "B") in codes
    assert ("FEW_IMAGES", "B") in codes and ("FEW_IMAGES", "A") not in codes
    assert len(env.lib_store().training_samples()) == 7  # 重複もすべて返す


@pytest.mark.parametrize(
    ("parent", "name", "status", "code", "created"),
    [
        ("", "新規", 200, None, True),
        ("A", "サブX", 200, None, True),
        ("A", "exists", 200, None, False),
        ("nope", "x", 404, "NOT_FOUND", None),
        ("..", "x", 400, "PATH_OUT_OF_ROOT", None),
        ("A", "a/b", 400, "INVALID_NAME", None),
        ("A", ".hid", 400, "INVALID_NAME", None),
    ],
)
def test_create_folder(
    env: Env, parent: str, name: str, status: int, code: str | None, created: bool | None
) -> None:
    (env.library / "A" / "exists").mkdir(parents=True)
    res = env.client.post("/api/library/folders", json={"parent": parent, "name": name})
    assert res.status_code == status
    body = res.json()
    if code:
        assert body["code"] == code
    else:
        assert body["created"] is created
        assert (env.library / body["path"]).is_dir()
    assert not (env.tmp.parent / "x").exists()


def test_unknown_dest_inside_library_is_never_trained(env: Env) -> None:
    lib = env.library
    for i in range(2):
        make_image(lib / "A" / f"{i}.png", i)
        make_image(lib / "該当なし" / f"{i}.png", 30 + i)
    env.settings.unknown_dest = lib / "該当なし"
    env.settings.set_excluded_paths([])
    tree = env.client.get("/api/library/tree").json()
    assert _node(tree, "該当なし")["is_unknown_dest"] is True
    assert _node(tree, "A")["is_unknown_dest"] is False
    assert tree["root"]["total_count"] == 2
    assert {s.target for s in env.lib_store().training_samples()} == {"A"}


def test_temp_inside_library_is_not_training_data(env: Env) -> None:
    lib = env.library
    for i in range(2):
        make_image(lib / "A" / f"{i}.png", i)
    env.settings.temp_dir = lib / "inbox"  # 正解ルート直下に temp を置く
    make_image(env.temp / "new.png", 50)
    make_image(env.temp / "sub" / "deep.png", 51)  # temp の下のフォルダも学習に入れない
    tree = env.client.get("/api/library/tree").json()
    assert [c["path"] for c in tree["root"]["children"]] == ["A"]
    assert tree["root"]["total_count"] == 2 and tree["summary"]["n_targets"] == 1
    assert {s.target for s in env.lib_store().training_samples()} == {"A"}
    # temp の中にはフォルダを作れず、temp を保存先にもできない。受信箱には普通に並ぶ
    r = env.client.post("/api/library/folders", json={"parent": "inbox", "name": "x"})
    assert r.status_code == 400 and r.json()["code"] == "PATH_OUT_OF_ROOT"
    item = env.item_id("new.png")
    res = env.client.post(
        "/api/items/actions",
        json={"actions": [{"item_id": item, "type": "save", "dest_path": "inbox"}]},
    ).json()["results"][0]
    assert res["ok"] is False and res["code"] == "PATH_OUT_OF_ROOT"
    assert (env.temp / "new.png").is_file()


def test_interrupted_scan_keeps_hashes(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """途中で止まった走査でも計算済みのハッシュは残り、次の走査で再計算しない。"""
    for i in range(6):
        make_image(env.library / "A" / f"{i}.png", i)
    store = env.lib_store()
    monkeypatch.setattr(library_mod, "FLUSH_EVERY", 2)
    calls: list[Path] = []
    real = library_mod.sha256_file

    def failing(p: Path) -> str:
        if len(calls) == 4:
            raise RuntimeError("interrupted")
        calls.append(p)
        return real(p)

    monkeypatch.setattr(library_mod, "sha256_file", failing)
    with pytest.raises(RuntimeError):
        store.training_samples()
    assert len(calls) == 4
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: (calls.append(p), real(p))[1])
    assert len(store.training_samples()) == 6
    assert len(calls) == 6  # 残りの2枚だけ計算する


def test_concurrent_scans_hash_once(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """同時に来た走査は直列になり、同じ画像を二重に読まない。"""
    import threading

    for i in range(4):
        make_image(env.library / "A" / f"{i}.png", i)
    calls: list[Path] = []
    real = library_mod.sha256_file
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: (calls.append(p), real(p))[1])
    results: list[int] = []
    threads = [
        threading.Thread(target=lambda: results.append(len(env.lib_store().training_samples())))
        for _ in range(3)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results == [4, 4, 4]
    assert len(calls) == 4


def test_tree_and_summary_do_not_open_files(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """ツリーと要約はファイルを開かず、学習用の走査（ロック中）の後ろで待たない。"""
    for i in range(3):
        make_image(env.library / "A" / f"{i}.png", i)

    def boom(_p: Path) -> object:
        raise AssertionError("must not open files")

    monkeypatch.setattr(library_mod, "sha256_file", boom)
    monkeypatch.setattr(library_mod, "read_image_header", boom)
    with library_mod._SCAN_LOCK:  # 学習用の走査が動いている状態
        assert env.client.get("/api/library/tree").json()["summary"]["n_images"] == 3
        assert env.lib_store().summary().n_unhashed == 3


def test_training_samples_reports_scan_progress(env: Env) -> None:
    """一覧作成 → ハッシュ計算の順に報告し、最後は done == total。計算済みの画像は total とバイト数に入れない。"""
    make_image(env.library / "A" / "old.png", 0)
    env.lib_store().training_samples()
    new = [make_image(env.library / "A" / f"{i}.png", i) for i in range(1, 3)]
    broken = env.library / "A" / "broken.png"
    broken.write_bytes(b"not an image")  # 最後に読む画像が失敗しても done は total に届く
    events: list[tuple[int, int, str, ProgressDetail | None]] = []
    env.lib_store().training_samples(lambda *a: events.append(a))

    assert all(e[2] == "scan" for e in events)
    stages = [e[3].stage for e in events if e[3] is not None]
    assert stages[0] == "listing" and stages[-1] == "hashing"
    assert stages == sorted(stages, key=["listing", "hashing"].index)
    done, total, _, last = events[-1]
    assert last is not None
    assert (done, total) == (3, 3)
    assert (last.computed, last.cached, last.failed) == (2, 1, 1)
    size = sum(p.stat().st_size for p in [*new, broken])
    assert last.bytes_done == last.bytes_total == size


def test_switching_library_root_keeps_hashes(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """正解ルートを切り替えても、外になった行は消えない。/lib と /lib2 を取り違えない。"""
    root_a = env.library
    root_b = env.tmp / (root_a.name + "2")  # 文字列の前方一致では root_a の配下に見える
    for i in range(3):
        make_image(root_a / "A" / f"{i}.png", i)
    make_image(root_b / "B" / "x.png", 99)
    calls: list[Path] = []
    real = library_mod.sha256_file
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: (calls.append(p), real(p))[1])

    assert len(env.lib_store().training_samples()) == 3
    env.settings.library_root = root_b
    assert len(env.lib_store().training_samples()) == 1
    env.settings.library_root = root_a
    assert len(env.lib_store().training_samples()) == 3
    assert len(calls) == 4  # A の3枚は戻したときに再計算しない
    env.settings.library_root = root_b
    calls.clear()
    assert len(env.lib_store().training_samples()) == 1
    assert calls == []  # A の走査で B の行（/lib2）を消していない

    (root_a / "A" / "0.png").unlink()
    env.settings.library_root = root_a
    env.lib_store().training_samples()
    with env.container.db.connect() as conn:
        paths = {r["path"] for r in conn.execute("SELECT path FROM images")}
    assert str(root_a / "A" / "0.png") not in paths  # 配下の消えた画像の行は消す
    assert str(root_b / "B" / "x.png") in paths


def test_excluded_folder_is_not_hashed(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """除外フォルダは学習の走査で中身を読まない。ツリーには出る。外すと計算し、戻しても行は残る。"""
    for i in range(2):
        make_image(env.library / "A" / f"{i}.png", i)
        make_image(env.library / "X" / "sub" / f"{i}.png", 10 + i)
    env.settings.set_excluded_paths(["X"])
    calls: list[Path] = []
    real = library_mod.sha256_file
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: (calls.append(p), real(p))[1])

    assert {s.dest_path for s in env.lib_store().training_samples()} == {"A"}
    assert all("X" not in p.parts for p in calls)
    tree = env.client.get("/api/library/tree").json()
    assert _node(tree, "X/sub")["direct_count"] == 2  # 中身はツリーに出る（除外を外せる）
    assert _node(tree, "X/sub")["excluded_by_parent"] is True
    assert tree["summary"]["n_images"] == 2
    s = env.lib_store().summary()
    assert (s.n_images, s.n_unhashed, s.n_destinations) == (2, 0, 1)

    env.settings.set_excluded_paths([])
    assert len(env.lib_store().training_samples()) == 4
    assert len(calls) == 4  # 外したら計算する
    env.settings.set_excluded_paths(["X"])
    env.lib_store().training_samples()
    env.settings.set_excluded_paths([])
    env.lib_store().training_samples()
    assert len(calls) == 4  # 除外中の走査で X の行を消していない


def test_follows_dir_links_outside_root(env: Env) -> None:
    """正解ルートの外を指すリンクはツリーと学習に出る。同じ先への2本目・上位・temp・中を指すリンクは辿らない。"""
    outside = env.tmp / "ext"
    for i in range(2):
        make_image(outside / "sub" / f"{i}.png", 20 + i)
    make_image(env.library / "A" / "a.png", 1)
    os.symlink(outside, env.library / "L")
    os.symlink(outside / "sub", env.library / "M")  # 辿り済みの先と重なる
    os.symlink(env.tmp, env.library / "A" / "up")  # 正解ルートの上位（ループ）
    os.symlink(env.temp, env.library / "T")
    os.symlink(env.library / "A", env.library / "inner")  # 中を指す（二重計上）

    tree = env.client.get("/api/library/tree").json()
    assert [c["path"] for c in tree["root"]["children"]] == ["A", "L"]
    assert _node(tree, "L/sub")["direct_count"] == 2
    samples = env.lib_store().training_samples()
    assert sorted(s.dest_path for s in samples) == ["A", "L/sub", "L/sub"]
    assert {s.ref.abs_path for s in samples if s.dest_path == "L/sub"} == {
        env.library.resolve() / "L" / "sub" / f"{i}.png" for i in range(2)
    }


def test_unreachable_link_keeps_hashes(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """リンク先に届かない間（ドライブ未接続など）も、配下のハッシュの行を消さない。戻れば再計算しない。"""
    outside = env.tmp / "ext"
    make_image(outside / "sub" / "0.png", 1)
    os.symlink(outside, env.library / "L")
    assert len(env.lib_store().training_samples()) == 1
    outside.rename(env.tmp / "ext_off")
    assert env.lib_store().training_samples() == []
    assert ("L", "link target not found") in env.lib_store().scan().unreadable
    (env.tmp / "ext_off").rename(outside)
    monkeypatch.setattr(library_mod, "sha256_file", lambda p: pytest.fail(f"rehashed {p}"))
    assert len(env.lib_store().training_samples()) == 1
