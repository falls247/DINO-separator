from __future__ import annotations

from app.store.fsops import sha256_file
from tests.unit.td.conftest import Env, make_image


def _scan(env: Env) -> None:
    env.lib_store().scan(hash_missing=True)


def test_library_thumb_found_and_rejected(env: Env) -> None:
    a = make_image(env.library / "A" / "a.png", 1)
    sub = make_image(env.library / "A" / "sub" / "b.png", 2)
    top = make_image(env.library / "top.png", 3)  # 分類対象に属さない
    hidden = make_image(env.library / "A" / ".h" / "c.png", 4)
    _scan(env)
    url = "/api/library-images/{}/thumb"
    ok = env.client.get(url.format(sha256_file(a)))
    assert ok.status_code == 200 and ok.headers["content-type"] == "image/webp"
    assert env.client.get(url.format(sha256_file(sub))).status_code == 200
    assert env.client.get(url.format(sha256_file(top))).status_code == 404
    assert env.client.get(url.format(sha256_file(hidden))).status_code == 404
    # パス・不正なハッシュは受け付けない
    assert env.client.get(url.format("..%2F..%2Fa.png")).status_code == 404
    assert env.client.get(url.format("0" * 64)).status_code == 404
    etag = ok.headers["etag"]
    assert env.client.get(url.format(sha256_file(a)), headers={"if-none-match": etag}).status_code == 304


def test_library_thumb_moved_excluded_outside(env: Env) -> None:
    a = make_image(env.library / "A" / "a.png", 1)
    b = make_image(env.library / "B" / "b.png", 2)
    out = make_image(env.tmp / "outside" / "o.png", 5)
    inbox = make_image(env.temp / "t.png", 6)
    _scan(env)
    sa, sb = sha256_file(a), sha256_file(b)
    # images テーブルに誤って外の行があっても返さない
    with env.container.db.transaction() as conn:
        for p in (out, inbox):
            conn.execute(
                "INSERT INTO images(path, sha256, size_bytes, mtime_ns, width, height) "
                "VALUES (?,?,?,?,?,?)",
                (str(p), sha256_file(p), 1, 1, 1, 1),
            )
    for p in (out, inbox):
        assert env.client.get(f"/api/library-images/{sha256_file(p)}/thumb").status_code == 404
    env.lib_store().set_exclusions(["B"])
    assert env.client.get(f"/api/library-images/{sb}/thumb").status_code == 404  # 除外
    a.unlink()  # 学習後に消した
    assert env.client.get(f"/api/library-images/{sa}/thumb").status_code == 404
    moved = env.library / "B2" / "a.png"
    moved.parent.mkdir()
    make_image(moved, 1)  # 同じ内容が別の場所へ移った
    _scan(env)
    assert env.client.get(f"/api/library-images/{sa}/thumb").status_code == 200
