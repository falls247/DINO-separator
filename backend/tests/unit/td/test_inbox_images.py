from __future__ import annotations

import io
import time
from collections.abc import Sequence

import pytest
from PIL import Image

from app.contracts.types import Candidate, Prediction
from tests.unit.td.conftest import Env, make_image


def _upload(env: Env, name: str, data: bytes) -> dict:  # type: ignore[type-arg]
    res = env.client.post("/api/inbox/upload", files=[("files", (name, data, "image/png"))])
    assert res.status_code == 200
    out: dict = res.json()["results"][0]  # type: ignore[type-arg]
    return out


def _png_bytes(size: tuple[int, int] = (10, 10), fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (1, 2, 3)).save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("name", "data", "ok", "code"),
    [
        ("a.png", _png_bytes(), True, None),
        ("a.png", _png_bytes(), True, None),  # 同名は連番
        ("b.jpg", _png_bytes(), False, "INVALID_IMAGE"),  # 拡張子と中身の不一致
        ("c.png", b"not an image", False, "INVALID_IMAGE"),
        ("d.txt", b"x", False, "INVALID_IMAGE"),
        ("e.png", _png_bytes((200, 200)), False, "FILE_TOO_LARGE"),
        ("../../evil.png", _png_bytes(), True, None),  # ディレクトリ成分は捨てる
    ],
)
def test_upload(env: Env, name: str, data: bytes, ok: bool, code: str | None) -> None:
    env.settings.upload_max_bytes = 300
    if name == "a.png":
        make_image(env.temp / "a.png", 1)
    res = _upload(env, name, data)
    assert res["ok"] is ok and res["code"] == code
    names = sorted(p.name for p in env.temp.iterdir())
    if ok:
        assert res["stored_filename"] in names and res["item_id"].startswith("itm_")
        assert not (env.tmp / "evil.png").exists()
        listed = {i["id"] for i in env.client.get("/api/inbox").json()["items"]}
        assert res["item_id"] in listed  # temp に置いた画像と同じ一覧に並ぶ
    else:
        assert all(not n.startswith(name.split(".")[0]) or n == "a.png" for n in names)


def test_upload_same_name_numbering(env: Env) -> None:
    first = _upload(env, "a.png", _png_bytes())
    second = _upload(env, "a.png", _png_bytes((11, 11)))
    assert (first["stored_filename"], second["stored_filename"]) == ("a.png", "a (1).png")


class _Reader:
    def __init__(self, preds: dict[str, Prediction]) -> None:
        self.preds = preds

    def get_many(self, item_ids: Sequence[str]) -> dict[str, Prediction]:
        return {i: self.preds[i] for i in item_ids if i in self.preds}


def test_list_filter_sort_page_and_state(env: Env) -> None:
    for i, n in enumerate(["b.png", "a.png", "c.png", "d.png"]):
        make_image(env.temp / n, i)
    env.inbox().sync()
    ids = {r["filename"]: r["id"] for r in env.client.get("/api/inbox").json()["items"]}
    inbox = env.inbox()
    preds = {
        ids["a.png"]: Prediction([Candidate("T1/x", "T1", 0.9)], frozenset(), 3),
        ids["b.png"]: Prediction([Candidate("T2", "T2", 0.5)], frozenset({"unknown"}), 3, True),
        ids["c.png"]: Prediction([Candidate("T1", "T1", 0.7)], frozenset(), 3),
    }
    for iid, p in preds.items():
        inbox.mark_predicted(iid, p.flags)
    env.container.prediction_reader = _Reader(preds)  # type: ignore[assignment]

    def get(**q: object) -> dict:  # type: ignore[type-arg]
        return env.client.get("/api/inbox", params=q).json()  # type: ignore[arg-type]

    names = lambda r: [i["filename"] for i in r["items"]]  # noqa: E731
    assert names(get()) == ["a.png", "c.png", "b.png", "d.png"]  # スコア降順、候補なしは末尾
    assert names(get(sort="score_asc")) == ["b.png", "c.png", "a.png", "d.png"]
    assert names(get(sort="filename_desc")) == ["d.png", "c.png", "b.png", "a.png"]
    assert names(get(status="held")) == ["b.png"]
    assert get(status="held")["items"][0]["stale"] is True
    assert names(get(flag="unknown")) == ["b.png"]
    assert names(get(target="T1")) == ["a.png", "c.png"]
    assert names(get(min_score=0.6, max_score=0.8)) == ["c.png"]
    page = get(sort="filename_asc", page=2, page_size=3)
    assert names(page) == ["d.png"] and page["total"] == 4 and page["page_size"] == 3
    assert get()["counts"] == {"unclassified": 1, "predicted": 2, "held": 1}
    assert env.client.get("/api/inbox", params={"page_size": 5001}).status_code == 422


def test_inbox_index_transitions(env: Env) -> None:
    for i in range(3):
        make_image(env.temp / f"{i}.png", i)
    inbox = env.inbox()
    pend = inbox.pending(None)
    assert len(pend) == 3
    a, b, c = (p[0] for p in pend)
    inbox.mark_predicted(a, frozenset())
    inbox.mark_predicted(b, frozenset({"mixed"}))
    env.act(c, "hold")
    inbox.mark_predicted(c, frozenset())  # held(user) は変えない
    status = {
        r["id"]: (r["status"], r["hold_reason"])
        for r in env.client.get("/api/inbox").json()["items"]
    }
    assert status == {a: ("predicted", None), b: ("held", "auto"), c: ("held", "user")}
    assert [p[0] for p in inbox.pending(None)] == []
    assert {p[0] for p in inbox.pending([a, c, "itm_zzz"])} == {a, c}  # 状態は問わない
    inbox.reset_predictions()
    status = {r["id"]: r["status"] for r in env.client.get("/api/inbox").json()["items"]}
    assert status == {a: "unclassified", b: "unclassified", c: "held"}
    # temp から直接消すと次の同期で外れる
    (env.temp / "0.png").unlink()
    res = env.client.post("/api/inbox/rescan").json()
    assert res == {"added": 0, "removed": 1, "total": 2}


def test_list_1000_items_is_fast(env: Env) -> None:
    for i in range(1000):
        make_image(env.temp / f"img{i:04d}.png", i, size=(8, 8))
    assert env.client.post("/api/inbox/rescan").json()["added"] == 1000
    best = min(_timed(env) for _ in range(3))
    print(f"inbox list 1000 items: {best * 1000:.0f} ms")
    assert best < 0.3


def _timed(env: Env) -> float:
    t = time.perf_counter()
    res = env.client.get("/api/inbox", params={"page_size": 1000})
    elapsed = time.perf_counter() - t
    assert res.status_code == 200 and len(res.json()["items"]) == 1000
    return elapsed


def test_images_thumb_full_and_cache(env: Env) -> None:
    src = env.temp / "wide.jpg"
    im = Image.new("RGB", (800, 400), (200, 10, 10))
    exif = Image.Exif()
    exif[0x0112] = 6  # 90 度回転 → 縦長になる
    im.save(src, exif=exif)
    item = env.item_id("wide.jpg")
    assert env.client.get("/api/inbox").json()["items"][0]["width"] == 400  # 回転を反映
    thumb = env.client.get(f"/api/images/{item}/thumb")
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/webp"
    assert "max-age" in thumb.headers["cache-control"]
    out = Image.open(io.BytesIO(thumb.content))
    assert out.format == "WEBP" and max(out.size) == 320 and out.size[1] > out.size[0]
    assert list((env.settings.data_dir / "thumbs").rglob("*.webp"))
    again = env.client.get(
        f"/api/images/{item}/thumb", headers={"If-None-Match": thumb.headers["etag"]}
    )
    assert again.status_code == 304
    full = env.client.get(f"/api/images/{item}/full")
    assert full.status_code == 200 and full.content == src.read_bytes()
    assert full.headers["content-type"] == "image/jpeg"
    # 保存後も同じ ID で配信される。存在しない ID・パス指定は 404
    (env.library / "A").mkdir()
    assert env.act(item, "save", "A")["ok"]
    assert (
        env.client.get(f"/api/images/{item}/full").content
        == (env.library / "A/wide.jpg").read_bytes()
    )
    for bad in ("itm_nope", "..%2F..%2Fetc%2Fpasswd", "A%2Fwide.jpg"):
        assert env.client.get(f"/api/images/{bad}/full").status_code == 404
        assert env.client.get(f"/api/images/{bad}/thumb").status_code == 404


def test_sync_hashes_outside_write_transaction(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """ハッシュ計算中は DB の書き込みロックを持たない（他スレッドの書き込みを待たせない）。"""
    from app.store import inbox as inbox_mod

    make_image(env.temp / "a.png", 1)
    make_image(env.temp / "b.png", 2)
    real = inbox_mod.sha256_file
    probed: list[bool] = []

    def probe(path):  # type: ignore[no-untyped-def]
        with env.container.db.connect() as conn:
            conn.execute("PRAGMA busy_timeout=0")
            try:
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("ROLLBACK")
                probed.append(True)
            except Exception:  # noqa: BLE001
                probed.append(False)
        return real(path)

    monkeypatch.setattr(inbox_mod, "sha256_file", probe)
    assert env.inbox().sync() == (2, 0)
    assert probed == [True, True]


def test_prediction_detail_roundtrip_and_legacy(env: Env) -> None:
    """内訳は保存して復元できる。内訳のない古い行（detail NULL・旧形式の候補 JSON）も読める。"""
    import json

    from app.contracts.types import Neighbor, PredictionDetail
    from app.pipeline.predictions import SqlitePredictionStore

    c = env.container
    store = SqlitePredictionStore(c.db, c.inbox_index)
    det = PredictionDetail(0.9, 0.8, 0.6, 0.5, [("A", 0.9)], [Neighbor("a" * 64, "A/x", 0.8)])
    store.put(
        "new",
        Prediction([Candidate("A/x", "A", 0.5, 0.9, 0.55, "knn")], frozenset(), 1, False, det),
    )
    store.put("old", Prediction([Candidate("A", "A", 0.5)], frozenset(), 1))
    with c.db.transaction() as conn:  # 旧形式：候補に内訳キーなし、detail 列は NULL
        conn.execute(
            "UPDATE predictions SET candidates=?, detail=NULL WHERE item_id='old'",
            (json.dumps([{"path": "A", "target": "A", "score": 0.5}]),),
        )
    got = store.get_many(["new", "old"])
    assert got["new"].detail == det and got["new"].candidates[0].score2 == 0.55
    assert got["old"].detail is None and got["old"].candidates[0].score1 is None


def test_library_thumb_by_sha(env: Env) -> None:
    from app.store.fsops import sha256_file

    src = make_image(env.library / "A" / "x.png", seed=5)
    env.lib_store().scan(hash_missing=True)
    sha = sha256_file(src)
    r = env.client.get(f"/api/library/images/{sha}/thumb")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert env.client.get(f"/api/library/images/{'0' * 64}/thumb").status_code == 404
    assert env.client.get("/api/library/images/not-a-sha/thumb").status_code in (400, 422)


def test_list_1000_items_with_detail_is_fast(env: Env) -> None:
    """内訳（候補3件・似ている学習画像5枚）つきの 1,000 件でも一覧は 300 ミリ秒以内。"""
    from app.contracts.types import Neighbor, PredictionDetail
    from app.pipeline.predictions import SqlitePredictionStore

    for i in range(1000):
        make_image(env.temp / f"img{i:04d}.png", i, size=(8, 8))
    env.client.post("/api/inbox/rescan")
    store = SqlitePredictionStore(env.container.db, env.container.inbox_index)
    det = PredictionDetail(
        0.9, 0.8, 0.6, 0.5, [("A", 0.9), ("B", 0.8)], [Neighbor("a" * 64, "A/x", 0.8)] * 5
    )
    cands = [Candidate(f"A/{k}", "A", 0.3, 0.9, 0.33, "knn") for k in range(3)]
    for it in env.client.get("/api/inbox", params={"page_size": 1000}).json()["items"]:
        store.put(it["id"], Prediction(cands, frozenset({"mixed"}), 1, False, det))
    best = min(_timed(env) for _ in range(3))
    print(f"inbox list 1000 items with detail: {best * 1000:.0f} ms")
    assert best < 0.3
