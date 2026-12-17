from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.contracts.types import ImageRef
from app.fakes.settings import FakeSettings
from app.ml.features import PREPROCESS_VERSION, CachedFeatureStore, main, prune
from app.store.db import Database
from tests.unit.tb.conftest import DummyExtractor, make_ref


def _imgs(tmp_path: Path) -> list[ImageRef]:
    rng = np.random.default_rng(0)

    def rnd(w: int, h: int) -> Image.Image:
        return Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))

    return [
        make_ref(tmp_path / "in", "tall.png", rnd(300, 900)),
        make_ref(tmp_path / "in", "wide.png", rnd(900, 300)),
        make_ref(tmp_path / "in", "sq.png", rnd(500, 500)),
        make_ref(tmp_path / "in", "small.png", rnd(100, 100)),
    ]


def test_features_shape_and_determinism(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    refs = _imgs(tmp_path)
    ex = DummyExtractor()
    store = CachedFeatureStore(settings, db, ex)
    res = store.get_or_compute(refs)
    assert not res.failures and set(res.features) == {r.sha256 for r in refs}
    assert res.features["small.png"].tile_vecs.shape == (0, ex.dim)
    assert res.features["sq.png"].tile_vecs.shape[0] == 4
    for f in res.features.values():
        assert f.global_vec.shape == (ex.dim,)
        assert np.allclose(np.linalg.norm(f.global_vec), 1, atol=1e-5)
        assert np.allclose(np.linalg.norm(f.tile_vecs, axis=1), 1, atol=1e-5)
    other = CachedFeatureStore(settings, Database(tmp_path / "other.sqlite3"), DummyExtractor())
    other._db.migrate()
    settings.data_dir = tmp_path / "data2"
    res2 = other.get_or_compute(refs)
    assert np.allclose(res.features["wide.png"].global_vec, res2.features["wide.png"].global_vec)


def test_cache_behaviour(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    refs = _imgs(tmp_path)
    ex = DummyExtractor()
    store = CachedFeatureStore(settings, db, ex)
    store.get_or_compute(refs)
    n = len(ex.calls)
    assert all(store.has(r.sha256) for r in refs)
    seen: list[tuple[int, int, str]] = []
    store.get_or_compute(refs, lambda d, t, p, *_: seen.append((d, t, p)))
    assert len(ex.calls) == n and seen[-1] == (4, 4, "extract")  # 推論なし
    moved = [ImageRef(r.sha256, tmp_path / "elsewhere" / "x.png") for r in refs]  # パスが変わっても同じ
    store.get_or_compute(moved)
    assert len(ex.calls) == n
    settings.model_id = "other/model"  # モデル変更で再計算
    assert not store.has(refs[0].sha256)
    store.get_or_compute(refs)
    assert len(ex.calls) > n
    n2 = len(ex.calls)
    settings.long_side = 512  # 長辺変更でも再計算
    store.get_or_compute(refs)
    assert len(ex.calls) > n2
    assert store.signature().preprocess_version == PREPROCESS_VERSION


def test_preprocess_version_change_recomputes(
    tmp_path: Path, settings: FakeSettings, db: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = _imgs(tmp_path)[:1]
    ex = DummyExtractor()
    store = CachedFeatureStore(settings, db, ex)
    store.get_or_compute(refs)
    n = len(ex.calls)
    monkeypatch.setattr("app.ml.features.PREPROCESS_VERSION", PREPROCESS_VERSION + 1)
    store.get_or_compute(refs)
    assert len(ex.calls) > n


def test_failures_and_oom(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    refs = _imgs(tmp_path)
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"junk")
    refs.append(ImageRef("bad", bad))
    ex = DummyExtractor(oom_above=2)  # バッチ 2 以下なら通る
    res = CachedFeatureStore(settings, db, ex).get_or_compute(refs)
    assert set(res.failures) == {"bad"} and len(res.features) == 4
    settings.model_id = "oom/model"  # キャッシュを避ける
    ex1 = DummyExtractor(oom_above=0)  # バッチ1でも失敗 → 全画像が failures、止まらない
    res = CachedFeatureStore(settings, db, ex1).get_or_compute(_imgs(tmp_path)[3:])
    assert len(res.failures) == 1 and "VRAM" in next(iter(res.failures.values()))


def test_atomic_write_and_prune(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    refs = _imgs(tmp_path)[:2]
    store = CachedFeatureStore(settings, db, DummyExtractor())
    store.get_or_compute(refs)
    files = list((settings.data_dir / "features").rglob("*.npz"))
    assert len(files) == 2 and not list((settings.data_dir / "features").rglob("*.tmp"))
    files[0].write_bytes(b"corrupt")  # 壊れたキャッシュは再計算される
    res = store.get_or_compute(refs)
    assert len(res.features) == 2
    (settings.data_dir / "features" / "x.tmp").write_bytes(b"")
    settings.model_id = "new/model"
    store.get_or_compute(refs[:1])
    res_prune = prune(db, settings.data_dir, "new/model")
    assert {k: res_prune[k] for k in ("rows", "files", "tmp")} == {"rows": 2, "files": 2, "tmp": 1}
    assert res_prune["bytes"] > 0
    assert main(["prune", "--data-dir", str(settings.data_dir), "--model-id", "new/model"]) == 0
    assert store.has(refs[0].sha256)


def test_nonfinite_features_fail_and_are_not_cached(
    tmp_path: Path, settings: FakeSettings, db: Database
) -> None:
    class NanExtractor(DummyExtractor):
        def embed(self, batch: np.ndarray) -> np.ndarray:
            out = super().embed(batch)
            out[batch.reshape(len(batch), -1).mean(axis=1) > 0.9] = np.nan  # 白い画像・タイル
            return out

    refs = _imgs(tmp_path)
    refs.append(make_ref(tmp_path / "in", "white.png", Image.new("RGB", (600, 600), "white")))
    store = CachedFeatureStore(settings, db, NanExtractor())
    res = store.get_or_compute(refs)
    assert set(res.failures) == {"white.png"} and "NaN" in res.failures["white.png"]
    assert len(res.features) == 4 and not store.has("white.png")


def test_progress_breakdown_counts_cached_computed_failed(
    tmp_path: Path, settings: FakeSettings, db: Database
) -> None:
    """キャッシュ済みを先に数えて todo を確定し、done = 計算 + キャッシュ済み + 失敗 で終える。重複は元と一緒に数える。"""
    from app.contracts.types import ProgressDetail

    refs = _imgs(tmp_path)
    store = CachedFeatureStore(settings, db, DummyExtractor())
    store.get_or_compute(refs[:2])  # 2枚はキャッシュ済み
    broken = tmp_path / "in" / "broken.png"
    broken.write_bytes(b"not an image")
    dup = ImageRef(refs[2].sha256, tmp_path / "in" / "copy.png")  # 未計算の画像の重複
    batch = [*refs, dup, ImageRef("broken", broken)]
    events: list[tuple[int, int, str, ProgressDetail]] = []
    store.get_or_compute(batch, lambda *a: events.append(a))

    first_known = next(i for i, e in enumerate(events) if e[3].todo is not None)
    assert all(e[3].computed == 0 for e in events[: first_known + 1])  # 計算の前に todo が出る
    assert events[first_known][3].todo == 4  # 未計算 2 枚 + 重複 1 枚 + 壊れた画像 1 枚
    done, total, phase, last = events[-1]
    assert phase == "extract" and done == total == 6
    assert (last.cached, last.computed, last.failed) == (2, 3, 1)
    assert [e[0] for e in events] == sorted(e[0] for e in events)


def test_parallel_preprocess_matches_serial(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    """前処理をスレッドで並べても、特徴・失敗・進捗の列は1本のときと同じ。壊れた画像は同じチャンクの他を巻き込まない。"""
    refs = _imgs(tmp_path)
    broken = tmp_path / "in" / "broken.png"
    broken.write_bytes(b"not an image")
    refs.insert(1, ImageRef("broken", broken))
    settings.batch_size = 2  # 3チャンクに分け、先読みを通す
    runs = []
    for workers in (1, 4):
        settings.model_id = f"dummy/w{workers}"  # キャッシュを分ける
        events: list[tuple[object, ...]] = []
        store = CachedFeatureStore(settings, db, DummyExtractor(), workers=workers)
        runs.append((store.get_or_compute(refs, lambda *a, ev=events: ev.append(a)), events))
    (serial, ev1), (parallel, ev4) = runs
    assert set(parallel.failures) == {"broken"} and len(parallel.features) == 4
    assert parallel.failures == serial.failures
    for sha, f in serial.features.items():
        assert np.array_equal(f.global_vec, parallel.features[sha].global_vec)
        assert np.array_equal(f.tile_vecs, parallel.features[sha].tile_vecs)
    assert ev1 == ev4


def test_cancel_stops_preprocess_threads(tmp_path: Path, settings: FakeSettings, db: Database) -> None:
    """進捗の報告で中止が送出されたら、前処理のスレッドを残さず抜ける。"""
    import threading

    settings.batch_size = 1
    refs = _imgs(tmp_path)

    def cancel_after_first(done: int, total: int, phase: str, detail: object = None) -> None:
        if getattr(detail, "computed", 0) >= 1:
            raise RuntimeError("cancelled")

    store = CachedFeatureStore(settings, db, DummyExtractor(), workers=2)
    with pytest.raises(RuntimeError, match="cancelled"):
        store.get_or_compute(refs, cancel_after_first)
    assert not [t for t in threading.enumerate() if t.name.startswith("preprocess")]
    assert store.has(refs[0].sha256) and not store.has(refs[-1].sha256)
