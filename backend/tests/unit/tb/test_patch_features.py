"""パッチ格子つきの特徴（Issue #21）：プーリングの規則、キャッシュの分離・メモリマップでの読み込み・掃除。
学習方法ごとの構成の切り替え（need）と、タイルの座標（ADR-013）。torch 不要。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.contracts.types import FeatureNeed, ImageRef
from app.fakes.settings import FakeSettings
from app.ml.features import CachedFeatureStore, patches_path, pool_grid, prune
from app.ml.preprocess import normalized_boxes
from app.pipeline.fake_extractor import FAKE_MODEL_ID, ColorExtractor
from app.store.db import Database


def _position_grid(h: int, w: int) -> np.ndarray:
    """セル (y, x) の値が [y, x] の格子。平均を取ると区間の中心が出る。"""
    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij"
    )
    return np.stack([ys, xs], axis=-1)


@pytest.mark.parametrize(
    ("h", "w", "size", "want"),
    [
        (38, 19, 16, (16, 16)),
        (14, 23, 16, (14, 16)),
        (5, 3, 16, (5, 3)),
        (48, 48, 8, (8, 8)),
        (19, 38, 0, (19, 38)),
    ],
)
def test_pool_grid_never_upsamples_and_keeps_row_major_order(
    h: int, w: int, size: int, want: tuple[int, int]
) -> None:
    g = _position_grid(h, w)
    out = pool_grid(g, size)
    assert out.shape[:2] == want
    # 各軸で単調に増える（縦横を取り違えず、行優先の並びが保たれる）。端のセルは元の端を含む
    assert np.all(np.diff(out[:, 0, 0]) > 0) or want[0] == 1
    assert np.all(np.diff(out[0, :, 1]) > 0) or want[1] == 1
    cy, cx = h / want[0], w / want[1]  # 1 セルが覆う元の行数・列数
    assert (
        out[0, 0, 0] < cy
        and out[0, 0, 1] < cx
        and out[-1, -1, 0] > h - 1 - cy
        and out[-1, -1, 1] > w - 1 - cx
    )
    if want == (h, w):
        assert np.array_equal(out, g)


def test_pool_grid_matches_torch_adaptive_avg_pool() -> None:
    torch = pytest.importorskip("torch")
    g = np.random.default_rng(0).normal(size=(23, 14, 5)).astype(np.float32)
    want = torch.nn.functional.adaptive_avg_pool2d(
        torch.from_numpy(g).permute(2, 0, 1), (16, 14)
    ).permute(1, 2, 0)
    assert np.allclose(pool_grid(g, 16), want.numpy(), atol=1e-5)


@pytest.mark.parametrize(
    "shape,size,dtype",
    [
        ((48, 48, 768), 16, np.float32),
        ((38, 19, 768), 16, np.float32),
        ((14, 23, 384), 16, np.float16),
        ((25, 14, 7), 16, np.float64),
        ((48, 48, 64), 8, np.float16),
        ((3, 5, 4), 1, np.float32),
        ((4, 6, 5), 8, np.float16),
        ((14, 23, 5), 0, np.float64),
    ],
)
def test_pool_grid_matches_reference_loop(shape, size, dtype) -> None:
    grid = np.random.default_rng(66).normal(size=shape).astype(dtype)
    for source in (grid, grid[::-1, ::-1, ::-1]):
        h, w, dim = source.shape
        oh, ow = (min(h, size), min(w, size)) if size else (h, w)
        if (oh, ow) == (h, w):
            assert pool_grid(source, size) is source
            continue
        expected = np.empty((oh, ow, dim), dtype=np.float32)
        values = source.astype(np.float32)
        for i in range(oh):
            rows = values[i * h // oh : -(-(i + 1) * h // oh)].mean(axis=0)
            for j in range(ow):
                expected[i, j] = rows[j * w // ow : -(-(j + 1) * w // ow)].mean(axis=0)
        actual = pool_grid(source, size)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(actual.astype(np.float16), expected.astype(np.float16))


def _store(tmp_path: Path, patch_grid: int | None, ex: ColorExtractor) -> CachedFeatureStore:
    s = FakeSettings(tmp_path)
    s.model_id = FAKE_MODEL_ID
    db = Database(s.data_dir / "dino.sqlite3")
    db.migrate()
    return CachedFeatureStore(s, db, extractor=ex, workers=1, patch_grid=patch_grid)


def test_patch_cache_is_separate_memory_mapped_and_whole_image_only(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    rng = np.random.default_rng(1)
    refs = []
    for name, size in [
        ("wide", (1000, 500)),
        ("small", (100, 60)),
    ]:  # 小さい画像は短辺 224 まで拡大される
        Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(
            lib / f"{name}.png"
        )
        refs.append(ImageRef(name, lib / f"{name}.png"))
    ex = ColorExtractor()
    base = _store(tmp_path, None, ex)
    patched = _store(tmp_path, 16, ex)
    assert ":patch=" not in base.signature().params  # 既定の構成の署名は変えない
    assert patched.signature().params.endswith(":patch=16:f16")
    assert patched._rel_path("x") != base._rel_path("x")

    plain = base.get_or_compute(refs).features
    feats = patched.get_or_compute(refs).features
    assert set(feats) == {"wide", "small"}
    for sha, f in feats.items():
        assert len(f.tile_vecs) == 0  # タイルを作らない
        assert np.allclose(f.global_vec, plain[sha].global_vec)  # 全体の特徴は既定の構成と同じ
        assert (
            isinstance(f.patches, np.memmap) and f.patches.dtype == np.float16
        )  # 保存したファイルを読む
        assert f.cls_vec is not None and f.cls_vec.shape == f.global_vec.shape
    assert len(plain["wide"].tile_vecs) > 0  # 既定の構成ならタイルがある大きさ
    # 768×384 → 格子 24×48 → 16×16。100×60 → 368×224 → 14×23 → 14×16（短い軸は拡大しない）
    assert feats["wide"].patches.shape[:2] == (16, 16)
    assert feats["small"].patches.shape[:2] == (14, 16)
    assert patched.stored_bytes("wide") > base.stored_bytes("wide") > 0

    calls = ex.embed_calls
    again = _store(tmp_path, 16, ex).get_or_compute(refs).features  # 2回目はキャッシュから読む
    assert ex.embed_calls == calls
    assert np.array_equal(np.asarray(again["wide"].patches), np.asarray(feats["wide"].patches))
    assert _store(tmp_path, 8, ex).signature() != patched.signature()  # 格子ごとに別のキャッシュ

    # パッチのファイルが消えたら未計算として計算し直す
    npz = patched._lookup("wide")
    assert npz is not None
    patches_path(npz).unlink()
    assert not patched.has("wide")


def test_prune_keeps_current_patch_files_and_removes_stale(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    lib.mkdir()
    Image.new("RGB", (300, 300), (200, 10, 10)).save(lib / "a.png")
    store = _store(tmp_path, 16, ColorExtractor())
    store.get_or_compute([ImageRef("a", lib / "a.png")])
    npz = store._lookup("a")
    assert npz is not None and patches_path(npz).is_file()
    data_dir = store._settings.data_dir
    prune(store._db, data_dir, FAKE_MODEL_ID)
    assert npz.is_file() and patches_path(npz).is_file()  # 使用中のモデルのパッチは消さない
    removed = prune(store._db, data_dir, "other-model")
    assert not npz.exists() and not patches_path(npz).exists() and removed["files"] == 2


def _lib(tmp_path: Path) -> list[ImageRef]:
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    rng = np.random.default_rng(2)
    refs = []
    for name, size in [("wide", (1000, 500)), ("tall", (480, 900)), ("small", (100, 60))]:
        p = lib / f"{name}.png"
        Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(p)
        refs.append(ImageRef(name.ljust(64, "0"), p))
    return refs


def test_view_patch_cache_has_distinct_signature_and_preserves_layout(tmp_path: Path) -> None:
    store = _store(tmp_path, None, ColorExtractor())
    refs = _lib(tmp_path)
    need = FeatureNeed(patch_grid=8, tile_boxes=True, view_patches=True)
    assert store.signature(need).params.endswith(":patch=8:f16:views-v1")
    assert store.signature(need) != store.signature(FeatureNeed(patch_grid=8))
    first = store.get_or_compute(refs, need=need)
    assert not first.failures
    for ref in refs:
        value = first.features[ref.sha256]
        assert value.view_patches is not None and value.tile_boxes is not None
        assert len(value.view_patches) == len(value.tile_vecs) + 1
        assert len(value.tile_boxes) == len(value.tile_vecs)
        assert all(isinstance(patch, np.memmap) for patch in value.view_patches)
    calls = store._shared.injected.embedded_images
    second = store.get_or_compute(refs, need=need)
    assert not second.failures and store._shared.injected.embedded_images == calls
    sub = store._for(need)
    assert sub.stored_bytes(refs[0].sha256) > 0
    npz = sub._lookup(refs[0].sha256)
    assert npz is not None and patches_path(npz).is_file()
    prune(store._db, store._settings.data_dir, FAKE_MODEL_ID)
    assert npz.is_file() and patches_path(npz).is_file()
    removed = prune(store._db, store._settings.data_dir, "other-model")
    assert not npz.exists() and not patches_path(npz).exists() and removed["files"] == 2 * len(refs)
    with pytest.raises(ValueError):
        CachedFeatureStore(
            store._settings,
            store._db,
            extractor=ColorExtractor(),
            patch_grid=None,
            view_patches=True,
        )


def test_default_store_keeps_signature_and_routes_patch_need_to_separate_cache(
    tmp_path: Path,
) -> None:
    """既定の構成（学習方法 mlp）は署名・キャッシュを変えず、パッチを書かない。need でパッチ格子を指定すると、
    抽出器を共有した別の構成（署名・キャッシュも別）で取る（ADR-013）。"""
    ex = ColorExtractor()
    store = _store(tmp_path, None, ex)
    refs = _lib(tmp_path)
    s = store._settings
    assert store.signature().params == f"{s.long_side}:{s.tile_overlap}:{s.min_short_side}"
    assert (
        store.signature(FeatureNeed()) == store.signature() and store.signature().patch_grid is None
    )

    base = store.get_or_compute(refs)
    assert not list((s.data_dir / "features").rglob("*.patches.npy"))  # 既定ではパッチを保存しない
    assert all(f.patches is None and f.cls_vec is None for f in base.features.values())
    # 画像の大きさを保存し、タイルの座標を付ける（preprocess と同じ格子）
    for ref in refs:
        f = base.features[ref.sha256]
        w, h = Image.open(ref.abs_path).size
        assert f.tile_boxes is not None
        assert np.allclose(f.tile_boxes, normalized_boxes(w, h, s.tile_overlap, s.min_short_side))

    need = FeatureNeed(patch_grid=8)
    sig = store.signature(need)
    assert sig.params.endswith(":patch=8:f16") and sig.patch_grid == 8 and sig != store.signature()
    assert not any(store.has(r.sha256, need) for r in refs) and all(
        store.has(r.sha256) for r in refs
    )
    calls = ex.embedded_images
    res = store.get_or_compute(refs, need=need)
    assert ex.embedded_images - calls == len(refs)  # 全体ビューだけを、同じ抽出器で抽出する
    for ref in refs:
        f = res.features[ref.sha256]
        assert f.patches is not None and f.cls_vec is not None and len(f.tile_vecs) == 0
        assert max(f.patches.shape[:2]) <= 8
        assert np.allclose(f.global_vec, base.features[ref.sha256].global_vec, atol=1e-6)
    assert len(list((s.data_dir / "features").rglob("*.patches.npy"))) == len(refs)
    # 2 回目はどちらの構成も計算しない
    calls = ex.embedded_images
    store.get_or_compute(refs)
    store.get_or_compute(refs, need=need)
    assert ex.embedded_images == calls


def test_old_cache_without_image_size_gets_boxes_from_header_without_reextracting(
    tmp_path: Path,
) -> None:
    """座標が要る学習方法（view_mvt_xy）では、大きさのない古いキャッシュにヘッダーから座標を補い、npz に書き足す。"""
    ex = ColorExtractor()
    store = _store(tmp_path, None, ex)
    refs = _lib(tmp_path)
    store.get_or_compute(refs)
    for ref in refs:  # 古い版のキャッシュ（image_size なし）に戻す
        path = store._lookup(ref.sha256)
        assert path is not None
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "image_size"}
        np.savez(path, **arrays)
    old = store.get_or_compute(refs)
    assert all(
        f.tile_boxes is None for f in old.features.values()
    )  # 要らなければヘッダーを読まない
    calls = ex.embedded_images
    res = store.get_or_compute(refs, need=FeatureNeed(tile_boxes=True))
    assert ex.embedded_images == calls and not res.failures
    assert all(
        f.tile_boxes is not None and len(f.tile_boxes) == len(f.tile_vecs)
        for f in res.features.values()
    )
    assert all(
        f.tile_boxes is not None for f in store.get_or_compute(refs).features.values()
    )  # 書き足した
    # 画像が消えていて大きさを読めなければ、その画像は失敗に数える（他の画像は残る）
    for ref in refs:
        path = store._lookup(ref.sha256)
        assert path is not None
        with np.load(path) as z:
            arrays = {k: z[k] for k in z.files if k != "image_size"}
        np.savez(path, **arrays)
    refs[0].abs_path.unlink()
    res = store.get_or_compute(refs, need=FeatureNeed(tile_boxes=True))
    assert set(res.failures) == {refs[0].sha256} and len(res.features) == len(refs) - 1
