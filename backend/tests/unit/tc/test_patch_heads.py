"""パッチ特徴のヘッド（patch_heads.py、Issue #21）。torch が必要（依存グループ ml のない CI では飛ばす）。CPU で動かす。"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.contracts.api_models import TrainMetrics
from app.contracts.errors import AppError
from app.contracts.types import ImageFeatures, ImageRef, TrainingSample
from app.fakes.settings import FakeSettings
from app.ml import patch_heads as ph
from app.ml.heads import HeadInput
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import SklearnTrainer

from .test_tc import SIG

torch = pytest.importorskip("torch")

H, K = 12, 4


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _model(kind: str) -> tuple[object, ph.PatchHeadWeights]:
    """乱数初期化の torch モデルと、その重み。標準化の統計も乱数。"""
    pool, layers = ph.PATCH_KINDS[kind]
    torch.manual_seed(0)
    model = ph._net(torch, pool, layers, H, K)
    for p in model.parameters():  # LayerNorm の既定値（1・0）だけだと重みの取り違えが見えないので崩す
        p.data += torch.randn_like(p) * 0.1
    r = np.random.default_rng(1)
    model.cls_mean.copy_(torch.from_numpy(r.normal(size=H).astype(np.float32)))
    model.cls_std.copy_(torch.from_numpy((1 + r.random(H)).astype(np.float32)))
    return model.eval(), ph.to_weights(model, pool, layers, K)


def _inputs(r: np.random.Generator, grids: tuple[tuple[int, int], ...]) -> list[HeadInput]:
    out = []
    for h, w in grids:
        grid = r.normal(size=(h, w, H)).astype(np.float16)
        g = r.normal(size=2 * H).astype(np.float32)
        out.append(HeadInput(g, np.zeros((0, 2 * H), np.float32), patches=[grid.reshape(-1, H)],
                             cls_vec=r.normal(size=H).astype(np.float32)))
    return out


GRIDS = ((16, 16), (14, 16), (3, 5), (1, 1))  # 非正方形・小さい入力・1 セルだけ


@pytest.mark.parametrize("kind", list(ph.PATCH_KINDS))
def test_inference_rebuilds_the_trained_model_in_eval_mode(kind: str) -> None:
    """成果物の重みから組み立て直した torch のモデルが、元のモデル（eval）と同じ確率を出す。Dropout は効かない。"""
    model, w = _model(kind)
    head = ph.PatchImageHead(kind, w)
    inputs = _inputs(np.random.default_rng(2), GRIDS)
    cls, tok, mask = ph.pad_patches(inputs)
    assert tok.shape == (4, 256, H) and mask.sum(axis=1).tolist() == [256, 224, 15, 1]
    with torch.no_grad():
        logits = model(torch.from_numpy(cls), torch.from_numpy(tok).float(), torch.from_numpy(mask))  # type: ignore[operator]
    want = torch.softmax(logits.double(), dim=1).numpy()
    got = np.stack([o.image_proba for o in head.predict_images(inputs, 0.5, False)])
    assert np.allclose(got, want, atol=1e-6)
    assert np.array_equal(got, np.stack([o.image_proba for o in head.predict_images(inputs, 0.5, False)]))
    _, net = head._net()
    assert net.training is False and head._dev == "cpu"  # CUDA がなければ CPU


@pytest.mark.parametrize("kind", list(ph.PATCH_KINDS))
def test_padding_and_batching_do_not_change_prediction(kind: str) -> None:
    _, w = _model(kind)
    head = ph.PatchImageHead(kind, w)
    r = np.random.default_rng(3)
    inputs = _inputs(r, GRIDS)
    batch = head.predict_images(inputs, 0.5, True)
    for x, o in zip(inputs, batch, strict=True):
        assert np.allclose(head.predict_images([x], 0.5, False)[0].image_proba, o.image_proba, atol=1e-6)
        assert o.view_proba is None  # 混在の疑いを判定しない
    cls, tok, mask = ph.pad_patches(inputs)
    noisy = np.where(mask[..., None], tok, r.normal(size=tok.shape).astype(np.float32) * 50)
    assert np.allclose(head.proba(cls, noisy, mask), head.proba(cls, tok, mask), atol=1e-6)
    with pytest.raises(AppError) as e:  # パッチのない入力（既定の特徴ストアの特徴）
        head.predict_images([HeadInput(inputs[0].global_vec, inputs[0].tile_vecs)], 0.5, False)
    assert e.value.code == "MODEL_NOT_READY"


def _patch_data(tmp_path: Path) -> tuple[list[TrainingSample], dict[str, ImageFeatures]]:
    """分類対象の手がかりが、画像ごとに違う位置の 1 セルにだけある。CLS は雑音。パッチはメモリマップで渡す。"""
    r = np.random.default_rng(5)
    centers = {t: r.normal(size=H).astype(np.float32) * 5 for t in ("A", "B", "C")}
    samples, feats = [], {}
    for t, c in centers.items():
        for i in range(14):
            h, w = (4, 4) if i % 2 else (3, 5)
            grid = r.normal(size=(h, w, H)).astype(np.float32)
            grid[r.integers(h), r.integers(w)] += c
            sha = hashlib.sha256(f"{t}{i}".encode()).hexdigest()
            path = tmp_path / f"{sha}.npy"
            np.save(path, grid.astype(np.float16))
            g = r.normal(size=2 * H).astype(np.float32)
            feats[sha] = ImageFeatures(g / np.linalg.norm(g), np.zeros((0, 2 * H), np.float32),
                                       cls_vec=r.normal(size=H).astype(np.float32),
                                       patches=np.load(path, mmap_mode="r"))
            samples.append(TrainingSample(ImageRef(sha, tmp_path / f"{t}{i}.png"), t, t))
    return samples, feats


@pytest.mark.parametrize("kind", ["patch_xattn", "patch_mean"])
def test_fit_round_trip_and_predictor_needs_patches(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """学習 → 成果物。種別・設定・更新回数・パッチ格子が残り、SklearnPredictor はパッチつきの特徴で分類できる。
    パッチのない特徴（既定の構成の特徴）では MODEL_NOT_READY。"""
    monkeypatch.setattr(ph, "EPOCHS", 60)
    monkeypatch.setattr(ph, "MIN_STEPS", 60)
    settings = FakeSettings(tmp_path)
    settings.head, settings.train_with_tiles = kind, False
    samples, feats = _patch_data(tmp_path)
    sig = replace(SIG, params=f"{SIG.params}:patch=8:f16", patch_grid=8)  # パッチつきの構成の署名
    bundle = SklearnTrainer(settings).fit(samples, feats, sig)
    m = TrainMetrics.model_validate(bundle.metrics)
    assert m.head == kind and m.train_with_tiles is False
    art = joblib.load(bundle.artifact_dir / "model.joblib")
    assert art.head == kind and art.patch is not None and art.mlp is None and art.view is None
    assert art.feature_format == ph.FEATURES_GLOBAL_PATCHES
    assert art.head_config["pool"] == ph.PATCH_KINDS[kind][0]
    assert art.head_config["train_steps"] == ph.train_steps(len(art.ref))
    if kind == "patch_xattn":  # 位置の決まらない 1 セルの手がかりを拾える
        assert m.accuracy > 0.8
    assert m.patch_grid == 8  # 分類も同じ格子で抽出する（bundle_need）
    predictor = SklearnPredictor(settings)
    for x in samples[:3]:  # 学習画像はその正解の分類対象に入る
        pred = predictor.predict(feats[x.ref.sha256], bundle, 3)
        if kind == "patch_xattn":
            assert pred.candidates[0].target == x.target
        assert pred.detail is not None and pred.detail.tile_targets == []  # 混在の疑いを判定しない
    f = next(iter(feats.values()))
    with pytest.raises(AppError) as e:
        predictor.predict(ImageFeatures(f.global_vec, f.tile_vecs), bundle, 3)
    assert e.value.code == "MODEL_NOT_READY"


def test_fit_rejects_tiles_and_missing_patches(tmp_path: Path) -> None:
    settings = FakeSettings(tmp_path)
    settings.head, settings.train_with_tiles = "patch_xattn", True
    samples, feats = _patch_data(tmp_path)
    with pytest.raises(AppError) as e:
        SklearnTrainer(settings).fit(samples, feats, SIG)
    assert e.value.code == "JOB_FAILED"
    settings.train_with_tiles = False
    first = samples[0].ref.sha256
    feats[first] = ImageFeatures(feats[first].global_vec, feats[first].tile_vecs)  # 既定の特徴ストアの形
    with pytest.raises(AppError) as e2:
        SklearnTrainer(settings).fit(samples, feats, SIG)
    assert e2.value.code == "JOB_FAILED"


def test_float16_patches_train_the_same_weights_as_float32() -> None:
    """パッチは float16 のまま揃えてデバイスへ送る。float32 にしてから渡した場合と学習結果が一致する。"""
    pytest.importorskip("torch")
    inputs = _inputs(np.random.default_rng(3), GRIDS * 20)  # 80 枚（2 バッチ。先読みが働く）
    wide = [replace(x, patches=[x.patches[0].astype(np.float32)]) for x in inputs]
    assert ph.pad_patches(inputs)[1].dtype == np.float16 and ph.pad_patches(wide)[1].dtype == np.float32
    y = np.arange(len(inputs)) % 3
    a, b = (ph.fit_patch_head("patch_xattn", x, y, 3, epochs=2, device="cpu").weights for x in (inputs, wide))
    assert all(np.array_equal(a.state[k], b.state[k]) for k in a.state)


def test_load_ahead_keeps_batch_order_and_raises_load_errors() -> None:
    inputs = _inputs(np.random.default_rng(4), GRIDS)
    batches = [np.array([2]), np.array([0, 3]), np.array([1])]
    assert [list(b) for b, _, _ in ph._load_ahead(inputs, batches)] == [[2], [0, 3], [1]]
    broken = [*inputs[:3], replace(inputs[3], cls_vec=None)]
    loaded = ph._load_ahead(broken, batches)
    next(loaded)
    with pytest.raises(AppError):
        next(loaded)
