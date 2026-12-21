"""タイル統合ヘッド（view_heads.py、Issue #20）。torch が必要（依存グループ ml のない CI では飛ばす）。CPU で動かす。"""

from __future__ import annotations

import pickle
import sys
from dataclasses import replace
from pathlib import Path
from typing import get_args

import numpy as np
import pytest
from PIL import Image

from app.contracts.api_models import HeadKind, TrainMetrics
from app.contracts.errors import AppError
from app.fakes.settings import FakeSettings
from app.ml import view_heads as vh
from app.ml.heads import HeadInput
from app.ml.predictor import SklearnPredictor
from app.ml.preprocess import tile_boxes
from app.ml.trainer import HEADS, SklearnTrainer

from .test_tc import LAYOUT, SIG, fresh, make_data

torch = pytest.importorskip("torch")

D, K = 12, 5


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def _model(kind: str) -> tuple[object, vh.ViewHeadWeights]:
    """乱数初期化の torch モデルと、同じ重みの numpy 版。標準化の統計も乱数。"""
    pool, coords = vh.VIEW_KINDS[kind]
    torch.manual_seed(0)
    model = vh._net(torch, pool, coords, D, K).eval()
    r = np.random.default_rng(1)
    mean = torch.from_numpy(r.normal(size=D).astype(np.float32))
    std = torch.from_numpy((1 + r.random(D)).astype(np.float32))
    return (model, mean, std), vh.to_weights(model, pool, coords, mean, std)


def _inputs(r: np.random.Generator, counts: tuple[int, ...]) -> list[HeadInput]:
    out = []
    for t in counts:
        boxes = r.random((t, 4)).astype(np.float32)
        out.append(HeadInput(r.normal(size=D).astype(np.float32), r.normal(size=(t, D)).astype(np.float32), boxes))
    return out


def test_recorded_kinds_match_trainer() -> None:
    assert set(get_args(HeadKind)) == set(HEADS)


@pytest.mark.parametrize("kind", list(vh.VIEW_KINDS))
def test_numpy_forward_matches_torch_with_padding(kind: str) -> None:
    """可変長（タイル 0・4・6・8 枚）を埋め草で揃えた torch の順伝播と、numpy の順伝播が一致する。"""
    (model, mean, std), w = _model(kind)
    r = np.random.default_rng(2)
    inputs = _inputs(r, (0, 4, 6, 8))
    x, mask, boxes = vh.pad_views(inputs, True, w.coords)
    xt = (torch.from_numpy(x) - mean) / std
    with torch.no_grad():
        logits = model(xt, torch.from_numpy(mask), torch.from_numpy(boxes) if boxes is not None else None)  # type: ignore[operator]
    want = torch.softmax(logits.double(), dim=1).numpy()
    assert np.allclose(w.image_proba(x, mask, boxes), want, atol=1e-5)


@pytest.mark.parametrize("kind", list(vh.VIEW_KINDS))
def test_from_weights_restores_the_trained_module(kind: str) -> None:
    """numpy の重みから組み直した `_net` は、元のモジュールと同じパラメータを持つ（to_weights の逆）。"""
    (model, _, _), w = _model(kind)
    got, want = vh.from_weights(torch, w).state_dict(), model.state_dict()  # type: ignore[attr-defined]
    assert got.keys() == want.keys()
    assert all(torch.equal(got[k], want[k]) for k in want)


MVT_KINDS = [k for k, (pool, _) in vh.VIEW_KINDS.items() if pool == "mvt"]


def _torch_matches_numpy(kind: str, device: str, atol: float) -> None:
    _, w = _model(kind)
    inputs = _inputs(np.random.default_rng(5), (0, 4, 6, 8, 2))
    got = np.stack([o.image_proba for o in vh.ViewImageHead(kind, w, device).predict_images(inputs, 0.5, True)])
    assert w._torch is not None and w._torch.device == device and not w._torch.model.training
    x, mask, boxes = vh.pad_views(inputs, True, w.coords)
    assert np.allclose(got, w.image_proba(x, mask, boxes), atol=atol)


@pytest.mark.parametrize("kind", MVT_KINDS)
def test_mvt_inference_uses_torch_and_matches_numpy(kind: str) -> None:
    """mvt の推論は重みから組み直した torch のモジュールで行い、numpy の順伝播と一致する。組み直したモジュールは保存しない。"""
    _torch_matches_numpy(kind, "cpu", 1e-5)
    _, w = _model(kind)
    head = vh.ViewImageHead(kind, w)
    inputs = _inputs(np.random.default_rng(6), (3, 0))
    before = [o.image_proba for o in head.predict_images(inputs, 0.5, True)]
    assert w._torch is not None and w._torch.device == "cpu"  # CUDA がなければ CPU（_cpu で CUDA を隠している）
    blob = pickle.dumps(w)
    assert b"torch" not in blob
    loaded = pickle.loads(blob)
    assert loaded._torch is None
    after = [o.image_proba for o in vh.ViewImageHead(kind, loaded).predict_images(inputs, 0.5, True)]
    assert all(np.allclose(a, b, atol=1e-6) for a, b in zip(before, after, strict=True))


@pytest.mark.gpu
@pytest.mark.parametrize("kind", MVT_KINDS)
def test_mvt_inference_on_cuda_matches_numpy(kind: str) -> None:
    _torch_matches_numpy(kind, "cuda", 1e-4)


def test_mvt_without_torch_is_model_not_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch を import できなければ mvt は MODEL_NOT_READY（numpy に切り替えない）。mean・attn は numpy のまま動く。"""
    inputs = _inputs(np.random.default_rng(7), (2,))
    heads = {kind: vh.ViewImageHead(kind, _model(kind)[1]) for kind in vh.VIEW_KINDS}  # 重みは torch があるうちに作る
    monkeypatch.setitem(sys.modules, "torch", None)  # import torch が ImportError になる
    for kind, (pool, _) in vh.VIEW_KINDS.items():
        head = heads[kind]
        if pool == "mvt":
            with pytest.raises(AppError) as e:
                head.predict_images(inputs, 0.5, True)
            assert e.value.code == "MODEL_NOT_READY"
        else:
            assert head.predict_images(inputs, 0.5, True)[0].image_proba.shape == (K,)


@pytest.mark.parametrize("kind", list(vh.VIEW_KINDS))
def test_padding_and_batching_do_not_change_prediction(kind: str) -> None:
    """埋め草の中身や、まとめて予測する相手が変わっても、画像ごとの確率は変わらない。タイルなしは全体だけで決まる。"""
    _, w = _model(kind)
    head = vh.ViewImageHead(kind, w)
    r = np.random.default_rng(3)
    inputs = _inputs(r, (0, 4, 8, 6))
    batch = head.predict_images(inputs, 0.5, True)
    for x, o in zip(inputs, batch, strict=True):
        single = head.predict_images([x], 0.5, True)[0]
        assert np.allclose(single.image_proba, o.image_proba, atol=1e-6)
        assert o.view_proba is None  # ビュー別の確率を出さない（混在の疑いを判定しない）
    x, mask, boxes = vh.pad_views(inputs, True, w.coords)
    noisy = np.where(mask[..., None], x, r.normal(size=x.shape).astype(np.float32) * 50)
    assert np.allclose(w.image_proba(noisy, mask, boxes), w.image_proba(x, mask, boxes), atol=1e-6)
    # with_tiles が偽なら、タイルを持つ画像もタイルなしの画像と同じ（全体ビューだけ）
    no_tiles = head.predict_images(inputs, 0.5, False)
    alone = head.predict_images([HeadInput(x.global_vec, np.zeros((0, D), np.float32)) for x in inputs], 0.5, True)
    for a, b in zip(no_tiles, alone, strict=True):
        assert np.allclose(a.image_proba, b.image_proba, atol=1e-6)


def test_coordinate_head_requires_boxes_and_matches_preprocess_grid(tmp_path: Path) -> None:
    _, w = _model("view_mvt_xy")
    head = vh.ViewImageHead("view_mvt_xy", w)
    assert head.feature_format == vh.FEATURES_GLOBAL_TILES_BOXES
    r = np.random.default_rng(4)
    with pytest.raises(AppError) as e:
        head.predict_images([HeadInput(r.normal(size=D), r.normal(size=(4, D)))], 0.5, True)
    assert e.value.code == "MODEL_NOT_READY"
    # 横長の画像。preprocess.tile_boxes と同じ枚数・順序で、[0, 1] に正規化される
    p = tmp_path / "wide.png"
    Image.new("RGB", (900, 400)).save(p)
    boxes = vh.normalized_tile_boxes(p, 0.25, 64)
    want = np.asarray(tile_boxes(900, 400, 0.25, 64), np.float32) / [900, 400, 900, 400]
    assert boxes.shape == (len(want), 4) and np.allclose(boxes, want)
    assert boxes.min() >= 0 and boxes.max() <= 1


@pytest.fixture
def small_training(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vh, "EPOCHS", 30)
    monkeypatch.setattr(vh, "MIN_STEPS", 30)


@pytest.mark.parametrize("kind", ["view_attn", "view_mvt"])
def test_fit_save_predict_round_trip(kind: str, tmp_path: Path, small_training: None) -> None:
    """学習 → 成果物 → SklearnPredictor。分類でき、混在の疑いは出ず、設定と更新回数が残る。"""
    settings = FakeSettings(tmp_path)
    settings.head = kind
    settings.train_with_tiles = True
    samples, feats, fs = make_data(LAYOUT)
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    m = TrainMetrics.model_validate(bundle.metrics)
    assert m.head == kind and m.train_with_tiles is True and m.accuracy > 0.8
    import joblib

    art = joblib.load(bundle.artifact_dir / "model.joblib")
    assert art.head == kind and art.view is not None and art.mlp is None
    assert art.head_config["pool"] == vh.VIEW_KINDS[kind][0]
    assert art.head_config["train_steps"] == vh.train_steps(len(art.ref))
    pred = SklearnPredictor(settings)
    hits = 0
    for dest in ("A", "A/x", "B", "C/y"):
        p = pred.predict(fresh(fs, dest), bundle, 3)
        hits += int(p.candidates[0].path == dest)
        assert "mixed" not in p.flags and p.detail is not None and p.detail.tile_targets == []
    assert hits >= 3



def test_coordinate_head_trains_with_real_tile_layout(tmp_path: Path, small_training: None) -> None:
    """座標つきのヘッドは画像の大きさから座標を作って学習する。特徴のタイル枚数と格子が合わなければ JOB_FAILED。"""
    import hashlib

    import joblib

    from app.contracts.types import ImageFeatures, ImageRef, TrainingSample

    settings = FakeSettings(tmp_path)
    settings.head, settings.train_with_tiles = "view_mvt_xy", True
    r = np.random.default_rng(5)
    centers = {t: r.normal(size=D).astype(np.float32) for t in ("A", "B", "C")}
    sizes = [(900, 460), (460, 700), (200, 200)]  # 横長 8 枚・縦長 6 枚・小さいのでタイルなし
    samples, feats = [], {}
    for t, c in centers.items():
        for i in range(9):
            w, h = sizes[i % 3]
            p = tmp_path / "lib" / t / f"{i}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (w, h)).save(p)
            sha = hashlib.sha256(f"{t}{i}".encode()).hexdigest()
            n_tiles = len(tile_boxes(w, h, settings.tile_overlap, settings.min_short_side))
            feats[sha] = ImageFeatures(c + r.normal(size=D).astype(np.float32) * 0.3,
                                       c + r.normal(size=(n_tiles, D)).astype(np.float32) * 0.3)
            samples.append(TrainingSample(ImageRef(sha, p), t, t))
    assert {len(f.tile_vecs) for f in feats.values()} == {0, 6, 8}
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    art = joblib.load(bundle.artifact_dir / "model.joblib")
    assert art.feature_format == vh.FEATURES_GLOBAL_TILES_BOXES and art.view.coords
    assert TrainMetrics.model_validate(bundle.metrics).accuracy > 0.8
    with pytest.raises(AppError) as e:  # 座標のない特徴では分類しない
        SklearnPredictor(settings).predict(next(iter(feats.values())), bundle, 3)
    assert e.value.code == "MODEL_NOT_READY"
    # 特徴ストアが付ける座標（ImageFeatures.tile_boxes）があれば分類でき、学習画像は正解の分類対象に入る
    hits = 0
    for x in samples:
        f = feats[x.ref.sha256]
        boxes = vh.normalized_tile_boxes(x.ref.abs_path, settings.tile_overlap, settings.min_short_side)
        pred = SklearnPredictor(settings).predict(replace(f, tile_boxes=boxes), bundle, 3)
        hits += int(pred.candidates[0].target == x.target)
    assert hits / len(samples) > 0.8
    first = samples[0].ref.sha256
    feats[first] = ImageFeatures(feats[first].global_vec, np.zeros((3, D), np.float32))
    with pytest.raises(AppError) as e2:
        SklearnTrainer(settings).fit(samples, feats, SIG)
    assert e2.value.code == "JOB_FAILED"
