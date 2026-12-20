"""分類ヘッドの共通インターフェース（torch 不要。重みは乱数で手作りする）。"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pytest

from app.contracts.errors import AppError
from app.contracts.types import FeatureSignature, ImageFeatures, ModelBundle
from app.fakes.settings import FakeSettings
from app.ml.heads import (
    FEATURES_GLOBAL_TILES,
    HeadInput,
    MlpImageHead,
    combine_rows,
    detect_mixed,
)
from app.ml.mlp_head import MlpHead, mlp_config
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import ARTIFACT_FILE, ClassifierArtifact

D, K = 8, 4


def make_mlp(seed: int = 0) -> MlpHead:
    r = np.random.default_rng(seed)
    f = np.float32
    return MlpHead(
        mean=r.normal(size=D).astype(f),
        std=(1 + r.random(D)).astype(f),
        w1=r.normal(size=(D, 16)).astype(f),
        b1=r.normal(size=16).astype(f),
        w2=r.normal(size=(16, K)).astype(f),
        b2=r.normal(size=K).astype(f),
    )


def unit(r: np.random.Generator, n: int) -> np.ndarray:
    v = r.normal(size=(n, D)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.mark.parametrize("with_tiles", [True, False])
def test_head_matches_legacy_computation(with_tiles: bool) -> None:
    """移行前の計算（行ごとの proba → 混ぜる）と、画像ごとに別々に呼んだ結果・まとめて呼んだ結果が一致する。"""
    r = np.random.default_rng(1)
    mlp = make_mlp()
    inputs = [HeadInput(unit(r, 1)[0], unit(r, n)) for n in (0, 1, 3)]
    outs = MlpImageHead(mlp).predict_images(inputs, 0.5, with_tiles)
    for x, o in zip(inputs, outs, strict=True):
        p = mlp.proba(x.rows())
        want = combine_rows(p, 0.5) if with_tiles else p[0]
        assert np.allclose(o.image_proba, want, atol=1e-7)
        assert (o.view_proba is None) == (len(p) == 1)  # ビュー別はタイルがあるときだけ
        single = MlpImageHead(mlp).predict_images([x], 0.5, with_tiles)[0]
        assert np.allclose(single.image_proba, o.image_proba, atol=1e-6)
    assert MlpImageHead(mlp).predict_images([], 0.5, True) == []


def test_detect_mixed_definition() -> None:
    a, b = [0.9, 0.1], [0.1, 0.9]
    assert detect_mixed(None, 0.7) is None  # ビュー別の確率がないヘッドは判定しない
    assert detect_mixed(np.array([a]), 0.7) is None  # タイル 1 枚
    assert detect_mixed(np.array([a, a]), 0.7) is None  # 同じ分類対象
    assert detect_mixed(np.array([a, b]), 0.7) == [0, 1]
    assert detect_mixed(np.array([a, [0.4, 0.6]]), 0.7) is None  # 確信のないタイルは数えない


def mlp_artifact(**over: object) -> ClassifierArtifact:
    r = np.random.default_rng(2)
    kw: dict[str, object] = {
        "targets": ["A", "B"],
        "stage1": None,
        "stage2": {},
        "ref": unit(r, 6).astype(np.float16),
        "second_stage": True,
        "train_with_tiles": True,
        "c_value": 0.0,
        "head": "mlp",
        "mlp": make_mlp(),
        "classes": ["A", "A/x", "B", "B/y"],
        "class_target": [0, 0, 1, 1],
        "head_config": mlp_config(),
        "feature_format": FEATURES_GLOBAL_TILES,
    }
    kw.update(over)
    return ClassifierArtifact(**kw)  # type: ignore[arg-type]


def predict_with(tmp_path: Path, art: ClassifierArtifact) -> object:
    d = tmp_path / "art"
    d.mkdir()
    joblib.dump(art, d / ARTIFACT_FILE)
    bundle = ModelBundle(1, d, {}, {"tau1": 0.0, "tau2": 0.0}, FeatureSignature("m", 1), D, 6, datetime.now(UTC))
    r = np.random.default_rng(3)
    f = ImageFeatures(unit(r, 1)[0], unit(r, 2))
    return SklearnPredictor(FakeSettings(tmp_path)).predict(f, bundle, 3)


def test_artifact_without_new_fields_is_read_like_before(tmp_path: Path) -> None:
    """ヘッド設定・特徴形式の項目がない版（今までの版）は、項目ありの版と同じ結果になる。"""
    new = predict_with(tmp_path, mlp_artifact())
    old = mlp_artifact()
    for name in ("head_config", "feature_format"):
        old.__dict__.pop(name)
    (tmp_path / "art").rename(tmp_path / "art_new")
    got = predict_with(tmp_path, old)
    assert got.candidates == new.candidates and got.flags == new.flags  # type: ignore[attr-defined]


def test_feature_mismatch_and_unknown_head_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(AppError) as e1:
        predict_with(tmp_path, mlp_artifact(feature_format="global+patches"))
    assert e1.value.code == "MODEL_NOT_READY"
    (tmp_path / "art").rename(tmp_path / "art1")
    with pytest.raises(AppError) as e2:
        predict_with(tmp_path, mlp_artifact(head="tile_attention"))
    assert e2.value.code == "MODEL_NOT_READY"
