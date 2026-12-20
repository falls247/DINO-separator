"""MLP ヘッド（head = "mlp"）の学習と予測。torch が必要（依存グループ ml のない CI では飛ばす）。CPU で動かす。"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest

from app.contracts.api_models import TrainMetrics
from app.contracts.errors import AppError
from app.contracts.types import ImageFeatures, ModelBundle
from app.fakes.features import FakeFeatureStore
from app.fakes.settings import FakeSettings
from app.ml import mlp_head, trainer
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import ARTIFACT_FILE, SklearnTrainer

from .test_tc import LAYOUT, SIG, fresh, make_data

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> tuple[FakeSettings, ModelBundle, FakeFeatureStore]:
    """タイルなしの MLP の版を1回だけ学習して使い回す。"""
    mp = pytest.MonkeyPatch()
    mp.setattr(torch.cuda, "is_available", lambda: False)
    try:
        settings = FakeSettings(tmp_path_factory.mktemp("mlp"))
        settings.head = "mlp"
        samples, feats, fs = make_data(LAYOUT)
        bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    finally:
        mp.undo()
    return settings, bundle, fs


def test_mlp_fit_predict(trained) -> None:  # type: ignore[no-untyped-def]
    settings, bundle, fs = trained
    m = TrainMetrics.model_validate(bundle.metrics)
    assert m.head == "mlp" and m.train_with_tiles is False
    assert m.accuracy > 0.9 and m.top3_accuracy >= m.accuracy
    assert m.n_targets == 3 and m.n_destinations == 5
    assert {s.target: s.method for s in m.stage2} == {"A": "mlp", "B": "none", "C": "mlp"}
    assert ("FEW_IMAGES", "C/z") in {(w.code, w.path) for w in m.warnings}
    art = joblib.load(bundle.artifact_dir / ARTIFACT_FILE)
    assert art.view is None and art.head_config["train_steps"] > 0  # 更新回数（タイル統合ヘッドとの比較用）
    pred = SklearnPredictor(settings)
    for dest in ("A", "A/x", "B", "C/y"):
        p = pred.predict(fresh(fs, dest), bundle, 3)
        top = p.candidates[0]
        assert top.path == dest
        scores = [c.score for c in p.candidates]
        assert scores == sorted(scores, reverse=True)
        # 内訳：score = 分類対象の確率（和）× 振り分け先の条件つき確率
        assert top.score1 is not None and top.score2 is not None and top.score1 >= top.score
        assert top.score == pytest.approx(top.score1 * top.score2, abs=1e-6)
        assert top.stage2_method == ("none" if dest == "B" else "mlp")
        assert p.detail is not None and p.detail.max_prob == pytest.approx(top.score1, abs=1e-6)
    # 予測時に第2段を切ると、候補は分類対象の単位にまとまる
    settings.second_stage = False
    try:
        p = pred.predict(fresh(fs, "A/x"), bundle, 3)
    finally:
        settings.second_stage = True
    assert p.candidates[0].path == "A" and all(c.path == c.target for c in p.candidates)
    assert all(c.score2 is None for c in p.candidates)


def test_numpy_proba_matches_torch() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 16)).astype(np.float32)
    y = rng.integers(0, 4, size=120)
    head = mlp_head.fit_mlp(x, y, 4, epochs=3, seed=0, device="cpu")
    model = mlp_head._build(torch, 16, 4).eval()
    with torch.no_grad():
        model[1].weight.copy_(torch.from_numpy(head.w1.T.copy()))
        model[1].bias.copy_(torch.from_numpy(head.b1))
        model[4].weight.copy_(torch.from_numpy(head.w2.T.copy()))
        model[4].bias.copy_(torch.from_numpy(head.b2))
        z = torch.from_numpy((x - head.mean) / head.std)
        want = torch.softmax(model(z), dim=-1).numpy()
    got = head.proba(x)
    assert got.shape == (120, 4) and np.allclose(got.sum(axis=1), 1.0)
    assert np.allclose(got, want, atol=1e-5)


def test_absent_class_gets_no_probability() -> None:
    """学習データにないクラスへ確率が流れない（重みを 0 にしないと、ラベル平滑化の項で流れる）。"""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    x = (rng.normal(size=(200, 16)) + 3.0 * y[:, None]).astype(np.float32)
    head = mlp_head.fit_mlp(x, y, 3, epochs=mlp_head.effective_epochs(200, 1), seed=0, device="cpu")
    p = head.proba(x)
    assert p[:, 2].mean() < 0.01 and (p.argmax(axis=1) == y).mean() > 0.95


def test_tiles_not_mixed_when_trained_without_tiles(trained) -> None:  # type: ignore[no-untyped-def]
    settings, bundle, fs = trained
    a, b = fresh(fs, "A"), fresh(fs, "B")
    plain = ImageFeatures(a.global_vec, np.zeros((0, a.global_vec.shape[0]), dtype=np.float32))
    with_tiles = ImageFeatures(a.global_vec, np.stack([b.global_vec, b.global_vec]))
    pred = SklearnPredictor(settings)
    p0, p1 = pred.predict(plain, bundle, 3), pred.predict(with_tiles, bundle, 3)
    assert [c.path for c in p0.candidates] == [c.path for c in p1.candidates]
    # 行数で行列積の丸めが変わるので、近似で比べる
    assert [c.score for c in p0.candidates] == pytest.approx([c.score for c in p1.candidates], abs=1e-6)


def test_mlp_requires_torch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = FakeSettings(tmp_path)
    settings.head = "mlp"
    samples, feats, _ = make_data(LAYOUT)
    monkeypatch.setattr(trainer, "torch_available", lambda: False)
    with pytest.raises(AppError) as exc:
        SklearnTrainer(settings).fit(samples, feats, SIG)
    assert exc.value.code == "JOB_FAILED" and "torch" in str(exc.value)


def test_old_artifact_without_head_fields(tmp_path: Path) -> None:
    """学習方法の項目がない古い model.joblib は、2段階判定（logreg）として読める。"""
    settings = FakeSettings(tmp_path)
    samples, feats, fs = make_data(LAYOUT)
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    assert bundle.metrics["head"] == "logreg"
    path = bundle.artifact_dir / ARTIFACT_FILE
    art = joblib.load(path)
    for name in ("head", "mlp", "classes", "class_target"):
        art.__dict__.pop(name)
    joblib.dump(art, path)
    assert "head" not in joblib.load(path).__dict__
    p = SklearnPredictor(settings).predict(fresh(fs, "A/x"), bundle, 3)
    assert p.candidates[0].path == "A/x" and p.candidates[0].stage2_method == "logreg"
