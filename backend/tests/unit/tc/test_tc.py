from __future__ import annotations

import hashlib
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import models as models_api
from app.contracts.api_models import TrainMetrics
from app.contracts.errors import AppError
from app.contracts.types import FeatureSignature, ImageFeatures, ImageRef, TrainingSample
from app.deps import get_model_store, get_prediction_writer
from app.fakes.features import FakeFeatureStore
from app.fakes.settings import FakeSettings
from app.ml.model_store import KEEP_VERSIONS, SqliteModelStore
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import SklearnTrainer
from app.store.db import Database

SIG = FeatureSignature("fake-model", 1)
# (分類対象, 振り分け先, 枚数)。C/z は少数クラス（< min_class_size）、D/solo は1枚だけ
LAYOUT = [("A", "A", 10), ("A", "A/x", 10), ("B", "B", 12), ("C", "C/y", 10), ("C", "C/z", 3)]


def sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def make_data(
    layout: list[tuple[str, str, int]], dim: int = 48
) -> tuple[list[TrainingSample], dict[str, ImageFeatures], FakeFeatureStore]:
    keys: dict[str, str] = {}
    samples: list[TrainingSample] = []
    for target, dest, n in layout:
        for i in range(n):
            h = sha(f"{dest}-{i}")
            keys[h] = f"center:{dest}"  # 振り分け先ごとに中心をずらす
            samples.append(TrainingSample(ImageRef(h, Path(f"/x/{h}.png")), target, dest))
    fs = FakeFeatureStore(dim=dim, target_by_sha=keys, spread=0.3, signature=SIG)
    res = fs.get_or_compute([s.ref for s in samples])
    return samples, res.features, fs


@pytest.fixture
def settings(tmp_path: Path) -> FakeSettings:
    return FakeSettings(tmp_path)


@pytest.fixture
def data() -> tuple[list[TrainingSample], dict[str, ImageFeatures], FakeFeatureStore]:
    return make_data(LAYOUT)


def fresh(fs: FakeFeatureStore, dest: str, tag: str = "new") -> ImageFeatures:
    h = sha(f"{tag}-{dest}")
    fs.target_by_sha[h] = f"center:{dest}"
    return fs.get_or_compute([ImageRef(h, Path("/x"))]).features[h]


def test_fit_predict_two_stage(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    samples, feats, fs = data
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    m = TrainMetrics.model_validate(bundle.metrics)
    assert bundle.version == 0 and (bundle.artifact_dir / "model.joblib").is_file()
    assert m.accuracy > 0.95 and m.top3_accuracy >= m.accuracy
    assert m.n_targets == 3 and m.n_destinations == 5
    assert {s.target: s.method for s in m.stage2} == {"A": "logreg", "B": "none", "C": "knn"}
    codes = {(w.code, w.path) for w in m.warnings}
    assert ("FEW_IMAGES", "C/z") in codes
    assert 0 < len(m.cv_scores.max_prob) == len(m.cv_scores.max_sim) <= 2000
    pred = SklearnPredictor(settings)
    for dest in ("A", "A/x", "B", "C/y", "C/z"):
        p = pred.predict(fresh(fs, dest), bundle, 3)
        scores = [c.score for c in p.candidates]
        assert p.candidates[0].path == dest and scores == sorted(scores, reverse=True)
    # サブフォルダは独立した候補として返る
    paths = {c.path for c in pred.predict(fresh(fs, "A/x"), bundle, 5).candidates}
    assert {"A", "A/x"} <= paths


def test_second_stage_disabled(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    samples, feats, fs = data
    settings.second_stage = False
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    assert {s["method"] for s in bundle.metrics["stage2"]} == {"none"}
    p = SklearnPredictor(settings).predict(fresh(fs, "A/x"), bundle, 3)
    assert all(c.path == c.target for c in p.candidates)


def test_unknown_and_mixed(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    samples, feats, fs = data
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    pred = SklearnPredictor(settings)
    novel = fresh(fs, "NOVEL")
    assert "unknown" in pred.predict(novel, bundle, 3).flags
    a, b = fresh(fs, "A"), fresh(fs, "B")
    g = a.global_vec + b.global_vec
    mixed = ImageFeatures(g / np.linalg.norm(g), np.stack([a.global_vec, b.global_vec]))
    assert "mixed" in pred.predict(mixed, bundle, 3).flags
    # τ を Settings で上書きできる（None なら bundle.thresholds）
    settings.tau1, settings.tau2 = 0.0, -1.0
    assert "unknown" not in pred.predict(novel, bundle, 3).flags


@pytest.mark.parametrize(
    "layout",
    [
        [("A", "A", 10)],  # 分類対象が1つ
        [("A", "A", 1), ("B", "B", 1), ("C", "C", 1)],  # 画像1枚ずつ
    ],
)
def test_not_enough_data(settings: FakeSettings, layout) -> None:  # type: ignore[no-untyped-def]
    samples, feats, _ = make_data(layout)
    with pytest.raises(AppError) as e:
        SklearnTrainer(settings).fit(samples, feats, SIG)
    assert e.value.code == "NOT_ENOUGH_DATA"


def test_single_image_class_excluded(settings: FakeSettings) -> None:
    samples, feats, _ = make_data(LAYOUT + [("A", "A/solo", 1)])
    m = TrainMetrics.model_validate(SklearnTrainer(settings).fit(samples, feats, SIG).metrics)
    assert ("SINGLE_IMAGE_EXCLUDED", "A/solo") in {(w.code, w.path) for w in m.warnings}
    assert "A/solo" not in {c.path for c in m.class_counts}


def test_reproducible(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    samples, feats, fs = data
    b1 = SklearnTrainer(settings).fit(samples, feats, SIG)
    b2 = SklearnTrainer(settings).fit(list(reversed(samples)), feats, SIG)
    for b in (b1, b2):
        b.metrics.pop("duration_sec")
    assert b1.metrics == b2.metrics and b1.thresholds == b2.thresholds
    x = fresh(fs, "A/x")
    pred = SklearnPredictor(settings)
    assert pred.predict(x, b1, 3).candidates == pred.predict(x, b2, 3).candidates


@pytest.fixture
def store_env(
    settings: FakeSettings, data
) -> Iterator[tuple[SqliteModelStore, FakeSettings, list[FeatureSignature], object]]:  # type: ignore[no-untyped-def]
    db = Database(settings.data_dir / "dino.sqlite3")
    db.migrate()
    sig = [SIG]
    store = SqliteModelStore(settings, db, lambda need=None: sig[0])
    samples, feats, _ = data
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    yield store, settings, sig, bundle


def clone(settings: FakeSettings, bundle):  # type: ignore[no-untyped-def]
    """同じ成果物をコピーして別の bundle にする（学習をやり直さず版を増やす）。"""
    d = (
        settings.data_dir
        / "models"
        / "_tmp"
        / f"copy-{len(list((settings.data_dir / 'models').glob('*')))}-{id(object())}"
    )
    shutil.copytree(bundle.artifact_dir, d)
    return type(bundle)(**{**bundle.__dict__, "artifact_dir": d})


def test_model_store_keeps_all_versions_by_default(store_env) -> None:  # type: ignore[no-untyped-def]
    store, settings, _, bundle = store_env
    for _ in range(KEEP_VERSIONS + 2):
        store.save(clone(settings, bundle))
    assert [b.version for b in store.list()] == list(range(KEEP_VERSIONS + 2, 0, -1))
    assert (settings.data_dir / "models" / "v1").is_dir()


def test_model_store_lifecycle(store_env) -> None:  # type: ignore[no-untyped-def]
    store, settings, sig, bundle = store_env
    v1 = store.save(clone(settings, bundle))
    assert v1.version == 1 and store.current() is None and v1.metrics["accuracy"] > 0
    assert store.activate(1) is True and store.activate(1) is False
    settings.auto_prune_history = True
    for _ in range(KEEP_VERSIONS + 2):
        store.save(clone(settings, bundle))
    versions = [b.version for b in store.list()]
    assert 1 in versions and len(versions) == KEEP_VERSIONS + 1  # 使用中の版は消えない
    assert versions[0] == KEEP_VERSIONS + 3 and store.get(2) is None
    assert not (settings.data_dir / "models" / "v2").exists()
    # 使用不可：署名の不一致、ファイル欠落
    newest = store.list()[0]
    sig[0] = FeatureSignature("other-model", 1)
    ok, reason = store.is_usable(newest)
    assert not ok and reason and "model_id" in reason
    with pytest.raises(AppError) as e:
        store.activate(newest.version)
    assert e.value.code == "MODEL_NOT_READY"
    sig[0] = FeatureSignature("fake-model", 2)
    assert "preprocess_version" in (store.is_usable(newest)[1] or "")
    sig[0] = SIG
    (newest.artifact_dir / "model.joblib").unlink()
    assert not store.is_usable(newest)[0]
    with pytest.raises(AppError) as e2:
        store.activate(999)
    assert e2.value.code == "NOT_FOUND"


def test_models_api(store_env) -> None:  # type: ignore[no-untyped-def]
    store, settings, sig, bundle = store_env
    store.save(clone(settings, bundle))
    store.save(clone(settings, bundle))
    store.activate(1)
    calls: list[int] = []

    class Writer:
        def invalidate_all(self) -> None:
            calls.append(1)

    app = FastAPI()
    app.include_router(models_api.router)
    app.dependency_overrides[get_model_store] = lambda: store
    app.dependency_overrides[get_prediction_writer] = lambda: Writer()

    @app.exception_handler(AppError)
    def _h(_: Request, e: AppError) -> JSONResponse:
        return JSONResponse({"code": e.code, "message": e.message}, status_code=e.status_code)

    c = TestClient(app)
    lst = c.get("/api/models").json()
    assert [m["version"] for m in lst] == [2, 1] and [m["active"] for m in lst] == [False, True]
    detail = c.get("/api/models/1").json()
    assert detail["metrics"]["stage1"]["confusion"]["labels"] == ["A", "B", "C"]
    assert 0 < detail["thresholds"]["tau1"] <= 1
    assert c.get("/api/models/9").status_code == 404
    assert c.post("/api/models/1/activate").status_code == 200 and calls == []
    r = c.post("/api/models/2/activate")
    assert r.status_code == 200 and r.json()["active"] is True and calls == [1]
    sig[0] = FeatureSignature("x", 1)
    assert c.post("/api/models/1/activate").status_code == 409



def test_train_with_tiles_recorded_per_version(store_env, data) -> None:  # type: ignore[no-untyped-def]
    """版ごとにタイルを学習に入れたかを記録する。項目のない古い版は None。"""
    store, settings, _, plain = store_env
    assert plain.metrics["train_with_tiles"] is False
    samples, feats, _ = data
    settings.train_with_tiles = True
    tiled = SklearnTrainer(settings).fit(samples, feats, SIG)
    assert TrainMetrics.model_validate(tiled.metrics).train_with_tiles is True
    store.save(clone(settings, plain))  # clone は保存前に続けて呼ぶと同じ名前になる
    store.save(clone(settings, tiled))
    c = clone(settings, plain)
    old_metrics = {k: v for k, v in c.metrics.items() if k != "train_with_tiles"}
    store.save(type(c)(**{**c.__dict__, "metrics": old_metrics}))
    got = {b.version: models_api.to_summary(store, b).train_with_tiles for b in store.list()}
    assert got == {1: False, 2: True, 3: None}
    assert models_api.read_model(3, store).metrics.train_with_tiles is None

def test_candidate_breakdown_and_neighbors(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    import joblib

    samples, feats, fs = data
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    pred = SklearnPredictor(settings)
    p = pred.predict(fresh(fs, "A/x"), bundle, 5)
    for c in p.candidates:  # score = 第1段 × 第2段（第2段なしは第1段のみ）
        assert c.score1 is not None and c.stage2_method in ("logreg", "knn", "none")
        assert c.score == pytest.approx(c.score1 * (c.score2 if c.score2 is not None else 1.0))
    assert {c.stage2_method for c in p.candidates if c.target == "A"} == {"logreg"}
    d = p.detail
    assert d is not None and d.tau1 == bundle.thresholds["tau1"]
    assert d.max_prob == pytest.approx(max(c.score1 for c in p.candidates if c.score1))
    # 似ている学習画像：最大 5 枚、類似度の降順、sha と振り分け先が学習データと一致
    by_sha = {s.ref.sha256: s.dest_path for s in samples}
    assert len(d.neighbors) == 5
    sims = [n.similarity for n in d.neighbors]
    assert sims == sorted(sims, reverse=True) and sims[0] == pytest.approx(d.max_sim, abs=1e-3)
    assert all(by_sha[n.sha256] == n.dest for n in d.neighbors)
    # 行の対応がない古い版（ref_sha なし）でも分類でき、似ている学習画像だけ空になる
    art = joblib.load(bundle.artifact_dir / "model.joblib")
    del art.__dict__["ref_sha"], art.__dict__["ref_dest"]
    joblib.dump(art, bundle.artifact_dir / "model.joblib")
    old = SklearnPredictor(settings).predict(fresh(fs, "A/x"), bundle, 5)
    assert old.detail is not None and old.detail.neighbors == []
    assert [c.path for c in old.candidates] == [c.path for c in p.candidates]


def test_detail_mixed_tile_targets(settings: FakeSettings, data) -> None:  # type: ignore[no-untyped-def]
    samples, feats, fs = data
    bundle = SklearnTrainer(settings).fit(samples, feats, SIG)
    a, b = fresh(fs, "A"), fresh(fs, "B")
    g = a.global_vec + b.global_vec
    mixed = ImageFeatures(g / np.linalg.norm(g), np.stack([a.global_vec, b.global_vec]))
    p = SklearnPredictor(settings).predict(mixed, bundle, 3)
    assert "mixed" in p.flags and p.detail is not None
    assert [t for t, _ in p.detail.tile_targets] == ["A", "B"]


def test_cv_results_saved_and_served(store_env) -> None:  # type: ignore[no-untyped-def]
    store, settings, _, bundle = store_env
    m = TrainMetrics.model_validate(bundle.metrics)
    assert (bundle.artifact_dir / "cv_results.json").is_file()
    v1 = store.save(clone(settings, bundle))
    assert (v1.artifact_dir / "cv_results.json").is_file()  # 版のフォルダに入る
    # 古い版（cv_results.json なし）
    old = clone(settings, bundle)
    (old.artifact_dir / "cv_results.json").unlink()
    store.save(old)

    app = FastAPI()
    app.include_router(models_api.router)
    app.dependency_overrides[get_model_store] = lambda: store
    app.dependency_overrides[get_prediction_writer] = lambda: None

    @app.exception_handler(AppError)
    def _h(_: Request, e: AppError) -> JSONResponse:
        return JSONResponse({"code": e.code, "message": e.message}, status_code=e.status_code)

    c = TestClient(app)
    allr = c.get("/api/models/1/cv-results", params={"page_size": 200}).json()
    assert allr["available"] and allr["total"] == m.n_samples
    it = allr["items"][0]
    assert len(it["sha256"]) == 64 and 1 <= len(it["candidates"]) <= 3
    assert {"path", "truth_target", "truth_dest", "predicted_target", "max_prob", "max_sim"} <= it.keys()
    # 対角は確率の低い順、非対角は高い順。件数は混同行列と一致する
    labels, mat = m.stage1.confusion.labels, m.stage1.confusion.matrix
    diag = c.get("/api/models/1/cv-results", params={"truth": "A", "predicted": "A"}).json()
    assert diag["total"] == mat[labels.index("A")][labels.index("A")]
    probs = [i["max_prob"] for i in diag["items"]]
    assert probs == sorted(probs)
    paged = c.get("/api/models/1/cv-results", params={"truth": "A", "page": 2, "page_size": 5}).json()
    assert len(paged["items"]) == 5 and paged["total"] == 20
    assert all(i["truth_target"] == "A" for i in paged["items"])
    # 古い版は壊れず available=false、存在しない版は 404
    gone = c.get("/api/models/2/cv-results").json()
    assert gone["available"] is False and gone["items"] == [] and gone["total"] == 0
    assert c.get("/api/models/9/cv-results").status_code == 404
