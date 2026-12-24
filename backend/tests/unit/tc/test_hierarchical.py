import pickle
import sys
from dataclasses import replace

import numpy as np
import pytest

from app.contracts.errors import AppError
from app.contracts.types import ImageFeatures, ImageRef, TrainingSample
from app.fakes.settings import FakeSettings
from app.ml import hierarchical as hierarchical_mod
from app.ml.heads import FEATURES_VIEW_PATCHES, HeadInput
from app.ml.hierarchical import (
    HierarchicalCache,
    HierarchicalFeatures,
    HierarchicalImageHead,
    extract_views,
    feature_signature,
    make_model,
    model_weights,
    pad_features,
    train_model,
)
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import SklearnTrainer

from .test_tc import SIG

torch = pytest.importorskip("torch")


def features(views):
    return HierarchicalFeatures(
        tuple(
            np.full((count, 4), index + 1, dtype=np.float16) for index, count in enumerate(views)
        ),
        np.tile(np.array([[0, 0, 1, 1]], dtype=np.float32), (len(views), 1)),
    )


def test_cache_separates_signatures_and_preserves_views(tmp_path):
    cache = HierarchicalCache(tmp_path, feature_signature("model", "preprocess", 16))
    other = HierarchicalCache(tmp_path, feature_signature("model", "preprocess", 8))
    sample = features([3, 2])
    cache.save("a" * 64, sample)
    loaded = cache.load("a" * 64)
    assert loaded is not None
    assert [len(patch) for patch in loaded.patches] == [3, 2]
    np.testing.assert_array_equal(loaded.patches[1], sample.patches[1])
    assert other.load("a" * 64) is None
    with pytest.raises(ValueError):
        cache.load("../escape")


@pytest.mark.parametrize("queries,mean_views", [(1, False), (4, False), (4, True)])
def test_padding_does_not_change_prediction(queries, mean_views):
    torch.manual_seed(0)
    model = make_model(torch, 4, 3, queries, mean_views).eval()
    sample = features([2, 3])
    batch = pad_features([sample])
    padded = pad_features([sample, features([5, 6, 7])])
    with torch.inference_mode():
        first = model(*(torch.from_numpy(value) for value in batch))[0]
        second = model(*(torch.from_numpy(value) for value in padded))[0]
    torch.testing.assert_close(first, second, atol=1e-5, rtol=1e-5)


def test_extracts_each_view_and_trains_from_cache(tmp_path):
    class Extractor:
        def embed_tokens(self, batch):
            value = float(batch[0, 0, 0])
            return None, None, np.full((1, 2, 2, 4), value, dtype=np.float32)

    sample = extract_views(
        Extractor(),
        [np.ones((2, 2)), np.full((2, 2), 2)],
        np.array([[0, 0, 1, 1], [0, 0, 0.5, 1]], dtype=np.float32),
        1,
    )
    assert [float(patch[0, 0]) for patch in sample.patches] == [1, 2]
    cache = HierarchicalCache(tmp_path, "test")
    cache.save("a" * 64, sample)
    cache.save("b" * 64, features([2]))
    model = train_model(cache, ["a" * 64, "b" * 64], [0, 1], 2, batch_size=2)
    assert not model.training


def test_head_round_trip_uses_saved_weights():
    torch.manual_seed(0)
    model = make_model(torch, 4, 2).eval()
    sample = features([2, 3])
    weights = model_weights(model, 4, 2, 4, False)
    head = HierarchicalImageHead("hierarchical", weights, device="cpu")
    inputs = HeadInput(
        np.ones(4), np.ones((1, 4)), tile_boxes=sample.boxes[1:], patches=sample.patches
    )
    actual = head.predict_images([inputs], 0.5, True)[0]
    with torch.inference_mode():
        expected = torch.softmax(
            model(*(torch.from_numpy(value) for value in pad_features([sample]))).double(), 1
        )
    np.testing.assert_allclose(actual.image_proba, expected[0].numpy(), atol=1e-6)
    assert actual.view_proba is None


def _hierarchical_data(tmp_path):
    samples, values = [], {}
    for index in range(8):
        sha = str(index).zfill(64)
        label = "A" if index < 4 else "B"
        samples.append(TrainingSample(ImageRef(sha, tmp_path / f"{sha}.png"), label, label))
        sample = features([2, 3])
        values[sha] = ImageFeatures(
            np.ones(4, dtype=np.float32) / 2,
            np.ones((1, 4), dtype=np.float32) / 2,
            tile_boxes=sample.boxes[1:],
            view_patches=sample.patches,
        )
    return samples, values


@pytest.mark.parametrize("kind", ["hierarchical", "hierarchical_1", "hierarchical_mean"])
def test_trainer_and_predictor_round_trip(tmp_path, monkeypatch, kind):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hierarchical_mod, "EPOCHS", 2)
    monkeypatch.setattr(hierarchical_mod, "MIN_STEPS", 2)
    settings = FakeSettings(tmp_path)
    settings.head, settings.train_with_tiles = kind, True
    samples, values = _hierarchical_data(tmp_path)
    signature = replace(SIG, params=f"{SIG.params}:patch=8:f16:views-v1", patch_grid=8)
    bundle = SklearnTrainer(settings).fit(samples, values, signature)
    assert bundle.metrics["head"] == kind and bundle.metrics["patch_grid"] == 8
    assert bundle.metrics["train_with_tiles"] is True
    import joblib

    art = joblib.load(bundle.artifact_dir / "model.joblib")
    assert art.feature_format == FEATURES_VIEW_PATCHES
    assert art.head_config["train_steps"] == hierarchical_mod.train_steps(len(art.ref))
    assert art.hierarchical is not None and b"torch" not in pickle.dumps(art.hierarchical)
    predictor = SklearnPredictor(settings)
    prediction = predictor.predict(values[samples[0].ref.sha256], bundle, 2)
    assert len(prediction.candidates) == 2
    assert prediction.detail is not None and prediction.detail.tile_targets == []
    with pytest.raises(AppError) as exc:
        predictor.predict(
            ImageFeatures(values[samples[0].ref.sha256].global_vec, values[samples[0].ref.sha256].tile_vecs),
            bundle,
            2,
        )
    assert exc.value.code == "MODEL_NOT_READY"


def test_trainer_rejects_hierarchical_without_tiles(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    settings = FakeSettings(tmp_path)
    settings.head, settings.train_with_tiles = "hierarchical", False
    samples, values = _hierarchical_data(tmp_path)
    signature = replace(SIG, params=f"{SIG.params}:patch=8:f16:views-v1", patch_grid=8)
    with pytest.raises(AppError) as exc:
        SklearnTrainer(settings).fit(samples, values, signature)
    assert exc.value.code == "JOB_FAILED"


def test_predict_without_torch_raises_model_not_ready(monkeypatch):
    torch.manual_seed(0)
    model = make_model(torch, 4, 2).eval()
    sample = features([2, 3])
    weights = model_weights(model, 4, 2, 4, False)
    head = HierarchicalImageHead("hierarchical", weights, device="cpu")
    inp = HeadInput(np.ones(4), np.ones((1, 4)), tile_boxes=sample.boxes[1:], patches=sample.patches)
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(AppError) as exc:
        head.predict_images([inp], 0.5, True)
    assert exc.value.code == "MODEL_NOT_READY"
