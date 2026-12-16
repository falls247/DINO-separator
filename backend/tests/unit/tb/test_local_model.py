from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from app.contracts.types import ImageRef
from app.fakes.settings import FakeSettings
from app.ml.extractor import DinoExtractor, ModelLoadError
from app.ml.features import CachedFeatureStore, model_identity
from app.store.db import Database

pytest.importorskip("transformers")
pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "make_tiny_dinov3", Path(__file__).parents[3] / "scripts" / "make_tiny_dinov3.py"
)
assert _spec and _spec.loader
_mod = importlib.util.module_from_spec(_spec)
sys.modules["make_tiny_dinov3"] = _mod
_spec.loader.exec_module(_mod)


def test_local_model_extractor(tmp_path: Path) -> None:
    d = _mod.make_tiny_dinov3(tmp_path / "m")
    ex = DinoExtractor("unused/id", model_path=d, device="cpu")
    assert ex.dim == 2 * _mod.HIDDEN and ex.mean == (0.485, 0.456, 0.406)
    x = np.random.default_rng(0).normal(size=(2, 3, 48, 80)).astype(np.float32)
    a, b = ex.embed(x), ex.embed(x)
    assert a.shape == (2, ex.dim) and np.allclose(a, b)
    ex.close()  # 中止でモデルを外しても、次の embed で読み直す
    assert ex._model is None and np.allclose(ex.embed(x), a)
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)


def test_local_model_no_preprocessor_uses_imagenet(tmp_path: Path) -> None:
    d = _mod.make_tiny_dinov3(tmp_path / "m", with_preprocessor=False)
    assert DinoExtractor("x", model_path=d, device="cpu").std == (0.229, 0.224, 0.225)


@pytest.mark.parametrize("missing", ["dir", "config.json", "model.safetensors"])
def test_local_model_errors(tmp_path: Path, missing: str) -> None:
    d = _mod.make_tiny_dinov3(tmp_path / "m")
    if missing == "dir":
        d = tmp_path / "nope"
    else:
        (d / missing).unlink()
    with pytest.raises(ModelLoadError, match=missing if missing != "dir" else "フォルダ"):
        _ = DinoExtractor("x", model_path=d, device="cpu").dim


def test_identity_and_store_with_local_model(tmp_path: Path) -> None:
    from PIL import Image

    s = FakeSettings(tmp_path)
    assert model_identity(s) == s.model_id
    s.model_path = _mod.make_tiny_dinov3(tmp_path / "m")
    assert model_identity(s) == "local:" + str(s.model_path.resolve())
    db = Database(s.data_dir / "dino.sqlite3")
    db.migrate()
    p = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 200, 3), dtype=np.uint8)).save(p)
    store = CachedFeatureStore(s, db, extractor_factory=lambda mid, mp: DinoExtractor(mid, mp, "cpu"))
    assert store.signature().model_id.startswith("local:")
    res = store.get_or_compute([ImageRef("a", p)])
    assert not res.failures and res.features["a"].global_vec.shape == (2 * _mod.HIDDEN,)
    assert store.has("a")


@pytest.mark.parametrize(
    ("device", "bf16", "expected"),
    [("cuda", True, "bfloat16"), ("cuda", False, "float32"), ("cpu", True, "float32"), ("cuda:0", True, "bfloat16")],
)
def test_pick_dtype(device: str, bf16: bool, expected: str) -> None:
    from app.ml.extractor import pick_dtype

    assert str(pick_dtype(device, bf16)) == f"torch.{expected}"
