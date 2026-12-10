from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.contracts.types import ImageRef
from app.fakes.settings import FakeSettings
from app.ml.features import CachedFeatureStore
from app.store.db import Database


@pytest.mark.gpu
def test_real_dinov3(tmp_path: Path) -> None:
    s = FakeSettings(tmp_path)
    local = os.environ.get("DINO_SEPARATOR_TEST_MODEL_PATH")
    dim = 2048  # ViT-L：CLS 1024 + パッチ平均 1024
    if local:
        s.model_path = Path(local)
        dim = 2 * int(json.loads((Path(local) / "config.json").read_text())["hidden_size"])
    db = Database(s.data_dir / "dino.sqlite3")
    db.migrate()
    p = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (1800, 800, 3), dtype=np.uint8)).save(p)
    store = CachedFeatureStore(s, db)
    res = store.get_or_compute([ImageRef("a", p)])
    f = res.features["a"]
    assert f.global_vec.shape == (dim,) and f.tile_vecs.shape[0] == 8
    assert abs(float(np.linalg.norm(f.global_vec)) - 1) < 1e-3
