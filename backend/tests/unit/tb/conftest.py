from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.contracts.types import ImageRef
from app.fakes.settings import FakeSettings
from app.ml.extractor import ExtractorOOM, l2_normalize
from app.store.db import Database


class DummyExtractor:
    """numpy だけの抽出器。出力は入力から決まる（チャンネル平均と空間 4 分割平均）。"""

    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    dim = 8

    def __init__(self, oom_above: int | None = None) -> None:
        self.oom_above = oom_above
        self.calls: list[tuple[int, ...]] = []

    def embed(self, batch: np.ndarray) -> np.ndarray:
        self.calls.append(batch.shape)
        if self.oom_above is not None and batch.shape[0] > self.oom_above:
            raise ExtractorOOM("dummy oom")
        n, _, h, w = batch.shape
        q = [batch[:, :, : h // 2, : w // 2], batch[:, :, h // 2 :, w // 2 :]]
        feats = [b.mean(axis=(2, 3)) for b in q] + [batch.std(axis=(2, 3))]
        v = np.concatenate([*feats, np.ones((n, 2))], axis=1)[:, : self.dim]
        return l2_normalize(v.astype(np.float32))

    def close(self) -> None:
        pass


@pytest.fixture
def settings(tmp_path: Path) -> FakeSettings:
    s = FakeSettings(tmp_path)
    s.batch_size = 4
    return s


@pytest.fixture
def db(settings: FakeSettings) -> Database:
    d = Database(settings.data_dir / "dino.sqlite3")
    d.migrate()
    return d


def make_ref(tmp_path: Path, name: str, img: object) -> ImageRef:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    img.save(p)  # type: ignore[attr-defined]
    return ImageRef(sha256=name, abs_path=p)
