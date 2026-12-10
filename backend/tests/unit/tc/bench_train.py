"""3,000 枚・2048 次元・30 分類対象の学習＋評価の計測（pytest 対象外。手動実行）。

cd backend && uv run python tests/unit/tc/bench_train.py [n_images] [dim] [n_targets] [spread]
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from app.contracts.types import FeatureSignature, ImageFeatures, ImageRef, TrainingSample
from app.fakes.settings import FakeSettings
from app.ml.trainer import SklearnTrainer


def make(n: int, dim: int, n_targets: int, spread: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(n_targets, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    samples, feats = [], {}
    for i in range(n):
        t = i % n_targets
        d = f"T{t:02d}" if i % 3 else f"T{t:02d}/sub"
        v = centers[t] + spread * rng.normal(size=dim) / np.sqrt(dim) * 6
        v = (v / np.linalg.norm(v)).astype(np.float32)
        sha = f"{i:064x}"
        samples.append(TrainingSample(ImageRef(sha, Path(f"/x/{i}.png")), f"T{t:02d}", d))
        feats[sha] = ImageFeatures(v, np.zeros((0, dim), np.float32))
    return samples, feats


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    dim = int(sys.argv[2]) if len(sys.argv) > 2 else 2048
    nt = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    spread = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    samples, feats = make(n, dim, nt, spread)
    s = FakeSettings(Path(tempfile.mkdtemp(prefix="tc-bench-")))
    t0 = time.monotonic()
    b = SklearnTrainer(s).fit(samples, feats, FeatureSignature("m", 1))
    print(
        f"elapsed={time.monotonic() - t0:.1f}s acc={b.metrics['accuracy']:.3f} "
        f"top3={b.metrics['top3_accuracy']:.3f} unk={b.metrics['unknown_detection']['mean_rate']:.2f} "
        f"tau={b.thresholds}"
    )
