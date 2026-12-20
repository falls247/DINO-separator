"""GPU なしで分類が意味を持つ軽い抽出器（numpy だけ）。`DINO_SEPARATOR_FAKE_FEATURES=1` で使う。

縮小画像（GRID x GRID の平均色）と色ヒストグラムから固定次元のベクトルを作り、L2 正規化する。
色の違うフォルダが分かれる程度の精度で、実モデルの代わりにはならない。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from app.contracts.interfaces import Settings
from app.ml.extractor import l2_normalize

FAKE_MODEL_ID = "fake:color"
GRID = 4
BINS = 4
DIM = 3 * GRID * GRID + BINS**3
PATCH = 16


def _cell_means(x: np.ndarray) -> np.ndarray:
    """(3, H, W) を (3, GRID, GRID) の平均へ縮小する。"""
    _, h, w = x.shape
    ys = np.linspace(0, h, GRID + 1).astype(int)
    xs = np.linspace(0, w, GRID + 1).astype(int)
    out = np.zeros((3, GRID, GRID), dtype=np.float32)
    for i in range(GRID):
        for j in range(GRID):
            cell = x[:, ys[i] : max(ys[i + 1], ys[i] + 1), xs[j] : max(xs[j + 1], xs[j] + 1)]
            out[:, i, j] = cell.mean(axis=(1, 2))
    return out


class ColorExtractor:
    """正規化なし（値は 0〜1）で受け取る。dim は固定。"""

    mean = (0.0, 0.0, 0.0)
    std = (1.0, 1.0, 1.0)
    dim = DIM

    def __init__(self) -> None:
        self.embed_calls = 0  # embed を呼んだ回数（テストで再抽出の有無を見る）
        self.embedded_images = 0

    def embed(self, batch: np.ndarray) -> np.ndarray:
        self.embed_calls += 1
        self.embedded_images += int(batch.shape[0])
        rows = []
        for img in batch:
            grid = (_cell_means(img) - 0.5).reshape(-1)
            q = np.clip((img * BINS).astype(int), 0, BINS - 1)
            idx = (q[0] * BINS + q[1]) * BINS + q[2]
            hist = np.bincount(idx.reshape(-1), minlength=BINS**3).astype(np.float32)
            hist = hist / max(float(hist.sum()), 1.0) - 1.0 / BINS**3
            rows.append(np.concatenate([grid, hist * 4.0]))
        return l2_normalize(np.stack(rows).astype(np.float32))

    def embed_tokens(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """TokenExtractor の軽い版。CLS は embed と同じ値、パッチは 16 画素ごとの平均色と標準偏差（残りの次元は 0）。"""
        vec = self.embed(batch)
        n, c, h, w = batch.shape
        gh, gw = h // PATCH, w // PATCH
        cells = batch[:, :, : gh * PATCH, : gw * PATCH].reshape(n, c, gh, PATCH, gw, PATCH)
        stats = np.concatenate([cells.mean(axis=(3, 5)) - 0.5, cells.std(axis=(3, 5))], axis=1)  # (N, 6, gh, gw)
        grid = np.zeros((n, gh, gw, DIM), np.float32)
        grid[..., : 2 * c] = stats.transpose(0, 2, 3, 1)
        return vec, vec.copy(), grid

    def close(self) -> None:
        pass


class FakeModelIdSettings:
    """Settings の model_id と学習方法だけを差し替える薄い委譲。

    CachedFeatureStore は特徴キャッシュの鍵と署名の model_id を Settings から取る。
    軽い抽出器の特徴が実モデルのキャッシュ・分類器と混ざらないよう、FeatureStore と Trainer にだけ渡す
    （Trainer に渡すのは head を logreg（2段階判定）に固定するため）。
    """

    def __init__(self, inner: Settings, model_id: str = FAKE_MODEL_ID) -> None:
        self._inner = inner
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_path(self) -> Path | None:
        return None  # 軽い抽出器は重みを読まない。実モデルのパス設定と鍵が混ざらないようにする

    @property
    def head(self) -> str:
        return "logreg"  # 軽い抽出器の構成は 2段階判定で学習する（torch のない CI と結果を揃える）

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
