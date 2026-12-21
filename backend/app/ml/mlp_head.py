"""振り分け先を直接分類する MLP ヘッド（TC）。

- 学習は torch（関数内で遅延 import。CUDA があれば GPU）。推論は numpy だけ（行列積 2 回）
- 成果物には numpy の重みだけを入れる。torch のオブジェクトを pickle しない（torch なしで読めるように）
- 構造：標準化 → Dropout → Linear → GELU（tanh 近似）→ Dropout → Linear。値は実データの計測で決めた（ADR-012）
"""

from __future__ import annotations

import importlib.util
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

HIDDEN = 1024
IN_DROPOUT = 0.2
DROPOUT = 0.5
LR = 1e-3
WEIGHT_DECAY = 0.1
BATCH = 256
LABEL_SMOOTHING = 0.1  # 0 にすると確率が 1.0 に張り付き、該当なしの検出率が落ちる（実測）
EPOCHS_GLOBAL = 60  # 全体ビューだけで学習するとき
EPOCHS_TILES = 20  # タイルも入れるとき（行数が数倍になる）
MIN_STEPS = 600  # 行数が少ないときはエポックを増やし、更新回数を確保する
_GELU_C = math.sqrt(2.0 / math.pi)


def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def effective_epochs(n_rows: int, epochs: int) -> int:
    """実際に回すエポック数。更新回数が MIN_STEPS に届くまで増やす。"""
    per_epoch = max(1, math.ceil(n_rows / BATCH))
    return max(epochs, math.ceil(MIN_STEPS / per_epoch))


def mlp_config() -> dict[str, Any]:
    """成果物に記録する MLP の構造と学習の定数（読み取り用。推論には使わない）。"""
    return {
        "hidden": HIDDEN,
        "in_dropout": IN_DROPOUT,
        "dropout": DROPOUT,
        "label_smoothing": LABEL_SMOOTHING,
        "batch": BATCH,
        "epochs_global": EPOCHS_GLOBAL,
        "epochs_tiles": EPOCHS_TILES,
    }


@dataclass
class MlpHead:
    """学習済みの重み（float32）。proba は numpy だけで計算する。"""

    mean: np.ndarray  # (D,)
    std: np.ndarray  # (D,)
    w1: np.ndarray  # (D, H)
    b1: np.ndarray  # (H,)
    w2: np.ndarray  # (H, K)
    b2: np.ndarray  # (K,)

    @property
    def n_classes(self) -> int:
        return int(self.b2.shape[0])

    def proba(self, rows: np.ndarray) -> np.ndarray:
        """形状 (n_rows, K) の確率。"""
        x = (np.asarray(rows, dtype=np.float32) - self.mean) / self.std
        h = x @ self.w1 + self.b1
        h = 0.5 * h * (1.0 + np.tanh(_GELU_C * (h + 0.044715 * h**3)))
        z = (h @ self.w2 + self.b2).astype(np.float64)
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out: np.ndarray = e / e.sum(axis=1, keepdims=True)
        return out


def _build(torch: Any, dim: int, n_classes: int) -> Any:
    nn = torch.nn
    return nn.Sequential(
        nn.Dropout(IN_DROPOUT),
        nn.Linear(dim, HIDDEN),
        nn.GELU(approximate="tanh"),
        nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN, n_classes),
    )


def _train(
    torch: Any,
    device: str,
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    epochs: int,
    seed: int,
    on_epoch: Callable[[], None] | None,
) -> MlpHead:
    f = torch.nn.functional
    torch.manual_seed(seed)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
    mean = xt.mean(dim=0, keepdim=True)
    std = xt.std(dim=0, keepdim=True) + 1e-6 if len(xt) > 1 else torch.ones_like(mean)
    xt = (xt - mean) / std
    model = _build(torch, xt.shape[1], n_classes).to(device)
    # クラス重みは逆頻度の平方根（重みなしより少数クラスの再現率が上がり、逆頻度そのままより全体が下がらない）。
    # 学習データにないクラス（交差検証の分割や分類対象抜き検証で起こる）の重みは 0 にする。
    # 重みはラベル平滑化の項にも掛かるので、0 にしないと、存在しないクラスへ確率が流れる
    counts = torch.bincount(yt, minlength=n_classes).float()
    weight = (counts.sum() / (n_classes * counts.clamp(min=1.0))).sqrt() * (counts > 0)
    n = len(xt)
    per_epoch = max(1, math.ceil(n / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * per_epoch)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i : i + BATCH]
            loss = f.cross_entropy(model(xt[b]), yt[b], weight=weight, label_smoothing=LABEL_SMOOTHING)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if on_epoch:
            on_epoch()  # 中止はここから AppError(JOB_CANCELLED) で抜ける

    def arr(t: Any) -> np.ndarray:
        out: np.ndarray = t.detach().float().cpu().numpy()
        return out

    lin1, lin2 = model[1], model[4]
    return MlpHead(
        mean=arr(mean[0]),
        std=arr(std[0]),
        w1=arr(lin1.weight).T.copy(),
        b1=arr(lin1.bias),
        w2=arr(lin2.weight).T.copy(),
        b2=arr(lin2.bias),
    )


def fit_mlp(
    x: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    epochs: int,
    seed: int = 0,
    on_epoch: Callable[[], None] | None = None,
    device: str | None = None,
) -> MlpHead:
    """x: (N, D) の特徴、y: 0〜n_classes-1 のクラス番号。epochs は effective_epochs の値を渡す。

    device が None なら CUDA があれば CUDA。VRAM 不足のときは CPU でやり直す。
    """
    import torch

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        return _train(torch, dev, x, y, n_classes, epochs, seed, on_epoch)
    except torch.cuda.OutOfMemoryError:
        if dev == "cpu":
            raise
        log.warning("MLP の学習で VRAM が不足したため、CPU でやり直す")
        torch.cuda.empty_cache()
        return _train(torch, "cpu", x, y, n_classes, epochs, seed, on_epoch)
