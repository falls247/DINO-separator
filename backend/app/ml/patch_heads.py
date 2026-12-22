"""パッチ特徴の Cross-Attention ヘッド（TC、Issue #21 で追加。学習画面で選べる。ADR-013）。全体画像の CLS とパッチ格子から、画像ごとに1つの確率を出す。

構成：
- パッチ列 (P, H) → LayerNorm → Linear(H→EMBED) を Key / Value の元にする（P は画像ごとに違う。埋め草はマスクで外す）
- "xattn"：学習する N_QUERIES 個の Query が Cross-Attention でパッチを参照する（N_HEADS ヘッド、pre-LN）。
  層ごとに Cross-Attention → Query 間の Self-Attention（Query 間の統合）→ FFN の順に残差でつなぎ、最後に Query を
  平均して LayerNorm で集約する。層の数は種別で決まる（`patch_xattn` は 1 層、`patch_xattn2` は 2 層）
- "mean"：対照条件。射影したパッチ列の単純平均（学習する選択がない）
- CLS（学習画像の統計で標準化）と集約した値を連結し、Linear で分類する

- 学習は画像単位。交差エントロピー、ラベル平滑化 0.1、クラス重みは元画像の枚数（view_heads と同じ）
- パッチはメモリマップのまま受け取り、バッチごとに読んで埋め草で揃える（全件を RAM・GPU に載せない）
- 成果物には state_dict を numpy にして入れる（`PatchHeadWeights`）。推論も torch で、学習と同じ `_net` を組み立て直し、
  eval モード・inference_mode で計算する（CUDA があれば GPU、なければ CPU。Transformer 系のヘッドは推論も torch とする
  オーナーの方針）。式は `_net` の1か所だけにある
- ビュー別の確率は出さない（混在の疑いを判定しない）。タイルと global_weight は使わない（全体画像だけ）
- 特徴の形式は `FEATURES_GLOBAL_PATCHES`。特徴ストアは版の記録したパッチ格子（metrics.patch_grid）の構成で
  特徴を渡す（学習画面で選べる。ADR-013）
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.contracts.errors import AppError
from app.ml.heads import FEATURES_GLOBAL_PATCHES, HeadInput, HeadOutput

log = logging.getLogger(__name__)

# 種別（ClassifierArtifact.head）→ (集約, Cross-Attention の層の数)
PATCH_KINDS: dict[str, tuple[str, int]] = {
    "patch_mean": ("mean", 0),
    "patch_xattn": ("xattn", 1),
    "patch_xattn2": ("xattn", 2),
}

EMBED = 256
N_QUERIES = 8
N_HEADS = 4
FFN = 512
IN_DROPOUT = 0.2
DROPOUT = 0.1
LR = 1e-3
WEIGHT_DECAY = 0.05
BATCH = 64  # 画像の枚数
LABEL_SMOOTHING = 0.1
EPOCHS = 60
MIN_STEPS = 600
PREDICT_CHUNK = 32  # 推論で一度に埋め草で揃える画像の枚数（全パッチでは 1 枚 2,304 行になる）
LN_EPS = 1e-5


def effective_epochs(n_images: int) -> int:
    per_epoch = max(1, math.ceil(n_images / BATCH))
    return max(EPOCHS, math.ceil(MIN_STEPS / per_epoch))


def train_steps(n_images: int) -> int:
    """n_images 枚で学習したときの更新回数。"""
    return effective_epochs(n_images) * max(1, math.ceil(n_images / BATCH))


def patch_config(kind: str) -> dict[str, Any]:
    pool, layers = PATCH_KINDS[kind]
    cfg: dict[str, Any] = {
        "pool": pool,
        "embed": EMBED,
        "in_dropout": IN_DROPOUT,
        "dropout": DROPOUT,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "batch_images": BATCH,
        "epochs": EPOCHS,
        "min_steps": MIN_STEPS,
    }
    if pool == "xattn":
        cfg.update({"layers": layers, "queries": N_QUERIES, "heads": N_HEADS, "ffn": FFN})
    return cfg


def _tokens(inp: HeadInput) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(CLS (H,), 全体画像のパッチ列 (P, H)。メモリマップのまま, 有効位置 (P,) または None)。"""
    if inp.cls_vec is None or not inp.patches:
        raise AppError("MODEL_NOT_READY", "patch features are required by this model")
    tok = inp.patches[0]
    tok = tok.reshape(-1, tok.shape[-1])
    mask = None if inp.patch_mask is None else np.asarray(inp.patch_mask[0], dtype=bool).reshape(-1)
    return np.asarray(inp.cls_vec, dtype=np.float32), tok, mask


def pad_patches(inputs: Sequence[HeadInput]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """画像ごとのパッチ列を (B, P, H) に揃え、CLS (B, H) と有効位置 (B, P) を返す。ここでファイルを読む。

    パッチ列の型は入力のまま（キャッシュは float16）。float32 への変換は GPU などへ送った後に行う
    （CPU で変換しながら並べると、学習の時間の大半がこの処理になる）。
    """
    parts = [_tokens(x) for x in inputs]
    pmax = max(len(t) for _, t, _ in parts)
    h = parts[0][1].shape[1]
    cls = np.stack([c for c, _, _ in parts])
    dtype = np.result_type(np.float16, *(t.dtype for _, t, _ in parts))
    tok = np.zeros((len(parts), pmax, h), dtype)
    mask = np.zeros((len(parts), pmax), bool)
    for i, (_, t, m) in enumerate(parts):
        tok[i, : len(t)] = t
        mask[i, : len(t)] = True if m is None else m
    if not mask.any(axis=1).all():
        raise AppError("MODEL_NOT_READY", "an image has no valid patch")
    return cls, tok, mask


# --------------------------------------------------------------------------- 推論（torch）
@dataclass(eq=False)
class PatchHeadWeights:
    """学習済みの重み。torch のモデル（`_net`）の state_dict を numpy（float32）で持つ（成果物の読み込みに torch を要さない）。

    推論は `PatchImageHead` が torch のモデルを組み立て直して行う。CLS の標準化の統計もモデルのバッファに入っている。
    """

    pool: str  # "mean" | "xattn"
    n_layers: int
    dim: int  # パッチ・CLS の次元 H
    n_classes: int
    state: dict[str, np.ndarray] = field(default_factory=dict)


def _device(torch: Any) -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class PatchImageHead:
    """PatchHeadWeights を ClassifierHead として使う。全体画像だけで決め、ビュー別の確率は出さない。

    推論は torch（eval モード・inference_mode）。CUDA があれば GPU、なければ CPU。モデルはこのインスタンスに保持する。
    """

    feature_format = FEATURES_GLOBAL_PATCHES

    def __init__(self, kind: str, weights: PatchHeadWeights) -> None:
        self.kind = kind
        self.weights = weights
        self._model: Any = None
        self._dev = "cpu"

    def _net(self) -> tuple[Any, Any]:
        try:
            import torch
        except ImportError as e:
            raise AppError("MODEL_NOT_READY", "torch is required to run this model") from e
        if self._model is None:
            w = self.weights
            model = _net(torch, w.pool, w.n_layers, w.dim, w.n_classes)
            model.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in w.state.items()})
            self._dev = _device(torch)
            self._model = model.to(self._dev).eval()
        return torch, self._model

    def proba(self, cls: np.ndarray, tok: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """cls: (B, H)、tok: (B, P, H)、mask: (B, P) の有効位置。形状 (B, K) の確率。"""
        torch, model = self._net()

        def run(dev: str) -> np.ndarray:
            with torch.inference_mode():
                logits = model.to(dev)(
                    torch.from_numpy(np.ascontiguousarray(cls, dtype=np.float32)).to(dev),
                    torch.from_numpy(np.ascontiguousarray(tok)).to(dev).float(),
                    torch.from_numpy(np.asarray(mask, dtype=bool)).to(dev),
                )
                out: np.ndarray = torch.softmax(logits.double(), dim=1).cpu().numpy()
                return out

        try:
            return run(self._dev)
        except torch.cuda.OutOfMemoryError:
            if self._dev == "cpu":
                raise
            log.warning("パッチ特徴のヘッドの推論で VRAM が不足したため、CPU で続ける")
            torch.cuda.empty_cache()
            self._dev = "cpu"
            return run("cpu")

    def predict_images(
        self, inputs: Sequence[HeadInput], global_weight: float, with_tiles: bool
    ) -> list[HeadOutput]:
        out: list[HeadOutput] = []
        for i in range(0, len(inputs), PREDICT_CHUNK):
            out.extend(HeadOutput(p, None) for p in self.proba(*pad_patches(inputs[i : i + PREDICT_CHUNK])))
        return out


# --------------------------------------------------------------------------- torch 学習
def _net(torch: Any, pool: str, n_layers: int, dim: int, n_classes: int) -> Any:
    nn = torch.nn
    f = torch.nn.functional

    def attend(q: Any, k: Any, v: Any, km: Any) -> Any:
        b, sq, e = q.shape
        dh = e // N_HEADS
        qh, kh, vh = (z.reshape(b, -1, N_HEADS, dh).transpose(1, 2) for z in (q, k, v))
        z = (qh @ kh.transpose(-1, -2)) / math.sqrt(dh)
        att = torch.softmax(z.masked_fill(~km[:, None, None, :], float("-inf")), dim=-1)
        return (att @ vh).transpose(1, 2).reshape(b, sq, e)

    class Block(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.lnq, self.lnkv = nn.LayerNorm(EMBED, eps=LN_EPS), nn.LayerNorm(EMBED, eps=LN_EPS)
            self.q, self.k, self.v, self.o = (nn.Linear(EMBED, EMBED) for _ in range(4))
            self.lns, self.lnf = nn.LayerNorm(EMBED, eps=LN_EPS), nn.LayerNorm(EMBED, eps=LN_EPS)
            self.qkv, self.so = nn.Linear(EMBED, 3 * EMBED), nn.Linear(EMBED, EMBED)
            self.fc1, self.fc2 = nn.Linear(EMBED, FFN), nn.Linear(FFN, EMBED)
            self.drop = nn.Dropout(DROPOUT)

        def forward(self, q: Any, u: Any, km: Any) -> Any:
            a, kv = self.lnq(q), self.lnkv(u)
            q = q + self.drop(self.o(attend(self.q(a), self.k(kv), self.v(kv), km)))
            a = self.lns(q)
            qs, ks, vs = self.qkv(a).split(EMBED, dim=-1)
            all_q = torch.ones(q.shape[:2], dtype=torch.bool, device=q.device)
            q = q + self.drop(self.so(attend(qs, ks, vs, all_q)))
            return q + self.drop(self.fc2(f.gelu(self.fc1(self.lnf(q)), approximate="tanh")))

    class Net(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.in_drop, self.drop = nn.Dropout(IN_DROPOUT), nn.Dropout(DROPOUT)
            self.register_buffer("cls_mean", torch.zeros(dim))  # 学習画像の CLS の統計（_train が入れる）
            self.register_buffer("cls_std", torch.ones(dim))
            self.ln_in = nn.LayerNorm(dim, eps=LN_EPS)
            self.inp = nn.Linear(dim, EMBED)
            self.ln = nn.LayerNorm(EMBED, eps=LN_EPS)
            self.out = nn.Linear(dim + EMBED, n_classes)
            if pool == "xattn":
                self.queries = nn.Parameter(torch.randn(N_QUERIES, EMBED) * 0.02)
                self.blocks = nn.ModuleList([Block() for _ in range(n_layers)])

        def forward(self, c: Any, tok: Any, m: Any) -> Any:
            u = self.inp(self.ln_in(self.in_drop(tok)))  # (B, P, E)
            if pool == "mean":
                mf = m[..., None].float()
                z = (u * mf).sum(1) / mf.sum(1)
            else:
                q = self.queries.expand(len(u), -1, -1)
                for blk in self.blocks:
                    q = blk(q, u, m)
                z = q.mean(1)
            c = (c - self.cls_mean) / self.cls_std
            return self.out(torch.cat([self.in_drop(c), self.drop(self.ln(z))], dim=1))

    return Net()


def to_weights(model: Any, pool: str, n_layers: int, n_classes: int) -> PatchHeadWeights:
    """torch のモデル（`_net`）の state_dict を numpy にして持つ。"""
    state = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    return PatchHeadWeights(pool, n_layers, int(state["cls_mean"].shape[0]), n_classes, state)


def _load_ahead(
    inputs: Sequence[HeadInput], batches: Sequence[np.ndarray]
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """バッチごとの (画像の番号, パッチ列, 有効位置) を順に返す。次のバッチは別スレッドで先に読む（先読みは1つ）。

    読み込みの例外は、そのバッチを受け取る所で送出する。
    """

    def load(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        _, tok, mask = pad_patches([inputs[int(j)] for j in b])
        return b, tok, mask

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="patch-load") as pool:
        ahead = pool.submit(load, batches[0]) if batches else None
        for b in batches[1:]:
            current, ahead = ahead, pool.submit(load, b)
            assert current is not None
            yield current.result()
        if ahead is not None:
            yield ahead.result()


def _train(
    torch: Any,
    device: str,
    kind: str,
    inputs: Sequence[HeadInput],
    y: np.ndarray,
    n_classes: int,
    epochs: int,
    seed: int,
    on_epoch: Callable[[], None] | None,
) -> PatchHeadWeights:
    pool, n_layers = PATCH_KINDS[kind]
    f = torch.nn.functional
    torch.manual_seed(seed)
    cls_all = torch.from_numpy(np.stack([_tokens(x)[0] for x in inputs])).to(device)  # (N, H)。小さいので先に載せる
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
    model = _net(torch, pool, n_layers, cls_all.shape[1], n_classes).to(device)
    model.cls_mean.copy_(cls_all.mean(dim=0))
    if len(cls_all) > 1:
        model.cls_std.copy_(cls_all.std(dim=0) + 1e-6)
    counts = torch.bincount(yt, minlength=n_classes).float()
    weight = (counts.sum() / (n_classes * counts.clamp(min=1.0))).sqrt() * (counts > 0)
    n = len(inputs)
    per_epoch = max(1, math.ceil(n / BATCH))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * per_epoch)
    gen = torch.Generator()  # 並びは CPU で決める（パッチを CPU のメモリマップから読むため）
    gen.manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen).numpy()
        for b, tok, mask in _load_ahead(inputs, [perm[i : i + BATCH] for i in range(0, n, BATCH)]):
            bt = torch.from_numpy(b).to(device)
            logits = model(cls_all[bt], torch.from_numpy(tok).to(device).float(), torch.from_numpy(mask).to(device))
            loss = f.cross_entropy(logits, yt[bt], weight=weight, label_smoothing=LABEL_SMOOTHING)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if on_epoch:
            on_epoch()  # 中止はここから AppError(JOB_CANCELLED) で抜ける
    model.eval()
    return to_weights(model, pool, n_layers, n_classes)


def fit_patch_head(
    kind: str,
    inputs: Sequence[HeadInput],
    y: np.ndarray,
    n_classes: int,
    *,
    epochs: int,
    seed: int = 0,
    on_epoch: Callable[[], None] | None = None,
    device: str | None = None,
) -> PatchImageHead:
    """画像ごとの入力（cls_vec と patches が必要）と画像のクラス番号 y で学習する。epochs は effective_epochs の値。

    device が None なら CUDA があれば CUDA。VRAM 不足のときは CPU でやり直す。
    """
    import torch

    if kind not in PATCH_KINDS:
        raise AppError("INTERNAL", f"unknown patch head: {kind}")
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        w = _train(torch, dev, kind, inputs, y, n_classes, epochs, seed, on_epoch)
    except torch.cuda.OutOfMemoryError:
        if dev == "cpu":
            raise
        log.warning("パッチ特徴のヘッドの学習で VRAM が不足したため、CPU でやり直す")
        torch.cuda.empty_cache()
        w = _train(torch, "cpu", kind, inputs, y, n_classes, epochs, seed, on_epoch)
    return PatchImageHead(kind, w)
