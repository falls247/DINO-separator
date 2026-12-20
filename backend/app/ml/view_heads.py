"""タイル統合ヘッド（TC、Issue #20 の比較実験）。全体ビューとタイルを画像1枚の入力として学習し、画像ごとに1つの確率を出す。

構成：全体＋0〜8 タイル（各 D 次元）→ 標準化 → 共有の Linear(D→EMBED)＋GELU → 統合 → Linear で分類。統合は次の 3 種類。
- "mean"：有効なビューの単純平均（学習する重みもビュー間の相互作用もない基準）
- "attn"：ゲート付き Attention MIL（Ilse et al. 2018。隠れ ATTN_HIDDEN）。ビューごとの重みで加重平均
- "mvt"：Multi-View Transformer（pre-LN、LAYERS 層、N_HEADS ヘッド）。集約用トークンの出力を使う。
  全体とタイルは種別の埋め込みで区別し、coords が真なら正規化したタイル座標（x0, y0, x1, y1。全体は 0,0,1,1）の
  埋め込みも足す

- 学習は画像単位（ビューを独立サンプルにしない）。交差エントロピー、ラベル平滑化 0.1、クラス重みは元画像の枚数で数える
- 可変長の入力は埋め草で揃え、有効位置のマスクで標準化の統計・平均・Attention・Transformer のキーから外す
- 成果物には numpy の重み（`ViewHeadWeights`）だけを入れる（torch のオブジェクトを pickle しない。旧版もそのまま読める）
- 推論：mean・attn は numpy（`ViewHeadWeights.image_proba`）。mvt は学習と同じ torch のモジュール（`_net`）を重みから
  組み直して使う（`from_weights`。CUDA があれば GPU、VRAM 不足なら CPU。eval・inference_mode、標準化と埋め草の扱いは
  `_train` と同じ）。組み直したモジュールは重みのインスタンスに持ち、pickle には入れない（`__getstate__`）。torch を
  import できなければ mvt の推論は MODEL_NOT_READY（numpy に黙って切り替えない）
- numpy の mvt の順伝播（`ViewHeadWeights._mvt`）は推論には使わず、torch と一致することを確かめる基準として残す。
  torch（`_net`）と numpy は同じ式を書く。変えたら両方を直す（`test_view_heads.py`）
- ビュー別の確率は出さない（`view_proba` は None）。このヘッドの版は「混在の疑い」を判定しない
- 学習画像全体の重み（global_weight）は使わない（統合の重みを学習する）
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.contracts.errors import AppError
from app.ml.heads import FEATURES_GLOBAL_TILES, HeadInput, HeadOutput
from app.ml.preprocess import tile_boxes

log = logging.getLogger(__name__)

# 種別（ClassifierArtifact.head）→ (統合, 座標を使うか)
VIEW_KINDS: dict[str, tuple[str, bool]] = {
    "view_mean": ("mean", False),
    "view_attn": ("attn", False),
    "view_mvt": ("mvt", False),
    "view_mvt_xy": ("mvt", True),
}
# タイル座標つきの特徴の形式。特徴ストアは座標を持たないので、PROVIDED_FEATURES には入れない（推論は MODEL_NOT_READY）
FEATURES_GLOBAL_TILES_BOXES = "global+tiles+boxes"

EMBED = 256
ATTN_HIDDEN = 128
LAYERS = 2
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
PREDICT_CHUNK = 256
LN_EPS = 1e-5
_GELU_C = math.sqrt(2.0 / math.pi)
_GLOBAL_BOX = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32)


def effective_epochs(n_images: int) -> int:
    per_epoch = max(1, math.ceil(n_images / BATCH))
    return max(EPOCHS, math.ceil(MIN_STEPS / per_epoch))


def train_steps(n_images: int) -> int:
    """n_images 枚で学習したときの更新回数。"""
    return effective_epochs(n_images) * max(1, math.ceil(n_images / BATCH))


def view_config(kind: str) -> dict[str, Any]:
    pool, coords = VIEW_KINDS[kind]
    cfg: dict[str, Any] = {
        "pool": pool,
        "coords": coords,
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
    if pool == "attn":
        cfg["attn_hidden"] = ATTN_HIDDEN
    if pool == "mvt":
        cfg.update({"layers": LAYERS, "heads": N_HEADS, "ffn": FFN})
    return cfg


def feature_format(kind: str) -> str:
    return FEATURES_GLOBAL_TILES_BOXES if VIEW_KINDS[kind][1] else FEATURES_GLOBAL_TILES


def normalized_tile_boxes(path: Path, tile_overlap: float, min_short_side: int) -> np.ndarray:
    """preprocess.tile_boxes と同じ格子を (T, 4) の [0, 1] 座標で返す（EXIF 回転後の大きさ。ヘッダーだけ読む）。"""
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112) in (5, 6, 7, 8):  # exif_transpose で縦横が入れ替わる向き
            w, h = h, w
    boxes = tile_boxes(w, h, tile_overlap, min_short_side)
    if not boxes:
        return np.zeros((0, 4), np.float32)
    return (np.asarray(boxes, dtype=np.float32) / np.array([w, h, w, h], dtype=np.float32)).astype(np.float32)


# --------------------------------------------------------------------------- numpy 推論
def _gelu(h: np.ndarray) -> np.ndarray:
    out: np.ndarray = 0.5 * h * (1.0 + np.tanh(_GELU_C * (h + 0.044715 * h**3)))
    return out


def _ln(x: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    out: np.ndarray = (x - mu) / np.sqrt(var + LN_EPS) * g + b
    return out


def _softmax_masked(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    z = np.where(mask, z, -np.inf)
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z) * mask
    out: np.ndarray = e / e.sum(axis=-1, keepdims=True)
    return out


@dataclass
class ViewHeadWeights:
    """学習済みの重み（float32）。`image_proba` は numpy だけで計算する。"""

    pool: str  # "mean" | "attn" | "mvt"
    coords: bool
    mean: np.ndarray  # (D,)
    std: np.ndarray  # (D,)
    w_in: np.ndarray  # (D, E)
    b_in: np.ndarray  # (E,)
    w_out: np.ndarray  # (E, K)
    b_out: np.ndarray  # (K,)
    # attn
    att_v: np.ndarray | None = None  # (E, A)
    att_bv: np.ndarray | None = None
    att_u: np.ndarray | None = None  # (E, A)
    att_bu: np.ndarray | None = None
    att_w: np.ndarray | None = None  # (A,)
    att_bw: float = 0.0
    # mvt
    cls: np.ndarray | None = None  # (E,)
    type_emb: np.ndarray | None = None  # (2, E)。0 が全体、1 がタイル
    w_xy: np.ndarray | None = None  # (4, E)
    b_xy: np.ndarray | None = None  # (E,)
    layers: list[dict[str, np.ndarray]] = field(default_factory=list)
    ln_g: np.ndarray | None = None
    ln_b: np.ndarray | None = None
    # mvt の推論用に組み直した torch のモジュール（_TorchForward）。保存しない。項目のない旧版はクラスの既定値 None を読む
    _torch: Any = field(default=None, init=False, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_torch", None)  # torch のオブジェクト（CUDA のテンソルを含む）を成果物に入れない
        return state

    @property
    def n_classes(self) -> int:
        return int(self.b_out.shape[0])

    def image_proba(self, x: np.ndarray, mask: np.ndarray, boxes: np.ndarray | None = None) -> np.ndarray:
        """numpy の順伝播。x: (B, V, D)（位置 0 が全体）、mask: (B, V) の有効位置、boxes: (B, V, 4)。形状 (B, K) の確率。

        mvt は推論に使わない（`ViewImageHead` が torch で計算する）。torch との一致を確かめる基準。
        """
        m = np.asarray(mask, dtype=bool)
        xs = (np.asarray(x, dtype=np.float32) - self.mean) / self.std
        h = _gelu(xs @ self.w_in + self.b_in)  # (B, V, E)
        if self.pool == "mean":
            mf = m[..., None].astype(np.float32)
            z = (h * mf).sum(axis=1) / mf.sum(axis=1)
        elif self.pool == "attn":
            assert self.att_v is not None and self.att_u is not None and self.att_w is not None
            gate = np.tanh(h @ self.att_v + self.att_bv) * (1.0 / (1.0 + np.exp(-(h @ self.att_u + self.att_bu))))
            a = _softmax_masked(gate @ self.att_w + self.att_bw, m)  # (B, V)
            z = (a[..., None] * h).sum(axis=1)
        else:
            z = self._mvt(h, m, boxes)
        logits = (z @ self.w_out + self.b_out).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        e = np.exp(logits)
        out: np.ndarray = e / e.sum(axis=1, keepdims=True)
        return out

    def _mvt(self, h: np.ndarray, m: np.ndarray, boxes: np.ndarray | None) -> np.ndarray:
        assert self.type_emb is not None and self.cls is not None and self.ln_g is not None and self.ln_b is not None
        b, v, e = h.shape
        typ = np.ones(v, dtype=np.int64)
        typ[0] = 0
        h = h + self.type_emb[typ]
        if self.coords:
            assert boxes is not None and self.w_xy is not None and self.b_xy is not None
            h = h + np.asarray(boxes, dtype=np.float32) @ self.w_xy + self.b_xy
        t = np.concatenate([np.broadcast_to(self.cls, (b, 1, e)), h], axis=1)  # (B, 1 + V, E)
        km = np.concatenate([np.ones((b, 1), bool), m], axis=1)  # キーの有効位置
        dh = e // N_HEADS
        for ly in self.layers:
            u = _ln(t, ly["ln1_g"], ly["ln1_b"])
            qkv = u @ ly["w_qkv"] + ly["b_qkv"]  # (B, S, 3E)
            q, k, val = (qkv[..., i * e : (i + 1) * e].reshape(b, -1, N_HEADS, dh).transpose(0, 2, 1, 3) for i in range(3))
            att = _softmax_masked(q @ k.transpose(0, 1, 3, 2) / math.sqrt(dh), km[:, None, None, :])
            o = (att @ val).transpose(0, 2, 1, 3).reshape(b, -1, e)
            t = t + o @ ly["w_o"] + ly["b_o"]
            u = _ln(t, ly["ln2_g"], ly["ln2_b"])
            t = t + _gelu(u @ ly["w_1"] + ly["b_1"]) @ ly["w_2"] + ly["b_2"]
        out: np.ndarray = _ln(t[:, 0], self.ln_g, self.ln_b)
        return out


def pad_views(inputs: Sequence[HeadInput], with_tiles: bool, coords: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """画像ごとのビューを (B, V, D) に揃え、有効位置 (B, V) と座標 (B, V, 4) を返す。with_tiles が偽なら全体だけ。"""
    rows = [x.rows() if with_tiles else x.rows()[:1] for x in inputs]
    vmax = max(len(r) for r in rows)
    d = rows[0].shape[1]
    x = np.zeros((len(rows), vmax, d), np.float32)
    mask = np.zeros((len(rows), vmax), bool)
    boxes = np.zeros((len(rows), vmax, 4), np.float32) if coords else None
    for i, (r, inp) in enumerate(zip(rows, inputs, strict=True)):
        x[i, : len(r)] = r
        mask[i, : len(r)] = True
        if boxes is not None:
            boxes[i, 0] = _GLOBAL_BOX
            if len(r) > 1:
                tb = inp.tile_boxes
                if tb is None or len(tb) != len(r) - 1:
                    raise AppError("MODEL_NOT_READY", "tile coordinates are required by this model")
                boxes[i, 1 : len(r)] = tb
    return x, mask, boxes


class ViewImageHead:
    """ViewHeadWeights を ClassifierHead として使う。ビュー別の確率は出さない（混在の疑いを判定しない）。

    mvt は torch で推論する。device が None なら CUDA があれば CUDA。
    """

    def __init__(self, kind: str, weights: ViewHeadWeights, device: str | None = None) -> None:
        self.kind = kind
        self.weights = weights
        self.feature_format = feature_format(kind)
        self.device = device

    def _proba(self, x: np.ndarray, mask: np.ndarray, boxes: np.ndarray | None) -> np.ndarray:
        if self.weights.pool != "mvt":
            return self.weights.image_proba(x, mask, boxes)
        fw = _torch_forward(self.weights, self.device)
        try:
            return fw.proba(x, mask, boxes)
        except fw.torch.cuda.OutOfMemoryError:
            if fw.device == "cpu":
                raise
            log.warning("タイル統合ヘッドの推論で VRAM が不足したため、以降は CPU で計算する")
            fw.torch.cuda.empty_cache()
            return _torch_forward(self.weights, "cpu").proba(x, mask, boxes)

    def predict_images(
        self, inputs: Sequence[HeadInput], global_weight: float, with_tiles: bool
    ) -> list[HeadOutput]:
        out: list[HeadOutput] = []
        for i in range(0, len(inputs), PREDICT_CHUNK):
            chunk = inputs[i : i + PREDICT_CHUNK]
            x, mask, boxes = pad_views(chunk, with_tiles, self.weights.coords)
            for p in self._proba(x, mask, boxes):
                out.append(HeadOutput(p, None))
        return out


# --------------------------------------------------------------------------- torch（学習と mvt の推論）
def _net(torch: Any, pool: str, coords: bool, dim: int, n_classes: int) -> Any:
    nn = torch.nn
    f = torch.nn.functional

    class Block(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(EMBED, eps=LN_EPS), nn.LayerNorm(EMBED, eps=LN_EPS)
            self.qkv, self.o = nn.Linear(EMBED, 3 * EMBED), nn.Linear(EMBED, EMBED)
            self.fc1, self.fc2 = nn.Linear(EMBED, FFN), nn.Linear(FFN, EMBED)
            self.drop = nn.Dropout(DROPOUT)

        def forward(self, t: Any, km: Any) -> Any:
            b, s, e = t.shape
            dh = e // N_HEADS
            q, k, v = (
                z.reshape(b, s, N_HEADS, dh).transpose(1, 2) for z in self.qkv(self.ln1(t)).split(e, dim=-1)
            )
            z = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
            att = torch.softmax(z.masked_fill(~km[:, None, None, :], float("-inf")), dim=-1)
            o = (att @ v).transpose(1, 2).reshape(b, s, e)
            t = t + self.drop(self.o(o))
            return t + self.drop(self.fc2(f.gelu(self.fc1(self.ln2(t)), approximate="tanh")))

    class Net(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.in_drop, self.drop = nn.Dropout(IN_DROPOUT), nn.Dropout(DROPOUT)
            self.inp = nn.Linear(dim, EMBED)
            self.out = nn.Linear(EMBED, n_classes)
            if pool == "attn":
                self.att_v, self.att_u = nn.Linear(EMBED, ATTN_HIDDEN), nn.Linear(EMBED, ATTN_HIDDEN)
                self.att_w = nn.Linear(ATTN_HIDDEN, 1)
            if pool == "mvt":
                self.cls = nn.Parameter(torch.randn(EMBED) * 0.02)
                self.type_emb = nn.Parameter(torch.randn(2, EMBED) * 0.02)
                if coords:
                    self.xy = nn.Linear(4, EMBED)
                self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
                self.ln = nn.LayerNorm(EMBED, eps=LN_EPS)

        def forward(self, x: Any, m: Any, boxes: Any = None) -> Any:
            h = self.drop(f.gelu(self.inp(self.in_drop(x)), approximate="tanh"))  # (B, V, E)
            if pool == "mean":
                mf = m[..., None].float()
                z = (h * mf).sum(1) / mf.sum(1)
            elif pool == "attn":
                a = self.att_w(torch.tanh(self.att_v(h)) * torch.sigmoid(self.att_u(h)))[..., 0]
                a = torch.softmax(a.masked_fill(~m, float("-inf")), dim=1)
                z = (a[..., None] * h).sum(1)
            else:
                b, v, _ = h.shape
                typ = torch.ones(v, dtype=torch.long, device=h.device)
                typ[0] = 0
                h = h + self.type_emb[typ]
                if coords:
                    h = h + self.xy(boxes)
                t = torch.cat([self.cls.expand(b, 1, EMBED), h], dim=1)
                km = torch.cat([torch.ones(b, 1, dtype=torch.bool, device=m.device), m], dim=1)
                for blk in self.blocks:
                    t = blk(t, km)
                z = self.ln(t[:, 0])
            return self.out(self.drop(z))

    return Net()


def from_weights(torch: Any, w: ViewHeadWeights) -> Any:
    """numpy の重みから `_net` を組み直す（`to_weights` の逆）。キーの過不足は load_state_dict が例外にする。"""

    def t(a: np.ndarray | None, transpose: bool = False) -> Any:
        assert a is not None
        arr = np.asarray(a, dtype=np.float32)
        return torch.tensor(arr.T if transpose else arr)

    sd: dict[str, Any] = {
        "inp.weight": t(w.w_in, True),
        "inp.bias": t(w.b_in),
        "out.weight": t(w.w_out, True),
        "out.bias": t(w.b_out),
    }
    if w.pool == "attn":
        sd.update(
            {
                "att_v.weight": t(w.att_v, True),
                "att_v.bias": t(w.att_bv),
                "att_u.weight": t(w.att_u, True),
                "att_u.bias": t(w.att_bu),
                "att_w.weight": t(w.att_w)[None, :],
                "att_w.bias": torch.tensor([w.att_bw], dtype=torch.float32),
            }
        )
    if w.pool == "mvt":
        sd.update({"cls": t(w.cls), "type_emb": t(w.type_emb), "ln.weight": t(w.ln_g), "ln.bias": t(w.ln_b)})
        if w.coords:
            sd.update({"xy.weight": t(w.w_xy, True), "xy.bias": t(w.b_xy)})
        for i, ly in enumerate(w.layers):
            p = f"blocks.{i}."
            for ln in ("ln1", "ln2"):
                sd[f"{p}{ln}.weight"], sd[f"{p}{ln}.bias"] = t(ly[f"{ln}_g"]), t(ly[f"{ln}_b"])
            for mod, key in (("qkv", "qkv"), ("o", "o"), ("fc1", "1"), ("fc2", "2")):
                sd[f"{p}{mod}.weight"], sd[f"{p}{mod}.bias"] = t(ly[f"w_{key}"], True), t(ly[f"b_{key}"])
    model = _net(torch, w.pool, w.coords, int(w.w_in.shape[0]), w.n_classes)
    model.load_state_dict(sd, strict=True)
    return model.eval()


class _TorchForward:
    """推論用に組み直したモジュールと標準化の統計（device 上）。順伝播は学習（`_train`）と同じ入力の作り方をする。"""

    def __init__(self, torch: Any, w: ViewHeadWeights, device: str) -> None:
        self.torch = torch
        self.device = device
        self.model = from_weights(torch, w).to(device)
        self.mean = torch.tensor(np.asarray(w.mean, dtype=np.float32), device=device)
        self.std = torch.tensor(np.asarray(w.std, dtype=np.float32), device=device)

    def proba(self, x: np.ndarray, mask: np.ndarray, boxes: np.ndarray | None) -> np.ndarray:
        torch = self.torch
        with torch.inference_mode():
            xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
            mt = torch.from_numpy(np.ascontiguousarray(mask, dtype=bool)).to(self.device)
            bt = (
                torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)).to(self.device)
                if boxes is not None
                else None
            )
            xt = torch.where(mt[..., None], (xt - self.mean) / self.std, torch.zeros_like(xt))  # 埋め草は 0（_train と同じ）
            logits = self.model(xt, mt, bt)
            out: np.ndarray = torch.softmax(logits.double(), dim=1).cpu().numpy()
        return out


def _import_torch() -> Any:
    try:
        import torch
    except Exception as e:  # 未導入のほか、壊れた導入（共有ライブラリの読み込み失敗など）も同じ扱い
        raise AppError("MODEL_NOT_READY", "torch is required to run this model (install the ml dependency group)") from e
    return torch


def _torch_forward(w: ViewHeadWeights, device: str | None) -> _TorchForward:
    """重みのインスタンスに持つ推論用モジュール。なければ組み直す。device を指定して違えば作り直す。"""
    fw: _TorchForward | None = w._torch
    if fw is None or (device is not None and fw.device != device):
        torch = _import_torch()
        fw = _TorchForward(torch, w, device or ("cuda" if torch.cuda.is_available() else "cpu"))
        w._torch = fw
    return fw


def _arr(t: Any) -> np.ndarray:
    out: np.ndarray = t.detach().float().cpu().numpy()
    return out


def to_weights(model: Any, pool: str, coords: bool, mean: Any, std: Any) -> ViewHeadWeights:
    """torch のモデル（`_net`）から numpy の重みを取り出す。"""
    w = ViewHeadWeights(
        pool=pool,
        coords=coords,
        mean=_arr(mean),
        std=_arr(std),
        w_in=_arr(model.inp.weight).T.copy(),
        b_in=_arr(model.inp.bias),
        w_out=_arr(model.out.weight).T.copy(),
        b_out=_arr(model.out.bias),
    )
    if pool == "attn":
        w.att_v, w.att_bv = _arr(model.att_v.weight).T.copy(), _arr(model.att_v.bias)
        w.att_u, w.att_bu = _arr(model.att_u.weight).T.copy(), _arr(model.att_u.bias)
        w.att_w, w.att_bw = _arr(model.att_w.weight)[0].copy(), float(_arr(model.att_w.bias)[0])
    if pool == "mvt":
        w.cls, w.type_emb = _arr(model.cls), _arr(model.type_emb)
        if coords:
            w.w_xy, w.b_xy = _arr(model.xy.weight).T.copy(), _arr(model.xy.bias)
        w.layers = [
            {
                "ln1_g": _arr(b.ln1.weight),
                "ln1_b": _arr(b.ln1.bias),
                "w_qkv": _arr(b.qkv.weight).T.copy(),
                "b_qkv": _arr(b.qkv.bias),
                "w_o": _arr(b.o.weight).T.copy(),
                "b_o": _arr(b.o.bias),
                "ln2_g": _arr(b.ln2.weight),
                "ln2_b": _arr(b.ln2.bias),
                "w_1": _arr(b.fc1.weight).T.copy(),
                "b_1": _arr(b.fc1.bias),
                "w_2": _arr(b.fc2.weight).T.copy(),
                "b_2": _arr(b.fc2.bias),
            }
            for b in model.blocks
        ]
        w.ln_g, w.ln_b = _arr(model.ln.weight), _arr(model.ln.bias)
    return w


def _train(
    torch: Any,
    device: str,
    kind: str,
    x: np.ndarray,
    mask: np.ndarray,
    boxes: np.ndarray | None,
    y: np.ndarray,
    n_classes: int,
    epochs: int,
    seed: int,
    on_epoch: Callable[[], None] | None,
) -> ViewHeadWeights:
    pool, coords = VIEW_KINDS[kind]
    f = torch.nn.functional
    torch.manual_seed(seed)
    xt = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(device)
    mt = torch.from_numpy(np.asarray(mask, dtype=bool)).to(device)
    bt = torch.from_numpy(np.ascontiguousarray(boxes, dtype=np.float32)).to(device) if boxes is not None else None
    yt = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
    valid = xt[mt]  # (有効なビューの数, D)。埋め草は標準化の統計に入れない
    mean = valid.mean(dim=0)
    std = valid.std(dim=0) + 1e-6 if len(valid) > 1 else torch.ones_like(mean)
    xt = torch.where(mt[..., None], (xt - mean) / std, torch.zeros_like(xt))
    model = _net(torch, pool, coords, xt.shape[2], n_classes).to(device)
    # クラス重みは元画像の枚数の逆頻度の平方根。学習データにないクラスは 0（mlp_head と同じ理由）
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
            mb = mt[b]
            vmax = int(mb.sum(dim=1).max())  # バッチ内の最大ビュー数まで切り詰める（埋め草はマスクで無視される）
            logits = model(xt[b, :vmax], mb[:, :vmax], bt[b, :vmax] if bt is not None else None)
            loss = f.cross_entropy(logits, yt[b], weight=weight, label_smoothing=LABEL_SMOOTHING)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        if on_epoch:
            on_epoch()  # 中止はここから AppError(JOB_CANCELLED) で抜ける
    model.eval()
    return to_weights(model, pool, coords, mean, std)


def fit_view_head(
    kind: str,
    inputs: Sequence[HeadInput],
    y: np.ndarray,
    n_classes: int,
    *,
    with_tiles: bool,
    epochs: int,
    seed: int = 0,
    on_epoch: Callable[[], None] | None = None,
    device: str | None = None,
) -> ViewImageHead:
    """画像ごとの入力と画像のクラス番号 y で学習する。epochs は effective_epochs の値を渡す。

    device が None なら CUDA があれば CUDA。VRAM 不足のときは CPU でやり直す。
    """
    import torch

    if kind not in VIEW_KINDS:
        raise AppError("INTERNAL", f"unknown view head: {kind}")
    x, mask, boxes = pad_views(inputs, with_tiles, VIEW_KINDS[kind][1])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        w = _train(torch, dev, kind, x, mask, boxes, y, n_classes, epochs, seed, on_epoch)
    except torch.cuda.OutOfMemoryError:
        if dev == "cpu":
            raise
        log.warning("タイル統合ヘッドの学習で VRAM が不足したため、CPU でやり直す")
        torch.cuda.empty_cache()
        w = _train(torch, "cpu", kind, x, mask, boxes, y, n_classes, epochs, seed, on_epoch)
    return ViewImageHead(kind, w)
