"""全ビューのパッチを使う階層型分類の実験用部品。"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.contracts.errors import AppError
from app.ml.heads import FEATURES_VIEW_PATCHES, HeadInput, HeadOutput

log = logging.getLogger(__name__)

HIERARCHICAL_KINDS = {
    "hierarchical": (4, False),
    "hierarchical_1": (1, False),
    "hierarchical_mean": (4, True),
}

EMBED = 256
N_HEADS = 4
FFN = 512
LAYERS = 2
DROPOUT = 0.1
LR = 1e-3
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.1
BATCH = 32
EPOCHS = 30
MIN_STEPS = 600
PREDICT_CHUNK = 32


def effective_epochs(n_images: int) -> int:
    per_epoch = max(1, math.ceil(n_images / BATCH))
    return max(EPOCHS, math.ceil(MIN_STEPS / per_epoch))


def train_steps(n_images: int) -> int:
    return effective_epochs(n_images) * max(1, math.ceil(n_images / BATCH))


def hierarchical_config(kind: str) -> dict[str, Any]:
    queries, mean_views = HIERARCHICAL_KINDS[kind]
    return {
        "queries": queries,
        "mean_views": mean_views,
        "embed": EMBED,
        "heads": N_HEADS,
        "ffn": FFN,
        "layers": LAYERS,
        "dropout": DROPOUT,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "label_smoothing": LABEL_SMOOTHING,
        "batch_images": BATCH,
        "epochs": EPOCHS,
        "min_steps": MIN_STEPS,
    }


@dataclass(frozen=True)
class HierarchicalFeatures:
    patches: tuple[np.ndarray, ...]
    boxes: np.ndarray

    def __post_init__(self) -> None:
        if not self.patches or self.boxes.shape != (len(self.patches), 4):
            raise ValueError("ビューと座標の数が一致しない")
        dimensions = {patch.shape[-1] for patch in self.patches if patch.ndim == 2 and len(patch)}
        if len(dimensions) != 1 or any(patch.ndim != 2 or not len(patch) for patch in self.patches):
            raise ValueError("パッチは同じ次元の空でない行列である必要がある")
        if not np.isfinite(self.boxes).all() or any(
            not np.isfinite(patch).all() for patch in self.patches
        ):
            raise ValueError("特徴に NaN/Inf が含まれる")


class HierarchicalCache:
    def __init__(self, root: Path, signature: str) -> None:
        self.root = root / hashlib.sha256(signature.encode()).hexdigest()

    def _path(self, sha256: str) -> Path:
        if len(sha256) != 64 or any(char not in "0123456789abcdef" for char in sha256):
            raise ValueError("不正な画像ハッシュ")
        return self.root / f"{sha256}.npz"

    def save(self, sha256: str, features: HierarchicalFeatures) -> None:
        path = self._path(sha256)
        self.root.mkdir(parents=True, exist_ok=True)
        lengths = np.asarray([len(patch) for patch in features.patches], dtype=np.int64)
        with tempfile.NamedTemporaryFile(dir=self.root, suffix=".npz", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                np.savez(
                    handle,
                    patches=np.concatenate(features.patches).astype(np.float16),
                    lengths=lengths,
                    boxes=np.asarray(features.boxes, dtype=np.float32),
                )
                handle.flush()
                os.fsync(handle.fileno())
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    def load(self, sha256: str) -> HierarchicalFeatures | None:
        path = self._path(sha256)
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as data:
            patches = data["patches"]
            lengths = data["lengths"]
            boxes = data["boxes"]
        if lengths.ndim != 1 or np.any(lengths <= 0) or int(lengths.sum()) != len(patches):
            raise ValueError("キャッシュのパッチ長が不正")
        offsets = np.cumsum(lengths)[:-1]
        return HierarchicalFeatures(tuple(np.split(patches, offsets)), boxes)


def feature_signature(model_id: str, preprocess: str, grid: int) -> str:
    if grid < 0:
        raise ValueError("格子サイズは0以上")
    return json.dumps(
        {
            "format": "hierarchical-v1",
            "model": model_id,
            "preprocess": preprocess,
            "grid": grid,
            "dtype": "float16",
        },
        sort_keys=True,
        ensure_ascii=True,
    )


def pad_features(
    features: Sequence[HierarchicalFeatures],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not features:
        raise ValueError("画像がない")
    n_views = max(len(item.patches) for item in features)
    n_patches = max(len(patch) for item in features for patch in item.patches)
    dim = features[0].patches[0].shape[1]
    tokens = np.zeros((len(features), n_views, n_patches, dim), dtype=np.float16)
    patch_mask = np.zeros((len(features), n_views, n_patches), dtype=bool)
    view_mask = np.zeros((len(features), n_views), dtype=bool)
    boxes = np.zeros((len(features), n_views, 4), dtype=np.float32)
    for index, item in enumerate(features):
        if item.patches[0].shape[1] != dim:
            raise ValueError("画像間の特徴次元が異なる")
        for view, patch in enumerate(item.patches):
            tokens[index, view, : len(patch)] = patch
            patch_mask[index, view, : len(patch)] = True
            view_mask[index, view] = True
        boxes[index, : len(item.patches)] = item.boxes
    return tokens, patch_mask, view_mask, boxes


def _load_ahead(
    pool: ThreadPoolExecutor,
    samples: Sequence[HierarchicalFeatures],
    batches: Sequence[np.ndarray],
    stage: Callable[[tuple[np.ndarray, ...]], tuple[Any, ...]],
) -> Generator[tuple[np.ndarray, tuple[Any, ...]], None, None]:
    def load(indices: np.ndarray) -> tuple[Any, ...]:
        tokens, patch_mask, view_mask, boxes = pad_features([samples[int(i)] for i in indices])
        # 有効ビューの位置を CPU で確定し、GPU 上のブール添字による同期を避ける。
        return stage((tokens, patch_mask, view_mask, boxes, np.flatnonzero(view_mask)))

    if len(batches) <= 1:
        for indices in batches:
            yield indices, load(indices)
        return

    pending = pool.submit(load, batches[0])
    try:
        for offset, indices in enumerate(batches):
            arrays = pending.result()
            if offset + 1 < len(batches):
                pending = pool.submit(load, batches[offset + 1])
            yield indices, arrays
    finally:
        pending.cancel()


def _use_bf16(torch: Any, device: str) -> bool:
    if torch.device(device).type != "cuda":
        return False
    with torch.cuda.device(device):
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))


def _autocast(torch: Any, device: str, bf16: bool) -> Any:
    if bf16:
        with torch.cuda.device(device):
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def _stage_batch(torch: Any, arrays: tuple[np.ndarray, ...], device: str) -> tuple[Any, ...]:
    tensors = tuple(torch.from_numpy(array) for array in arrays)
    if torch.device(device).type == "cuda":
        try:
            return tuple(tensor.pin_memory() for tensor in tensors)
        except torch.cuda.OutOfMemoryError:
            log.warning("階層型ヘッドのピン留めメモリが不足したため、通常のメモリで転送する")
    return tensors


def _to_device(tensor: Any, device: str) -> Any:
    return tensor.to(device, non_blocking=device.startswith("cuda") and tensor.is_pinned())


def make_model(
    torch: Any, dim: int, classes: int, queries: int = 4, mean_views: bool = False
) -> Any:
    if queries not in (1, 4):
        raise ValueError("局所トークン数は1または4")
    nn = torch.nn

    class Model(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.projection = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, EMBED))
            self.queries = nn.Parameter(torch.randn(queries, EMBED) * 0.02)
            self.local = nn.MultiheadAttention(EMBED, N_HEADS, dropout=DROPOUT, batch_first=True)
            self.kind = nn.Embedding(2, EMBED)
            self.position = nn.Linear(4, EMBED)
            self.summary = nn.Parameter(torch.randn(1, 1, EMBED) * 0.02)
            layer = nn.TransformerEncoderLayer(
                EMBED, N_HEADS, FFN, dropout=DROPOUT, batch_first=True
            )
            self.global_encoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False)
            self.classifier = nn.Linear(EMBED, classes)

        def forward(
            self, tokens: Any, patch_mask: Any, view_mask: Any, boxes: Any, valid: Any = None
        ) -> Any:
            batch, views, patches, _ = tokens.shape
            if valid is None:
                valid = view_mask.reshape(-1).nonzero(as_tuple=True)[0]
            flat_tokens = tokens.reshape(batch * views, patches, dim).index_select(0, valid)
            flat_mask = patch_mask.reshape(batch * views, patches).index_select(0, valid)
            embedded = self.projection(flat_tokens.float())
            query = self.queries.unsqueeze(0).expand(len(embedded), -1, -1)
            local, _ = self.local(
                query, embedded, embedded, key_padding_mask=~flat_mask, need_weights=False
            )
            packed = local.new_zeros((batch * views, queries, EMBED)).index_copy_(0, valid, local)
            packed = packed.reshape(batch, views, queries, EMBED)
            kinds = torch.ones((batch, views), dtype=torch.long, device=tokens.device)
            kinds[:, 0] = 0
            packed = packed + self.kind(kinds).unsqueeze(2) + self.position(boxes).unsqueeze(2)
            if mean_views:
                mask = view_mask[:, :, None, None]
                result = (packed * mask).sum((1, 2)) / (view_mask.sum(1, keepdim=True) * queries)
            else:
                sequence = packed.reshape(batch, views * queries, EMBED)
                sequence = torch.cat((self.summary.expand(batch, -1, -1), sequence), dim=1)
                mask = torch.cat(
                    (
                        torch.ones((batch, 1), dtype=torch.bool, device=tokens.device),
                        view_mask.repeat_interleave(queries, dim=1),
                    ),
                    dim=1,
                )
                result = self.global_encoder(sequence, src_key_padding_mask=~mask)[:, 0]
            return self.classifier(result)

    return Model()


@dataclass(frozen=True)
class HierarchicalWeights:
    dim: int
    classes: int
    queries: int
    mean_views: bool
    state: dict[str, np.ndarray]


def model_weights(
    model: Any, dim: int, classes: int, queries: int, mean_views: bool
) -> HierarchicalWeights:
    state = {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}
    return HierarchicalWeights(dim, classes, queries, mean_views, state)


class HierarchicalImageHead:
    feature_format = FEATURES_VIEW_PATCHES

    def __init__(self, kind: str, weights: HierarchicalWeights, device: str | None = None) -> None:
        self.kind = kind
        self.weights = weights
        self.device = device
        self._dev = "cpu"
        self._model: Any = None

    def _net(self) -> tuple[Any, Any]:
        try:
            import torch
        except Exception as e:
            raise AppError("MODEL_NOT_READY", "torch is required to run this model") from e
        if self._model is None:
            weights = self.weights
            model = make_model(
                torch, weights.dim, weights.classes, weights.queries, weights.mean_views
            )
            model.load_state_dict(
                {key: torch.from_numpy(np.asarray(value)) for key, value in weights.state.items()}
            )
            self._dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
            try:
                model.to(self._dev)
            except torch.cuda.OutOfMemoryError:
                if torch.device(self._dev).type != "cuda":
                    raise
            else:
                self._model = model.eval()
                return torch, self._model
            log.warning("階層型ヘッドの配置で VRAM が不足したため、CPU で推論する")
            self._dev = "cpu"
            self._model = model.to(self._dev).eval()
            torch.cuda.empty_cache()
        return torch, self._model

    def predict_images(
        self, inputs: Sequence[HeadInput], global_weight: float, with_tiles: bool
    ) -> list[HeadOutput]:
        if not inputs:
            return []
        samples: list[HierarchicalFeatures] = []
        for item in inputs:
            if not item.patches:
                raise AppError("MODEL_NOT_READY", "view patch features are required")
            count = len(item.patches) if with_tiles else 1
            if count != (1 + len(item.tile_vecs) if with_tiles else 1):
                raise AppError("MODEL_NOT_READY", "view and patch counts differ")
            if count > 1 and (item.tile_boxes is None or len(item.tile_boxes) != count - 1):
                raise AppError("MODEL_NOT_READY", "tile coordinates are required")
            if item.patch_mask is not None and len(item.patch_mask) < count:
                raise AppError("MODEL_NOT_READY", "patch mask count differs")
            patches = tuple(
                np.asarray(patch).reshape(-1, patch.shape[-1]) for patch in item.patches[:count]
            )
            if item.patch_mask is not None:
                patches = tuple(
                    patch[np.asarray(mask, dtype=bool).reshape(-1)]
                    for patch, mask in zip(patches, item.patch_mask[:count], strict=True)
                )
            boxes = np.array([[0, 0, 1, 1]], dtype=np.float32)
            if count > 1:
                assert item.tile_boxes is not None
                boxes = np.vstack((boxes, item.tile_boxes))
            try:
                sample = HierarchicalFeatures(patches, boxes)
            except ValueError as exc:
                raise AppError("MODEL_NOT_READY", str(exc)) from exc
            samples.append(sample)
        torch, model = self._net()
        bf16 = _use_bf16(torch, self._dev)
        outputs: list[HeadOutput] = []
        order = np.arange(len(samples))
        batches = [
            order[start : start + PREDICT_CHUNK] for start in range(0, len(samples), PREDICT_CHUNK)
        ]

        def run(batch: tuple[Any, ...]) -> np.ndarray:
            with torch.inference_mode():
                with _autocast(torch, self._dev, bf16):
                    logits = model(*(_to_device(tensor, self._dev) for tensor in batch))
                probability: np.ndarray = torch.softmax(logits.double(), dim=1).cpu().numpy()
                return probability

        def stage(arrays: tuple[np.ndarray, ...]) -> tuple[Any, ...]:
            return _stage_batch(torch, arrays, self._dev)

        with (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="hierarchical-load") as pool,
            closing(_load_ahead(pool, samples, batches, stage)) as loaded,
        ):
            for _, arrays in loaded:
                try:
                    probs = run(arrays)
                except torch.cuda.OutOfMemoryError:
                    if torch.device(self._dev).type != "cuda":
                        raise
                else:
                    outputs.extend(HeadOutput(p, None) for p in probs)
                    continue
                log.warning("階層型ヘッドの推論で VRAM が不足したため、CPU で続ける")
                self._dev = "cpu"
                model.to("cpu")
                torch.cuda.empty_cache()
                bf16 = False
                outputs.extend(HeadOutput(p, None) for p in run(arrays))
        return outputs


def _train_hierarchical(
    torch: Any,
    device: str,
    kind: str,
    samples: Sequence[HierarchicalFeatures],
    labels: np.ndarray,
    classes: int,
    epochs: int,
    seed: int,
    on_epoch: Callable[[], None] | None,
) -> HierarchicalWeights:
    queries, mean_views = HIERARCHICAL_KINDS[kind]
    dim = samples[0].patches[0].shape[-1]
    torch.manual_seed(seed)
    model = make_model(torch, dim, classes, queries, mean_views).to(device).train()
    bf16 = _use_bf16(torch, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    per_epoch = max(1, math.ceil(len(samples) / BATCH))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LR, total_steps=epochs * per_epoch
    )
    counts = np.bincount(labels, minlength=classes)
    weights = np.sqrt(len(labels) / (classes * np.maximum(counts, 1))) * (counts > 0)
    weight = torch.tensor(weights, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)

    def stage(arrays: tuple[np.ndarray, ...]) -> tuple[Any, ...]:
        return _stage_batch(torch, arrays, device)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="hierarchical-load") as pool:
        for _ in range(epochs):
            order = rng.permutation(len(samples))
            batches = [order[start : start + BATCH] for start in range(0, len(order), BATCH)]
            with closing(_load_ahead(pool, samples, batches, stage)) as loaded:
                for indices, batch in loaded:
                    optimizer.zero_grad()
                    (target_cpu,) = stage((np.asarray(labels[indices], dtype=np.int64),))
                    target = _to_device(target_cpu, device)
                    with _autocast(torch, device, bf16):
                        logits = model(*(_to_device(tensor, device) for tensor in batch))
                        loss = torch.nn.functional.cross_entropy(
                            logits, target, weight=weight, label_smoothing=LABEL_SMOOTHING
                        )
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
            if on_epoch is not None:
                on_epoch()
    model.eval()
    return model_weights(model, dim, classes, queries, mean_views)


def fit_hierarchical_head(
    kind: str,
    inputs: Sequence[HeadInput],
    labels: np.ndarray,
    classes: int,
    *,
    epochs: int,
    seed: int = 0,
    on_epoch: Callable[[], None] | None = None,
    device: str | None = None,
) -> HierarchicalImageHead:
    import torch

    if kind not in HIERARCHICAL_KINDS:
        raise AppError("INTERNAL", f"unknown hierarchical head: {kind}")
    if not inputs:
        raise AppError("JOB_FAILED", "view patches are required")
    samples = []
    for item in inputs:
        if not item.patches or item.tile_boxes is None:
            raise AppError("JOB_FAILED", "view patches and tile coordinates are required")
        if len(item.patches) != len(item.tile_boxes) + 1:
            raise AppError("JOB_FAILED", "view and patch counts differ")
        boxes = np.vstack((np.array([[0, 0, 1, 1]], dtype=np.float32), item.tile_boxes))
        try:
            samples.append(HierarchicalFeatures(tuple(item.patches), boxes))
        except ValueError as exc:
            raise AppError("JOB_FAILED", str(exc)) from exc
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        weights_out = _train_hierarchical(
            torch, dev, kind, samples, labels, classes, epochs, seed, on_epoch
        )
    except torch.cuda.OutOfMemoryError:
        if torch.device(dev).type != "cuda":
            raise
    else:
        return HierarchicalImageHead(kind, weights_out, device)
    log.warning("階層型ヘッドの学習で VRAM が不足したため、CPU でやり直す")
    torch.cuda.empty_cache()
    weights_out = _train_hierarchical(
        torch, "cpu", kind, samples, labels, classes, epochs, seed, on_epoch
    )
    return HierarchicalImageHead(kind, weights_out, device)


def extract_views(
    extractor: Any, views: Sequence[np.ndarray], boxes: np.ndarray, grid: int
) -> HierarchicalFeatures:
    from app.ml.features import pool_grid

    if grid < 0 or not views or boxes.shape != (len(views), 4):
        raise ValueError("ビュー、座標、格子の指定が不正")
    patches = []
    for view in views:
        _, _, tokens = extractor.embed_tokens(np.expand_dims(view, axis=0))
        pooled = pool_grid(tokens[0], grid)
        patches.append(pooled.reshape(-1, pooled.shape[-1]).astype(np.float16))
    return HierarchicalFeatures(tuple(patches), np.asarray(boxes, dtype=np.float32))


def train_model(
    cache: HierarchicalCache,
    hashes: Sequence[str],
    labels: Sequence[int],
    classes: int,
    *,
    queries: int = 4,
    mean_views: bool = False,
    epochs: int = 1,
    batch_size: int = 2,
    seed: int = 0,
    device: str = "cpu",
) -> Any:
    import torch

    if not hashes or len(hashes) != len(labels) or classes < 2 or epochs < 1 or batch_size < 1:
        raise ValueError("学習データまたは設定が不正")
    labels_array = np.asarray(labels, dtype=np.int64)
    if np.any(labels_array < 0) or np.any(labels_array >= classes):
        raise ValueError("クラス番号が不正")
    first = cache.load(hashes[0])
    if first is None:
        raise FileNotFoundError(hashes[0])
    torch.manual_seed(seed)
    model = make_model(torch, first.patches[0].shape[1], classes, queries, mean_views).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.05)
    counts = np.bincount(labels_array, minlength=classes)
    weights = np.sqrt(len(labels_array) / (classes * np.maximum(counts, 1))) * (counts > 0)
    weight = torch.tensor(weights, dtype=torch.float32, device=device)
    rng = np.random.default_rng(seed)
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(hashes))
        for start in range(0, len(order), batch_size):
            batch = order[start : start + batch_size]
            items = []
            for index in batch:
                item = cache.load(hashes[int(index)])
                if item is None:
                    raise FileNotFoundError(hashes[int(index)])
                items.append(item)
            tokens, patch_mask, view_mask, boxes = pad_features(items)
            logits = model(
                torch.from_numpy(tokens).to(device),
                torch.from_numpy(patch_mask).to(device),
                torch.from_numpy(view_mask).to(device),
                torch.from_numpy(boxes).to(device),
            )
            target = torch.from_numpy(labels_array[batch]).to(device)
            loss: Any = torch.nn.functional.cross_entropy(
                logits, target, weight=weight, label_smoothing=0.1
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.eval()
