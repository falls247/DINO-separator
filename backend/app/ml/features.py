"""FeatureStore の実装（TB-4、TB-5）：前処理 → 抽出 → キャッシュ。

- キャッシュ鍵：sha256 + model_id + PREPROCESS_VERSION + 前処理パラメータ（長辺・重なり・短辺下限）。
  パラメータを鍵に含めるのは、長辺上限の変更（requires_reextract）で古い特徴を返さないため。
- 実体：<data_dir>/features/<鍵ハッシュ>/<sha256>.npz。一時ファイル経由で os.replace する。
- get_or_compute は1つのジョブスレッドからだけ呼ばれる前提（念のためロックで直列化）。
  画像の読み込みと前処理だけを内部のスレッドプール（default_workers 本）で並べ、次のチャンクを推論と重ねる。
  推論・保存・進捗の報告・件数はジョブスレッドに残す（中止は report の中で送出されるため）。
- パッチつきの構成（`patch_grid`）：全体ビューだけを抽出し（タイルを作らない）、CLS とプーリングしたパッチ格子も
  保存する。署名とキャッシュ鍵に `:patch=<格子>:f16` が入り、既定の構成のキャッシュと混ざらない。パッチは
  `<sha256>.patches.npy`（float16）に分けて置き、読み込みはメモリマップ（`mmap_mode="r"`）にする（16×16 でも
  1 枚 0.5 MiB あり、全件を RAM に載せない）
- 学習方法ごとの構成の切り替え（ADR-013）：`get_or_compute`・`has`・`signature` の `need`（FeatureNeed）が
  パッチ格子を指定すると、その格子の構成（`_for` が作る兄弟のストア。抽出器・ロックは共有）を使う。指定しなければ
  自分の構成。本番は既定の構成（パッチなし）で作り、パッチ特徴の学習方法のときだけパッチを抽出・保存する
- 画像の大きさ（EXIF 回転後）を npz の `image_size` に保存し、分かればタイルの正規化座標（`tile_boxes`）を付ける。
  `need.tile_boxes` なのに大きさがない古いキャッシュは、画像のヘッダーを読んで補い、npz に書き足す（再抽出しない）
- 掃除：`uv run python -m app.ml.features prune --data-dir DIR --model-id ID`
"""

from __future__ import annotations

import argparse
import hashlib
import os
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np

from app.contracts.interfaces import Settings
from app.contracts.types import (
    FeatureNeed,
    FeatureResult,
    FeatureSignature,
    ImageFeatures,
    ImageRef,
    ProgressDetail,
    ProgressFn,
)
from app.ml.extractor import (
    DEFAULT_OUTPUT,
    OUTPUT_MODES,
    DinoExtractor,
    Extractor,
    ExtractorOOM,
    TokenExtractor,
)
from app.ml.preprocess import build_views, load_image, normalized_boxes, oriented_size
from app.store.db import Database

PREPROCESS_VERSION = 2  # 2: CUDA の推論を fp16 から bf16 に変更（fp16 は DINOv3 で NaN になる）
FEATURES_DIR = "features"
PATCHES_SUFFIX = ".patches.npy"  # パッチ格子のファイル（<sha256>.npz の隣）


def pool_grid(grid: np.ndarray, size: int) -> np.ndarray:
    """パッチ格子 (h, w, D) を、各軸 size 個以下のセルへ面積平均で縮める。size が 0 なら縮めない。

    小さい入力の規則：size より短い軸はそのまま（拡大しない）。軸ごとに独立に縮めるので、非正方形の画像は
    セルの縦横比が変わるが、どのセルも元の格子の連続した矩形（行優先の並び）の平均になる。区間は
    torch の adaptive_avg_pool2d と同じ（i 番目は floor(i*n/m) から ceil((i+1)*n/m) まで）。
    """
    h, w = grid.shape[:2]
    oh, ow = (h, w) if size <= 0 else (min(h, size), min(w, size))
    if (oh, ow) == (h, w):
        return np.asarray(grid)

    def pool_axis(values: np.ndarray, count: int) -> np.ndarray:
        length = len(values)
        if length == count:
            return values
        window, remainder = divmod(length, count)
        if not remainder:
            return values.reshape(count, window, *values.shape[1:]).mean(axis=1)
        # 端数があれば区間が重なる。片軸ずつ全チャネルをまとめて平均する。
        return np.stack(
            [
                values[i * length // count : -(-(i + 1) * length // count)].mean(axis=0)
                for i in range(count)
            ]
        )

    # float16 へ変換する前の丸め順序を保つため、高さ、幅の順に平均する。
    rows = pool_axis(np.asarray(grid, dtype=np.float32), oh)
    return np.ascontiguousarray(pool_axis(rows.swapaxes(0, 1), ow).swapaxes(0, 1))


def patch_params(patch_grid: int) -> str:
    """署名・キャッシュ鍵に足す文字列。0 は全パッチ。保存は float16。"""
    return f"patch={patch_grid or 'all'}:f16"


def default_workers() -> int:
    """前処理のスレッド数。1コアはジョブスレッド（推論・保存）に残し、最大4本。"""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


DEFAULT_PATCH_CHANNELS = (
    1024  # 既定のモデル（ViT-L/16）のパッチの次元。キャッシュがないときの容量の見積もり用
)


Prepared = tuple[
    list[np.ndarray], tuple[int, int]
]  # ([全体ビュー, タイル...], EXIF 回転後の (幅, 高さ))


def _prepare(
    path: Path,
    *,
    long_side: int,
    tile_overlap: float,
    min_short_side: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    with_tiles: bool = True,
) -> Prepared | str:
    """前処理のスレッドで動く。([全体ビュー, タイル...], 画像の大きさ)、読めなければ理由の文字列。DB と Settings に触れない。"""
    try:
        img = load_image(path)
        size = (int(img.size[0]), int(img.size[1]))
        g, tiles = build_views(
            img,
            long_side=long_side,
            tile_overlap=tile_overlap,
            min_short_side=min_short_side,
            mean=mean,
            std=std,
            with_tiles=with_tiles,
        )
    except Exception as exc:  # 読めない・壊れた画像
        return f"画像を読めない: {type(exc).__name__}: {str(exc)[:200]}"
    return [g, *tiles], size


def model_identity(settings: Settings) -> str:
    """モデルの識別子。model_path があれば "local:<絶対パス>"、なければ model_id。

    signature()・キャッシュ鍵・抽出器の作り直しの判定はすべてこれを使う。
    """
    path = getattr(settings, "model_path", None)
    if path is not None:
        return "local:" + str(Path(path).resolve())
    return settings.model_id


def _params(settings: Settings, output: str = DEFAULT_OUTPUT, patch_grid: int | None = None) -> str:
    """前処理パラメータの文字列（署名・キャッシュ鍵）。

    既定の出力（連結）・パッチなしは従来と同じ文字列のままにし、既存のキャッシュ・学習済みモデルを無効にしない。
    """
    base = f"{settings.long_side}:{settings.tile_overlap}:{settings.min_short_side}"
    if output != DEFAULT_OUTPUT:
        base = f"{base}:out={output}"
    return base if patch_grid is None else f"{base}:{patch_params(patch_grid)}"


def _key_hash(model_id: str, version: int, params: str) -> str:
    return hashlib.sha1(f"{model_id}|{version}|{params}".encode()).hexdigest()[:12]


class _Shared:
    """構成の違う兄弟のストア（パッチ格子ごと）が共有するもの：抽出器（GPU のモデルは1つだけ読む）とロック。"""

    def __init__(
        self, injected: Extractor | None, factory: Callable[[str, Path | None], Extractor]
    ) -> None:
        self.lock = threading.Lock()
        self.injected = injected
        self.factory = factory
        self.lazy: tuple[str, Extractor] | None = None  # (model_identity, 抽出器)
        self.siblings: dict[tuple[int | None, bool], CachedFeatureStore] = {}

    def extractor(self, settings: Settings) -> Extractor:
        if self.injected is not None:
            return self.injected
        ident = model_identity(settings)
        if self.lazy is None or self.lazy[0] != ident:
            if self.lazy is not None:
                self.lazy[1].close()
            path = getattr(settings, "model_path", None)
            self.lazy = (ident, self.factory(settings.model_id, path))
        return self.lazy[1]

    def current(self) -> Extractor | None:
        return self.injected if self.injected is not None else (self.lazy[1] if self.lazy else None)


class CachedFeatureStore:
    """Settings、Database（features テーブルは migrations/200_TB_features.sql）、抽出器を受ける。

    extractor を省略すると DinoExtractor を遅延生成する（model_identity が変われば作り直す）。
    need でパッチ格子を指定された呼び出しは、その格子の兄弟のストアに回す（抽出器・ロックは共有）。
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        extractor: Extractor | None = None,
        extractor_factory: Callable[[str, Path | None], Extractor] | None = None,
        workers: int | None = None,
        output_mode: str = DEFAULT_OUTPUT,
        patch_grid: int | None = None,
        view_patches: bool = False,
        _shared: _Shared | None = None,
    ) -> None:
        """output_mode: 抽出器の出力（cls / patch_mean / concat）。署名とキャッシュ鍵に入る。

        extractor を注入する場合は、同じ出力の抽出器を渡すこと（ここでは切り替えない）。
        patch_grid: None ならパッチを保存しない（既定）。0 以上なら全体ビューだけを抽出し、CLS とパッチ格子
        （0 は全パッチ、正の値は各軸その数以下へ `pool_grid`）も保存する。抽出器は `embed_tokens` を持つこと。
        """
        if output_mode not in OUTPUT_MODES:
            raise ValueError(f"unknown output mode: {output_mode!r} (choose from {OUTPUT_MODES})")
        if patch_grid is not None and patch_grid < 0:
            raise ValueError(f"patch_grid must be >= 0: {patch_grid}")
        if view_patches and patch_grid is None:
            raise ValueError("view_patches requires patch_grid")
        self._output_mode = output_mode
        self._patch_grid = patch_grid
        self._view_patches = view_patches
        self._settings = settings
        self._db = db
        self._shared = _shared or _Shared(
            extractor, extractor_factory or partial(DinoExtractor, output=output_mode)
        )
        self._shared.siblings.setdefault((patch_grid, view_patches), self)
        self._batch_cap: int | None = None  # OOM で下げた上限。プロセス内で保持
        self._workers = max(1, workers or default_workers())  # 前処理のスレッド数

    def _for(self, need: FeatureNeed | None) -> CachedFeatureStore:
        """need の構成のストア。None・同じ格子なら自分。違う格子は兄弟を作って使い回す。"""
        if need is None or (need.patch_grid, need.view_patches) == (
            self._patch_grid,
            self._view_patches,
        ):
            return self
        grid = need.patch_grid
        if grid is not None and grid < 0:
            raise ValueError(f"patch_grid must be >= 0: {grid}")
        store = self._shared.siblings.get((grid, need.view_patches))
        if store is None:
            store = CachedFeatureStore(
                self._settings,
                self._db,
                workers=self._workers,
                output_mode=self._output_mode,
                patch_grid=grid,
                view_patches=need.view_patches,
                _shared=self._shared,
            )
        return store

    # --- FeatureStore ---
    def signature(self, need: FeatureNeed | None = None) -> FeatureSignature:
        store = self._for(need)
        return FeatureSignature(
            model_identity(store._settings),
            PREPROCESS_VERSION,
            store._key()[2],
            patch_grid=store._patch_grid,
        )

    def has(self, sha256: str, need: FeatureNeed | None = None) -> bool:
        return self._for(need)._lookup(sha256) is not None

    def patch_channels(self) -> int:
        """パッチの1セルの次元。キャッシュ済みの特徴の次元から出す（連結の出力は CLS とパッチ平均の2つ分）。"""
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT dim FROM features WHERE model_id=? AND preprocess_version=? LIMIT 1",
                (model_identity(self._settings), PREPROCESS_VERSION),
            ).fetchone()
        if row is None or not row["dim"]:
            return DEFAULT_PATCH_CHANNELS
        dim = int(row["dim"])
        return dim // 2 if self._output_mode == "concat" else dim

    def stored_bytes(self, sha256: str) -> int:
        """キャッシュのファイルの大きさ（パッチ格子のファイルを含む）。未計算なら 0。評価スクリプトの容量の計測用。"""
        path = self._lookup(sha256)
        if path is None:
            return 0
        return _file_size(path) + (
            _file_size(patches_path(path)) if self._patch_grid is not None else 0
        )

    def get_or_compute(
        self,
        refs: Sequence[ImageRef],
        on_progress: ProgressFn | None = None,
        need: FeatureNeed | None = None,
    ) -> FeatureResult:
        store = self._for(need)
        with self._shared.lock:
            return store._run(refs, on_progress, boxes=bool(need and need.tile_boxes))

    def release(self) -> None:
        # 抽出器は残し、モデルだけを外す（DinoExtractor は次の embed で読み直す）
        with self._shared.lock:
            ex = self._shared.current()
            if ex is not None:
                ex.close()

    # --- 内部：キャッシュ ---
    def _key(self) -> tuple[str, int, str]:
        return (
            model_identity(self._settings),
            PREPROCESS_VERSION,
            _params(self._settings, self._output_mode, self._patch_grid)
            + (":views-v1" if self._view_patches else ""),
        )

    def _rel_path(self, sha: str) -> str:
        return f"{FEATURES_DIR}/{_key_hash(*self._key())}/{sha}.npz"

    def _lookup(self, sha: str) -> Path | None:
        with self._db.connect() as conn:
            row = conn.execute(
                "SELECT rel_path FROM features WHERE sha256=? AND model_id=? "
                "AND preprocess_version=? AND params=?",
                (sha, *self._key()),
            ).fetchone()
        if row is None:
            return None
        path = self._settings.data_dir / row["rel_path"]
        if self._patch_grid is not None and not patches_path(path).is_file():
            return None
        return path if path.is_file() else None

    def _boxes(self, size: tuple[int, int] | None, n_tiles: int) -> np.ndarray | None:
        """画像の大きさからタイルの正規化座標。大きさが不明・タイルの数が合わない（設定と食い違う）なら None。"""
        if size is None:
            return None
        s = self._settings
        boxes = normalized_boxes(size[0], size[1], float(s.tile_overlap), int(s.min_short_side))
        return boxes if len(boxes) == n_tiles else None

    def _load(self, sha: str) -> ImageFeatures | None:
        path = self._lookup(sha)
        if path is None:
            return None
        try:
            with np.load(path) as z:
                g, t = z["global_vec"], z["tile_vecs"]
                cls = z["cls_vec"] if self._patch_grid is not None else None
                lengths = z["view_lengths"] if self._view_patches else None
                size = (
                    (int(z["image_size"][0]), int(z["image_size"][1]))
                    if "image_size" in z.files
                    else None
                )
            boxes = self._boxes(size, len(t))
            if self._patch_grid is None:
                return ImageFeatures(global_vec=g, tile_vecs=t, tile_boxes=boxes)
            # 読み込みはメモリマップ（使う側がバッチごとに読む）。全件を RAM に載せない
            grid = np.load(patches_path(path), mmap_mode="r")
            if lengths is not None:
                if (
                    len(lengths) != len(t) + 1
                    or np.any(lengths <= 0)
                    or int(lengths.sum()) != len(grid)
                ):
                    return None
                patches = tuple(np.split(grid, np.cumsum(lengths)[:-1]))
                return ImageFeatures(
                    global_vec=g, tile_vecs=t, cls_vec=cls, tile_boxes=boxes, view_patches=patches
                )
            return ImageFeatures(
                global_vec=g, tile_vecs=t, cls_vec=cls, patches=grid, tile_boxes=boxes
            )
        except Exception:  # 壊れたキャッシュは未計算として扱う
            return None

    def _add_boxes(self, ref: ImageRef, f: ImageFeatures) -> ImageFeatures | str:
        """座標のない古いキャッシュに、画像のヘッダーから座標を補う（npz にも大きさを書き足す）。失敗は理由。"""
        try:
            size = oriented_size(ref.abs_path)
        except Exception as exc:  # 消えた・読めない画像
            return f"画像の大きさを読めない（タイルの座標に使う）: {type(exc).__name__}: {str(exc)[:200]}"
        boxes = self._boxes(size, len(f.tile_vecs))
        if boxes is None:
            return "タイルの数がキャッシュの特徴と合わない（前処理の設定が変わった可能性）"
        path = self._lookup(ref.sha256)
        if path is not None:
            try:
                with np.load(path) as z:
                    arrays = {k: z[k] for k in z.files}
                arrays["image_size"] = np.asarray(size, dtype=np.int32)
                _write_atomic(path, lambda fh: np.savez(fh, **arrays))
            except Exception:  # 書き足せなくても今回の座標は使える（次回また読む）
                pass
        return replace(f, tile_boxes=boxes)

    def _save(self, sha: str, f: ImageFeatures, size: tuple[int, int] | None = None) -> None:
        rel = self._rel_path(sha)
        path = self._settings.data_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {"global_vec": f.global_vec, "tile_vecs": f.tile_vecs}
        if size is not None:
            arrays["image_size"] = np.asarray(size, dtype=np.int32)
        if f.view_patches is not None and f.cls_vec is not None:
            vp = f.view_patches
            arrays["cls_vec"] = f.cls_vec
            arrays["view_lengths"] = np.asarray([len(patch) for patch in vp], dtype=np.int64)
            _write_atomic(
                patches_path(path), lambda fh: np.save(fh, np.concatenate(vp).astype(np.float16))
            )
        elif f.patches is not None and f.cls_vec is not None:
            arrays["cls_vec"] = f.cls_vec
            _write_atomic(
                patches_path(path), lambda fh: np.save(fh, np.asarray(f.patches, dtype=np.float16))
            )
        _write_atomic(path, lambda fh: np.savez(fh, **arrays))
        with self._db.transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO features(sha256, model_id, preprocess_version, params, "
                "rel_path, dim, n_tiles, created_at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    sha,
                    *self._key(),
                    rel,
                    int(f.global_vec.shape[0]),
                    int(f.tile_vecs.shape[0]),
                    datetime.now(UTC).isoformat(),
                ),
            )

    # --- 内部：計算 ---
    def _extractor(self) -> Extractor:
        return self._shared.extractor(self._settings)

    def _embed(self, ex: Extractor, arrays: list[np.ndarray]) -> list[Any] | str:
        """同形状の配列を、OOM なら半分にして再試行しながら埋め込む。失敗は理由文字列。

        パッチつきの構成では、要素は (embed と同じベクトル, CLS, プーリングしたパッチ格子 float16)。
        """
        limit = max(1, min(self._settings.batch_size, self._batch_cap or 10**9))
        out: list[Any] = []
        i = 0
        while i < len(arrays):
            chunk = arrays[i : i + limit]
            try:
                emb: Any
                if self._patch_grid is None:
                    emb = ex.embed(np.stack(chunk))
                else:
                    vec, cls, grid = cast(TokenExtractor, ex).embed_tokens(np.stack(chunk))
                    emb = [
                        (v, c, pool_grid(gr, self._patch_grid).astype(np.float16))
                        for v, c, gr in zip(vec, cls, grid, strict=True)
                    ]
            except ExtractorOOM as exc:
                if limit == 1:
                    return f"VRAM 不足（バッチ1でも失敗）: {exc}"
                limit = max(1, limit // 2)
                self._batch_cap = limit
                continue
            out.extend(emb)
            i += len(chunk)
        return out

    def _compute_chunk(
        self, ex: Extractor, items: list[tuple[str, Prepared]], failures: dict[str, str]
    ) -> dict[str, ImageFeatures]:
        """items: (sha, ([全体ビュー, タイル...], 画像の大きさ))。形状ごとにまとめてバッチ化する。"""
        groups: dict[tuple[int, ...], list[tuple[str, int, np.ndarray]]] = defaultdict(list)
        for sha, (views, _) in items:
            for idx, v in enumerate(views):
                groups[v.shape].append((sha, idx, v))
        vecs: dict[str, dict[int, np.ndarray]] = defaultdict(dict)
        for members in groups.values():
            res = self._embed(ex, [m[2] for m in members])
            if isinstance(res, str):
                for sha, _, _ in members:
                    failures.setdefault(sha, res)
                continue
            for (sha, idx, _), vec in zip(members, res, strict=True):
                vecs[sha][idx] = vec
        done: dict[str, ImageFeatures] = {}
        for sha, (views, size) in items:
            if sha in failures:
                continue
            cls = grid = None
            view_patches = None
            if self._view_patches:
                parts = [vecs[sha][i] for i in range(len(views))]
                if any(
                    not np.isfinite(part[1]).all() or not np.isfinite(part[2]).all()
                    for part in parts
                ):
                    failures[sha] = "特徴に NaN/Inf が含まれる"
                    continue
                cls = parts[0][1]
                view_patches = tuple(part[2].reshape(-1, part[2].shape[-1]) for part in parts)
                for i, part in enumerate(parts):
                    vecs[sha][i] = part[0]
            elif self._patch_grid is not None:  # 全体ビューだけ（タイルは作っていない）
                vecs[sha][0], cls, grid = vecs[sha][0]
                if not (np.isfinite(cls).all() and np.isfinite(grid).all()):
                    failures[sha] = "特徴に NaN/Inf が含まれる"
                    continue
            g = vecs[sha][0].astype(np.float32)
            n = len(views) - 1
            if not all(np.isfinite(vecs[sha][i]).all() for i in range(n + 1)):
                failures[sha] = "特徴に NaN/Inf が含まれる"
                continue
            t = (
                np.stack([vecs[sha][i] for i in range(1, n + 1)]).astype(np.float32)
                if n
                else np.zeros((0, g.shape[0]), dtype=np.float32)
            )
            done[sha] = ImageFeatures(
                global_vec=g,
                tile_vecs=t,
                cls_vec=None if cls is None else cls.astype(np.float32),
                patches=grid,
                tile_boxes=self._boxes(size, n),
                view_patches=view_patches,
            )
        return done

    def _run(
        self, refs: Sequence[ImageRef], on_progress: ProgressFn | None, boxes: bool = False
    ) -> FeatureResult:
        """件数は refs の枚数で数える（同じ sha256 の重複画像は、元の画像が済んだときに一緒に数える）。

        先にキャッシュ済みを数えて todo（計算が必要な枚数）を確定し、そのあと計算した枚数・失敗を数える。
        boxes が真なら、座標のないキャッシュ済みの特徴に画像のヘッダーから座標を補う（読めなければ失敗に数える）。
        """
        s = self._settings
        total = len(refs)
        mult = Counter(ref.sha256 for ref in refs)
        features: dict[str, ImageFeatures] = {}
        failures: dict[str, str] = {}
        n_cached = n_computed = n_failed = 0
        n_todo: int | None = None

        def report() -> None:
            if on_progress:
                done = n_cached + n_computed + n_failed
                detail = ProgressDetail(
                    todo=n_todo, computed=n_computed, cached=n_cached, failed=n_failed
                )
                on_progress(done, total, "extract", detail)

        todo: list[ImageRef] = []
        seen: set[str] = set()
        for ref in refs:
            if ref.sha256 in seen:
                continue
            seen.add(ref.sha256)
            cached = self._load(ref.sha256)
            if cached is not None and boxes and cached.tile_boxes is None:
                fixed = self._add_boxes(ref, cached)
                if isinstance(fixed, str):
                    failures[ref.sha256] = fixed
                    n_failed += mult[ref.sha256]
                    report()
                    continue
                cached = fixed
            if cached is not None:
                features[ref.sha256] = cached
                n_cached += mult[ref.sha256]
                report()
            else:
                todo.append(ref)
        n_todo = sum(mult[ref.sha256] for ref in todo)
        report()  # モデルの読み込みの前に、計算が必要な枚数を出す

        if todo:
            ex = self._extractor()  # 重みの取得失敗は ModelLoadError のまま上へ（設定の問題）
            prep = partial(
                _prepare,
                long_side=s.long_side,
                tile_overlap=s.tile_overlap,
                min_short_side=s.min_short_side,
                mean=ex.mean,
                std=ex.std,
                with_tiles=self._patch_grid is None or self._view_patches,
            )
            step = max(1, s.batch_size)
            chunks = [todo[i : i + step] for i in range(0, len(todo), step)]
            # 前処理（読み込み・デコード・リサイズ）はスレッドで並べ、次のチャンクを GPU の推論と重ねる。
            # 先読みは1チャンクまで（ビューは1枚で数十 MB の float32 になるため）
            pool = ThreadPoolExecutor(self._workers, thread_name_prefix="preprocess")
            try:
                ahead = [(ref, pool.submit(prep, ref.abs_path)) for ref in chunks[0]]
                for k in range(len(chunks)):
                    current = ahead
                    nxt = chunks[k + 1] if k + 1 < len(chunks) else []
                    ahead = [(ref, pool.submit(prep, ref.abs_path)) for ref in nxt]
                    items: list[tuple[str, Prepared]] = []
                    for (
                        ref,
                        fut,
                    ) in current:  # 投入順に受け取る（件数と報告の順を直列のときと同じにする）
                        prepared = fut.result()
                        if isinstance(prepared, str):
                            failures[ref.sha256] = prepared
                            n_failed += mult[ref.sha256]
                            report()
                        else:
                            items.append((ref.sha256, prepared))
                    sizes = {sha: p[1] for sha, p in items}
                    for sha, f in self._compute_chunk(ex, items, failures).items():
                        try:
                            self._save(sha, f, sizes[sha])
                        except OSError as exc:
                            failures[sha] = f"キャッシュを書けない: {exc}"
                            continue
                        if f.patches is not None or f.view_patches is not None:
                            reloaded = self._load(sha)
                            f = reloaded if reloaded is not None else f
                        features[sha] = f
                    for sha, _ in items:
                        if sha in failures:
                            n_failed += mult[sha]
                        elif sha in features:
                            n_computed += mult[sha]
                    report()
            finally:
                # 中止（report の中の JOB_CANCELLED）でも、待ちの前処理を捨て、動いている分の終了を待つ
                pool.shutdown(wait=True, cancel_futures=True)
        return FeatureResult(features=features, failures=failures)


def patches_path(npz: Path) -> Path:
    """<sha256>.npz の隣のパッチ格子のファイル。"""
    return npz.with_name(npz.name.removesuffix(".npz") + PATCHES_SUFFIX)


def _write_atomic(path: Path, write: Callable[[Any], None]) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _file_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def prune(
    db: Database, data_dir: Path, keep_model_id: str, dry_run: bool = False
) -> dict[str, int]:
    """現在の model_id・PREPROCESS_VERSION 以外の行と、索引にないファイル・一時ファイルを消す。

    前処理パラメータ（長辺など）は CLI からは分からないため、model_id と版だけで判定する。
    """
    removed = {"rows": 0, "files": 0, "tmp": 0, "bytes": 0}
    root = data_dir / FEATURES_DIR
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT rowid, model_id, preprocess_version, rel_path FROM features"
        ).fetchall()
        indexed: set[str] = set()
        for r in rows:
            path = data_dir / r["rel_path"]
            stale = r["model_id"] != keep_model_id or r["preprocess_version"] != PREPROCESS_VERSION
            if stale or not path.is_file():
                removed["rows"] += 1
                if not dry_run:
                    conn.execute("DELETE FROM features WHERE rowid=?", (r["rowid"],))
                    if stale:
                        removed["bytes"] += _file_size(path)
                        path.unlink(missing_ok=True)
                        removed["files"] += 1
                        extra = patches_path(path)  # パッチつきの構成の格子
                        if extra.is_file():
                            removed["bytes"] += _file_size(extra)
                            extra.unlink(missing_ok=True)
                            removed["files"] += 1
            else:
                indexed.add(r["rel_path"])
                indexed.add(patches_path(Path(r["rel_path"])).as_posix())
    if root.is_dir():
        for p in root.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(data_dir).as_posix()
            if p.name.endswith(".tmp"):
                removed["tmp"] += 1
            elif rel in indexed:
                continue
            else:
                removed["files"] += 1
            removed["bytes"] += _file_size(p)
            if not dry_run:
                p.unlink(missing_ok=True)
    return removed


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.ml.features")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prune", help="使われなくなった特徴キャッシュを掃除する")
    pr.add_argument("--data-dir", type=Path, required=True)
    pr.add_argument("--model-id", required=True, help="残すモデル ID")
    pr.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    db = Database(args.data_dir / "dino.sqlite3")
    db.migrate()
    print(prune(db, args.data_dir, args.model_id, args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
