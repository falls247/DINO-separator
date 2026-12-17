"""FeatureStore の実装（TB-4、TB-5）：前処理 → 抽出 → キャッシュ。

- キャッシュ鍵：sha256 + model_id + PREPROCESS_VERSION + 前処理パラメータ（長辺・重なり・短辺下限）。
  パラメータを鍵に含めるのは、長辺上限の変更（requires_reextract）で古い特徴を返さないため。
- 実体：<data_dir>/features/<鍵ハッシュ>/<sha256>.npz。一時ファイル経由で os.replace する。
- get_or_compute は1つのジョブスレッドからだけ呼ばれる前提（念のためロックで直列化）。
  画像の読み込みと前処理だけを内部のスレッドプール（default_workers 本）で並べ、次のチャンクを推論と重ねる。
  推論・保存・進捗の報告・件数はジョブスレッドに残す（中止は report の中で送出されるため）。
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
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import numpy as np

from app.contracts.interfaces import Settings
from app.contracts.types import (
    FeatureResult,
    FeatureSignature,
    ImageFeatures,
    ImageRef,
    ProgressDetail,
    ProgressFn,
)
from app.ml.extractor import DEFAULT_OUTPUT, OUTPUT_MODES, DinoExtractor, Extractor, ExtractorOOM
from app.ml.preprocess import build_views, load_image
from app.store.db import Database

PREPROCESS_VERSION = 2  # 2: CUDA の推論を fp16 から bf16 に変更（fp16 は DINOv3 で NaN になる）
FEATURES_DIR = "features"


def default_workers() -> int:
    """前処理のスレッド数。1コアはジョブスレッド（推論・保存）に残し、最大4本。"""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def _prepare(
    path: Path,
    *,
    long_side: int,
    tile_overlap: float,
    min_short_side: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> list[np.ndarray] | str:
    """前処理のスレッドで動く。[全体ビュー, タイル...]、読めなければ理由の文字列。DB と Settings に触れない。"""
    try:
        img = load_image(path)
        g, tiles = build_views(
            img,
            long_side=long_side,
            tile_overlap=tile_overlap,
            min_short_side=min_short_side,
            mean=mean,
            std=std,
        )
    except Exception as exc:  # 読めない・壊れた画像
        return f"画像を読めない: {type(exc).__name__}: {str(exc)[:200]}"
    return [g, *tiles]


def model_identity(settings: Settings) -> str:
    """モデルの識別子。model_path があれば "local:<絶対パス>"、なければ model_id。

    signature()・キャッシュ鍵・抽出器の作り直しの判定はすべてこれを使う。
    """
    path = getattr(settings, "model_path", None)
    if path is not None:
        return "local:" + str(Path(path).resolve())
    return settings.model_id


def _params(settings: Settings, output: str = DEFAULT_OUTPUT) -> str:
    """前処理パラメータの文字列（署名・キャッシュ鍵）。

    既定の出力（連結）は従来と同じ文字列のままにし、既存のキャッシュ・学習済みモデルを無効にしない。
    """
    base = f"{settings.long_side}:{settings.tile_overlap}:{settings.min_short_side}"
    return base if output == DEFAULT_OUTPUT else f"{base}:out={output}"


def _key_hash(model_id: str, version: int, params: str) -> str:
    return hashlib.sha1(f"{model_id}|{version}|{params}".encode()).hexdigest()[:12]


class CachedFeatureStore:
    """Settings、Database（features テーブルは migrations/200_TB_features.sql）、抽出器を受ける。

    extractor を省略すると DinoExtractor を遅延生成する（model_identity が変われば作り直す）。
    """

    def __init__(
        self,
        settings: Settings,
        db: Database,
        extractor: Extractor | None = None,
        extractor_factory: Callable[[str, Path | None], Extractor] | None = None,
        workers: int | None = None,
        output_mode: str = DEFAULT_OUTPUT,
    ) -> None:
        """output_mode: 抽出器の出力（cls / patch_mean / concat）。署名とキャッシュ鍵に入る。

        extractor を注入する場合は、同じ出力の抽出器を渡すこと（ここでは切り替えない）。
        """
        if output_mode not in OUTPUT_MODES:
            raise ValueError(f"unknown output mode: {output_mode!r} (choose from {OUTPUT_MODES})")
        self._output_mode = output_mode
        self._settings = settings
        self._db = db
        self._injected = extractor
        self._factory = extractor_factory or partial(DinoExtractor, output=output_mode)
        self._lazy: tuple[str, Extractor] | None = None  # (model_identity, 抽出器)
        self._lock = threading.Lock()
        self._batch_cap: int | None = None  # OOM で下げた上限。プロセス内で保持
        self._workers = max(1, workers or default_workers())  # 前処理のスレッド数

    # --- FeatureStore ---
    def signature(self) -> FeatureSignature:
        return FeatureSignature(
            model_identity(self._settings),
            PREPROCESS_VERSION,
            _params(self._settings, self._output_mode),
        )

    def has(self, sha256: str) -> bool:
        return self._lookup(sha256) is not None

    def get_or_compute(
        self, refs: Sequence[ImageRef], on_progress: ProgressFn | None = None
    ) -> FeatureResult:
        with self._lock:
            return self._run(refs, on_progress)

    def release(self) -> None:
        # 抽出器は残し、モデルだけを外す（DinoExtractor は次の embed で読み直す）
        with self._lock:
            ex = self._injected if self._injected is not None else (self._lazy[1] if self._lazy else None)
            if ex is not None:
                ex.close()

    # --- 内部：キャッシュ ---
    def _key(self) -> tuple[str, int, str]:
        return (
            model_identity(self._settings),
            PREPROCESS_VERSION,
            _params(self._settings, self._output_mode),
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
        return path if path.is_file() else None

    def _load(self, sha: str) -> ImageFeatures | None:
        path = self._lookup(sha)
        if path is None:
            return None
        try:
            with np.load(path) as z:
                g, t = z["global_vec"], z["tile_vecs"]
            return ImageFeatures(global_vec=g, tile_vecs=t)
        except Exception:  # 壊れたキャッシュは未計算として扱う
            return None

    def _save(self, sha: str, f: ImageFeatures) -> None:
        rel = self._rel_path(sha)
        path = self._settings.data_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as fh:
                np.savez(fh, global_vec=f.global_vec, tile_vecs=f.tile_vecs)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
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
        if self._injected is not None:
            return self._injected
        ident = model_identity(self._settings)
        if self._lazy is None or self._lazy[0] != ident:
            if self._lazy is not None:
                self._lazy[1].close()
            path = getattr(self._settings, "model_path", None)
            self._lazy = (ident, self._factory(self._settings.model_id, path))
        return self._lazy[1]

    def _embed(self, ex: Extractor, arrays: list[np.ndarray]) -> list[np.ndarray] | str:
        """同形状の配列を、OOM なら半分にして再試行しながら埋め込む。失敗は理由文字列。"""
        limit = max(1, min(self._settings.batch_size, self._batch_cap or 10**9))
        out: list[np.ndarray] = []
        i = 0
        while i < len(arrays):
            chunk = arrays[i : i + limit]
            try:
                emb = ex.embed(np.stack(chunk))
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
        self, ex: Extractor, items: list[tuple[str, list[np.ndarray]]], failures: dict[str, str]
    ) -> dict[str, ImageFeatures]:
        """items: (sha, [全体ビュー, タイル...])。形状ごとにまとめてバッチ化する。"""
        groups: dict[tuple[int, ...], list[tuple[str, int, np.ndarray]]] = defaultdict(list)
        for sha, views in items:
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
        for sha, views in items:
            if sha in failures:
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
            done[sha] = ImageFeatures(global_vec=g, tile_vecs=t)
        return done

    def _run(self, refs: Sequence[ImageRef], on_progress: ProgressFn | None) -> FeatureResult:
        """件数は refs の枚数で数える（同じ sha256 の重複画像は、元の画像が済んだときに一緒に数える）。

        先にキャッシュ済みを数えて todo（計算が必要な枚数）を確定し、そのあと計算した枚数・失敗を数える。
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
                    items: list[tuple[str, list[np.ndarray]]] = []
                    for ref, fut in current:  # 投入順に受け取る（件数と報告の順を直列のときと同じにする）
                        views = fut.result()
                        if isinstance(views, str):
                            failures[ref.sha256] = views
                            n_failed += mult[ref.sha256]
                            report()
                        else:
                            items.append((ref.sha256, views))
                    for sha, f in self._compute_chunk(ex, items, failures).items():
                        try:
                            self._save(sha, f)
                        except OSError as exc:
                            failures[sha] = f"キャッシュを書けない: {exc}"
                            continue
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


def _file_size(p: Path) -> int:
    try:
        return p.stat().st_size
    except OSError:
        return 0


def prune(db: Database, data_dir: Path, keep_model_id: str, dry_run: bool = False) -> dict[str, int]:
    """現在の model_id・PREPROCESS_VERSION 以外の行と、索引にないファイル・一時ファイルを消す。

    前処理パラメータ（長辺など）は CLI からは分からないため、model_id と版だけで判定する。
    """
    removed = {"rows": 0, "files": 0, "tmp": 0, "bytes": 0}
    root = data_dir / FEATURES_DIR
    with db.connect() as conn:
        rows = conn.execute("SELECT rowid, model_id, preprocess_version, rel_path FROM features").fetchall()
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
            else:
                indexed.add(r["rel_path"])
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
