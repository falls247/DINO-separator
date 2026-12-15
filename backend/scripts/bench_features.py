"""特徴抽出の計測（TB-6）：長辺上限・モデル ID ごとに、1画像あたりの時間と VRAM を出力する。

使い方：
  uv run python scripts/bench_features.py IMAGE_DIR --long-sides 512 768 --model-ids ID1 ID2
キャッシュは使わない（一時フォルダ）。1回目はモデル読み込みを除くためウォームアップする。
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from app.contracts.types import ImageRef
from app.fakes.settings import FakeSettings
from app.ml.features import CachedFeatureStore
from app.store.db import Database

EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image_dir", type=Path)
    ap.add_argument("--long-sides", type=int, nargs="+", default=[768])
    ap.add_argument("--model-ids", nargs="+", default=["facebook/dinov3-vitl16-pretrain-lvd1689m"])
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    paths = sorted(p for p in a.image_dir.rglob("*") if p.suffix.lower() in EXTS)
    if a.limit:
        paths = paths[: a.limit]
    if not paths:
        print("no images")
        return 1
    import torch

    print("model_id,long_side,n_images,sec_per_image,total_tiles,peak_vram_mb")
    for model_id in a.model_ids:
        for long_side in a.long_sides:
            with tempfile.TemporaryDirectory() as tmp:
                s = FakeSettings(Path(tmp))
                s.model_id, s.long_side, s.batch_size = model_id, long_side, a.batch_size
                db = Database(s.data_dir / "dino.sqlite3")
                db.migrate()
                store = CachedFeatureStore(s, db)
                refs = [ImageRef(f"{i:08d}", p) for i, p in enumerate(paths)]
                store.get_or_compute(refs[:1])  # ウォームアップ（モデル読み込み・初回カーネル）
                s.data_dir = Path(tmp) / "data2"  # キャッシュを無効にして本計測
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                res = store.get_or_compute(refs)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                vram = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
                tiles = sum(f.tile_vecs.shape[0] for f in res.features.values())
                print(f"{model_id},{long_side},{len(res.features)},{dt / len(refs):.3f},{tiles},{vram:.0f}")
                if res.failures:
                    print("failures:", dict(list(res.failures.items())[:3]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
