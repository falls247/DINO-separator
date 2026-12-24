"""階層型向けの少数画像の特徴抽出を計測する。入力画像は変更しない。"""

from __future__ import annotations

import argparse
import resource
import time
from pathlib import Path

import numpy as np
import torch

from app.ml.extractor import DinoExtractor
from app.ml.features import _prepare
from app.ml.hierarchical import extract_views, make_model, pad_features
from app.ml.preprocess import normalized_boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--grid", type=int, default=16)
    parser.add_argument("--train-step", action="store_true")
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が利用できない")
    extractor = DinoExtractor("local", args.model_path)
    try:
        mean, std = extractor.mean, extractor.std
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        samples = []
        for path in args.images:
            prepared = _prepare(
                path,
                long_side=768,
                tile_overlap=0.2,
                min_short_side=224,
                mean=mean,
                std=std,
                with_tiles=True,
            )
            if isinstance(prepared, str):
                raise RuntimeError(prepared)
            views, (width, height) = prepared
            boxes = np.vstack(
                (
                    np.array([[0, 0, 1, 1]], dtype=np.float32),
                    normalized_boxes(width, height, 0.2, 224),
                )
            )
            samples.append(extract_views(extractor, views, boxes, args.grid))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        arrays = pad_features(samples)
        print(f"images={len(samples)} views={sum(len(sample.patches) for sample in samples)}")
        print(f"elapsed_sec={elapsed:.3f} sec_per_image={elapsed / len(samples):.3f}")
        print(f"peak_vram_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}")
        print(f"rss_peak_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}")
        print(
            f"feature_mib={sum(patch.nbytes for sample in samples for patch in sample.patches) / 2**20:.2f}"
        )
        print(f"padded_batch_mib={sum(array.nbytes for array in arrays) / 2**20:.2f}")
        if args.train_step:
            extractor.close()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            model = make_model(torch, arrays[0].shape[-1], 2).cuda().train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            logits = model(*(torch.from_numpy(array).cuda() for array in arrays))
            loss = torch.nn.functional.cross_entropy(
                logits, torch.zeros(len(samples), dtype=torch.long, device="cuda")
            )
            loss.backward()
            optimizer.step()
            torch.cuda.synchronize()
            print(f"train_step_sec={time.perf_counter() - started:.3f}")
            print(f"train_peak_vram_mib={torch.cuda.max_memory_allocated() / 2**20:.1f}")
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
