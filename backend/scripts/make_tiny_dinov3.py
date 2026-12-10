"""小さな乱数初期化の DINOv3 を保存する（実重みが手に入るまでの、パス指定・読み込み経路の確認用）。

使い方：uv run python scripts/make_tiny_dinov3.py OUT_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HIDDEN = 64
N_REG = 4


def make_tiny_dinov3(out_dir: Path, with_preprocessor: bool = True, seed: int = 0) -> Path:
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(seed)
    cfg = DINOv3ViTConfig(
        patch_size=16,
        num_register_tokens=N_REG,
        hidden_size=HIDDEN,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
    )
    model = DINOv3ViTModel(cfg).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    if with_preprocessor:
        (out_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_mean": [0.485, 0.456, 0.406],
                    "image_std": [0.229, 0.224, 0.225],
                    "do_resize": True,
                    "size": {"height": 224, "width": 224},
                    "resample": 2,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return out_dir


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: make_tiny_dinov3.py OUT_DIR")
    print(make_tiny_dinov3(Path(sys.argv[1])))
