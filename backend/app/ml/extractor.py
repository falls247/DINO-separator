"""特徴抽出器（TB-3）。torch・transformers は関数内で遅延 import する。"""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np

log = logging.getLogger(__name__)

IMAGENET_MEAN: tuple[float, ...] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, ...] = (0.229, 0.224, 0.225)
WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
OUTPUT_MODES = ("concat", "cls", "patch_mean")  # 抽出器の出力。既定は連結（V2 で比較する）
DEFAULT_OUTPUT = "concat"
PATCH_SIZE = 16  # ViT のパッチの一辺（画素）。preprocess.PATCH と同じ


class ExtractorOOM(Exception):
    """VRAM 不足。呼び出し側がバッチを半分にして再試行する。"""


class ModelLoadError(RuntimeError):
    """重みを取得できない（利用申請の未承認、トークン未設定、ネットワークなど）。"""


class Extractor(Protocol):
    """正規化済みの画像バッチ (N, 3, H, W) float32 を L2 正規化済みの (N, D) float32 へ変える。"""

    @property
    def mean(self) -> tuple[float, ...]: ...
    @property
    def std(self) -> tuple[float, ...]: ...
    @property
    def dim(self) -> int: ...
    def embed(self, batch: np.ndarray) -> np.ndarray: ...
    def close(self) -> None: ...


class TokenExtractor(Extractor, Protocol):
    """パッチ格子も返せる抽出器（Issue #21。特徴ストアのパッチつきの構成（パッチ特徴の学習方法）だけが使う）。"""

    def embed_tokens(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(embed と同じ (N, D), CLS だけを L2 正規化した (N, H), パッチ格子 (N, H/16, W/16, H) float32)。

        パッチ格子はレジスタートークンを除き、行優先（上の行から左→右）の並びを (縦, 横) に戻したもの。正規化しない。
        """
        ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    out: np.ndarray = (x / np.maximum(n, 1e-12)).astype(np.float32)
    return out


def _explain_load_error(model_id: str, exc: BaseException) -> str:
    text = f"{type(exc).__name__}: {exc}"
    low = text.lower()
    if any(k in low for k in ("401", "403", "gated", "access to model", "restricted", "token")):
        return (
            f"モデル '{model_id}' の重みを取得できない。Hugging Face での利用申請が未承認、"
            "またはトークン未設定の可能性（`huggingface-cli login` と申請状況を確認）。"
        )
    if "/" not in model_id[:1] and any(k in low for k in ("connect", "network", "resolve", "timed out", "offline")):
        return f"モデル '{model_id}' の取得でネットワークエラー: {type(exc).__name__}"
    return f"モデル '{model_id}' を読み込めない: {type(exc).__name__}: {str(exc)[:200]}"


def pick_dtype(device: str, bf16_supported: bool) -> Any:
    """CUDA で bf16 が使えれば bfloat16、それ以外は float32。fp16 は使わない（ViT-L で活性値が溢れ NaN になる）。"""
    import torch

    if device.startswith("cuda") and bf16_supported:
        return torch.bfloat16
    return torch.float32


def _check_local_dir(path: Path) -> None:
    if not path.is_dir():
        raise ModelLoadError(f"モデルのフォルダが見つからない（ドライブ未接続の可能性）: {path}")
    if not (path / "config.json").is_file():
        raise ModelLoadError(f"モデルのフォルダに config.json がない: {path}")
    if not any((path / w).is_file() for w in WEIGHT_FILES):
        raise ModelLoadError(
            f"モデルのフォルダに重みファイル（{' または '.join(WEIGHT_FILES)}）がない: {path}"
        )


class DinoExtractor:
    """DINOv3 を AutoModel で読む。初回利用時に読み込み、プロセス内で保持する。

    出力は [CLS, レジスタートークン, パッチ...] のうち、output に従い CLS・パッチ平均（レジスターを除く）・
    その連結（既定）のいずれかを L2 正規化する。
    CUDA で bf16 対応なら bf16、それ以外は fp32（fp16 は溢れるため使わない）。
    """

    def __init__(
        self,
        model_id: str,
        model_path: Path | None = None,
        device: str | None = None,
        output: str = DEFAULT_OUTPUT,
    ) -> None:
        """model_path があればそのフォルダから local_files_only で読む。device: None は CUDA があれば CUDA。

        output: OUTPUT_MODES のいずれか。
        """
        if output not in OUTPUT_MODES:
            raise ValueError(f"unknown output mode: {output!r} (choose from {OUTPUT_MODES})")
        self.output = output
        self.model_id = model_id
        self.model_path = model_path
        self._device = device
        self._model: Any = None
        self._mean: tuple[float, ...] = ()
        self._std: tuple[float, ...] = ()
        self._dim = 0
        self._n_reg = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoImageProcessor, AutoModel

        device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = pick_dtype(device, torch.cuda.is_bf16_supported() if device.startswith("cuda") else False)
        src: str = self.model_id
        local = self.model_path is not None
        if self.model_path is not None:
            _check_local_dir(self.model_path)
            src = str(self.model_path)
        try:
            model = AutoModel.from_pretrained(src, dtype=dtype, local_files_only=local)
            if local and not (Path(src) / "preprocessor_config.json").is_file():
                log.warning("preprocessor_config.json がないため ImageNet の mean/std を使う: %s", src)
                mean, std = IMAGENET_MEAN, IMAGENET_STD
            elif local:
                cfg_json = json.loads((Path(src) / "preprocessor_config.json").read_text("utf-8"))
                mean = tuple(float(v) for v in cfg_json["image_mean"])
                std = tuple(float(v) for v in cfg_json["image_std"])
            else:
                proc = AutoImageProcessor.from_pretrained(src, local_files_only=local)
                mean, std = tuple(float(v) for v in proc.image_mean), tuple(
                    float(v) for v in proc.image_std
                )
        except Exception as exc:  # 401/403・ネットワーク・名前違いを利用者向けの文にする
            raise ModelLoadError(_explain_load_error(src, exc)) from exc
        model.to(device).eval()
        self._device = device
        self._mean = tuple(mean)
        self._std = tuple(std)
        cfg = model.config
        self._n_reg = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self._dim = (2 if self.output == "concat" else 1) * int(cfg.hidden_size)
        self._model = model

    @property
    def mean(self) -> tuple[float, ...]:
        self._load()
        return self._mean

    @property
    def std(self) -> tuple[float, ...]:
        self._load()
        return self._std

    @property
    def dim(self) -> int:
        self._load()
        return self._dim

    def embed(self, batch: np.ndarray) -> np.ndarray:
        return self._forward(batch, tokens=False)[0]

    def embed_tokens(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vec, cls, grid = self._forward(batch, tokens=True)
        assert cls is not None and grid is not None
        return vec, cls, grid

    def _forward(self, batch: np.ndarray, tokens: bool) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        self._load()
        import torch

        gh, gw = batch.shape[2] // PATCH_SIZE, batch.shape[3] // PATCH_SIZE
        try:
            with torch.inference_mode():
                x = torch.from_numpy(batch).to(self._device, dtype=self._model.dtype)
                h = self._model(pixel_values=x).last_hidden_state
                cls = h[:, 0]
                patches = h[:, 1 + self._n_reg :]
                patch = patches.mean(dim=1)
                parts = {"concat": [cls, patch], "cls": [cls], "patch_mean": [patch]}[self.output]
                vec = torch.cat(parts, dim=-1).float().cpu().numpy()
                cls_np = grid = None
                if tokens:
                    if patches.shape[1] != gh * gw:  # 入力は 16 の倍数（preprocess）。合わなければ並びが崩れている
                        raise ValueError(f"patch tokens {patches.shape[1]} != {gh}x{gw}")
                    cls_np = cls.float().cpu().numpy()
                    grid = patches.float().reshape(len(batch), gh, gw, -1).cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ExtractorOOM(str(exc)[:200]) from exc
        return l2_normalize(vec), None if cls_np is None else l2_normalize(cls_np), grid

    def close(self) -> None:
        """モデルを外して VRAM を返す。次の embed で読み直す。"""
        self._model = None
        gc.collect()  # 参照の循環で残ったテンソルも回収してから、キャッシュを返す
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
