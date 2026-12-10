"""特徴抽出器（TB-3）。torch・transformers は関数内で遅延 import する。"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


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
    if any(k in low for k in ("connect", "network", "resolve", "timed out", "offline")):
        return f"モデル '{model_id}' の取得でネットワークエラー: {type(exc).__name__}"
    return f"モデル '{model_id}' を読み込めない: {type(exc).__name__}: {str(exc)[:200]}"


class DinoExtractor:
    """DINOv3 を AutoModel で読む。初回利用時に読み込み、プロセス内で保持する。

    出力は [CLS, レジスタートークン, パッチ...] のうち CLS とパッチ平均（レジスターを除く）を連結して L2 正規化。
    CUDA があれば fp16、なければ fp32。
    """

    def __init__(self, model_id: str, device: str | None = None) -> None:
        self.model_id = model_id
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
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        try:
            proc = AutoImageProcessor.from_pretrained(self.model_id)
            model = AutoModel.from_pretrained(self.model_id, dtype=dtype)
        except Exception as exc:  # 401/403・ネットワーク・名前違いを利用者向けの文にする
            raise ModelLoadError(_explain_load_error(self.model_id, exc)) from exc
        model.to(device).eval()
        self._device = device
        self._mean = tuple(float(v) for v in proc.image_mean)
        self._std = tuple(float(v) for v in proc.image_std)
        cfg = model.config
        self._n_reg = int(getattr(cfg, "num_register_tokens", 0) or 0)
        self._dim = 2 * int(cfg.hidden_size)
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
        self._load()
        import torch

        try:
            with torch.inference_mode():
                x = torch.from_numpy(batch).to(self._device, dtype=self._model.dtype)
                h = self._model(pixel_values=x).last_hidden_state
                cls = h[:, 0]
                patch = h[:, 1 + self._n_reg :].mean(dim=1)
                vec = torch.cat([cls, patch], dim=-1).float().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise ExtractorOOM(str(exc)[:200]) from exc
        return l2_normalize(vec)

    def close(self) -> None:
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
