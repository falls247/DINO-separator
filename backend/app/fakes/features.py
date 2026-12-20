"""FakeFeatureStore：sha256 から決定的な乱数ベクトルを作る。"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np

from app.contracts.types import (
    FeatureNeed,
    FeatureResult,
    FeatureSignature,
    ImageFeatures,
    ImageRef,
    ProgressDetail,
    ProgressFn,
)


def _seed(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def _unit(v: np.ndarray) -> np.ndarray:
    out: np.ndarray = (v / np.linalg.norm(v)).astype(np.float32)
    return out


class FakeFeatureStore:
    """分類対象名ごとに中心をずらせる。

    target_by_sha: sha256 -> 分類対象名。対応がある画像は、その対象の中心に寄ったベクトルになる。
    fail_shas: 失敗させる sha256。タイル数は sha256 から 0〜3 本で決まる。
    """

    def __init__(
        self,
        dim: int = 64,
        target_by_sha: Mapping[str, str] | None = None,
        fail_shas: set[str] | None = None,
        spread: float = 0.35,
        signature: FeatureSignature | None = None,
    ) -> None:
        self.dim = dim
        self.target_by_sha = dict(target_by_sha or {})
        self.fail_shas = set(fail_shas or ())
        self.spread = spread
        self._signature = signature or FeatureSignature("fake-model", 1)
        self._cache: dict[str, ImageFeatures] = {}
        self.compute_calls = 0  # 実際に「計算」した枚数（キャッシュ検証用）
        self.release_calls = 0  # release（中止でモデルを外す）の回数
        self.last_need: FeatureNeed | None = None  # 直近の get_or_compute の need

    def _center(self, target: str) -> np.ndarray:
        return _unit(np.random.default_rng(_seed("center:" + target)).normal(size=self.dim))

    def _vec(self, sha: str, tag: str, center: np.ndarray | None) -> np.ndarray:
        noise = _unit(np.random.default_rng(_seed(f"{tag}:{sha}")).normal(size=self.dim))
        if center is None:
            return noise
        return _unit(center + self.spread * noise)

    def _compute(self, sha: str) -> ImageFeatures:
        target = self.target_by_sha.get(sha)
        center = self._center(target) if target is not None else None
        n_tiles = int(sha[:2], 16) % 4 if len(sha) >= 2 and sha[:2].isalnum() else 0
        g = self._vec(sha, "g", center)
        tiles = [self._vec(sha, f"t{i}", center) for i in range(n_tiles)]
        t = np.stack(tiles) if tiles else np.zeros((0, self.dim), dtype=np.float32)
        return ImageFeatures(global_vec=g, tile_vecs=t)

    def get_or_compute(
        self,
        refs: Sequence[ImageRef],
        on_progress: ProgressFn | None = None,
        need: FeatureNeed | None = None,
    ) -> FeatureResult:
        """need は記録だけする（last_need）。パッチ・座標は作らない（実物の構成の切り替えは CachedFeatureStore のテスト）。"""
        self.last_need = need
        features: dict[str, ImageFeatures] = {}
        failures: dict[str, str] = {}
        # 内訳は実物と同じく refs の枚数で数える（cached は呼ぶ前からキャッシュにあった画像）
        uncached = {r.sha256 for r in refs if r.sha256 not in self._cache}
        todo = sum(1 for r in refs if r.sha256 in uncached or r.sha256 in self.fail_shas)
        n = {"computed": 0, "cached": 0, "failed": 0}
        for i, ref in enumerate(refs, 1):
            if ref.sha256 in self.fail_shas:
                failures[ref.sha256] = "fake failure"
                n["failed"] += 1
            else:
                if ref.sha256 not in self._cache:
                    self._cache[ref.sha256] = self._compute(ref.sha256)
                    self.compute_calls += 1
                features[ref.sha256] = self._cache[ref.sha256]
                n["computed" if ref.sha256 in uncached else "cached"] += 1
            if on_progress:
                detail = ProgressDetail(
                    todo=todo, computed=n["computed"], cached=n["cached"], failed=n["failed"]
                )
                on_progress(i, len(refs), "extract", detail)
        return FeatureResult(features=features, failures=failures)

    def release(self) -> None:
        self.release_calls += 1

    def has(self, sha256: str, need: FeatureNeed | None = None) -> bool:
        return sha256 in self._cache

    def signature(self, need: FeatureNeed | None = None) -> FeatureSignature:
        return self._signature

    def patch_channels(self) -> int:
        return self.dim
