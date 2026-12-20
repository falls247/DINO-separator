"""前処理（TB-1、TB-2）：画像の読み込み、全体ビューのサイズ決定、タイル分割、正規化。

PIL と numpy だけで動く（torch 不要）。実装を変えたら features.PREPROCESS_VERSION を上げる。
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PATCH = 16
Box = tuple[int, int, int, int]  # left, top, right, bottom


def load_image(path: Path) -> Image.Image:
    """RGB 画像として読む。EXIF 回転を反映し、透過は白背景に合成する。GIF は先頭フレーム。"""
    with Image.open(path) as opened:
        opened.seek(0)
        im: Image.Image = ImageOps.exif_transpose(opened)
        if im.mode == "P":
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")
        if im.mode in ("RGBA", "LA", "PA"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            return bg
        if im.mode in ("I;16", "I;16L", "I;16B", "I"):
            arr = np.asarray(im, dtype=np.float64)
            top = float(np.max(arr, initial=0.0)) or 1.0
            return Image.fromarray((arr / top * 255).astype(np.uint8)).convert("RGB")
        im = im.convert("RGB")
        im.load()
        return im


def _round16(x: float) -> int:
    return max(PATCH, int(round(x / PATCH)) * PATCH)


def target_size(w: int, h: int, long_side: int, min_short_side: int) -> tuple[int, int]:
    """アスペクト比を保ち、長辺を long_side 以下に収めて各辺を16の倍数に丸める（幅, 高さ）。

    ただし短辺が min_short_side を下回る場合は、短辺がそれに届くまで拡大する（極端な比率・小さい画像）。
    """
    scale = min(1.0, long_side / max(w, h))
    short_floor = math.ceil(min_short_side / PATCH) * PATCH
    if min(w, h) * scale < short_floor:
        scale = short_floor / min(w, h)
    tw, th = _round16(w * scale), _round16(h * scale)
    if min(tw, th) < short_floor:
        if tw <= th:
            tw = short_floor
        else:
            th = short_floor
    return tw, th


def _axis_boxes(size: int, n: int, overlap: float) -> list[tuple[int, int]]:
    length = size / (n - (n - 1) * overlap)
    stride = length * (1 - overlap)
    spans: list[tuple[int, int]] = []
    for i in range(n):
        a = int(round(i * stride))
        b = size if i == n - 1 else min(size, int(round(i * stride + length)))
        spans.append((a, b))
    return spans


def tile_boxes(w: int, h: int, overlap: float, min_short_side: int) -> list[Box]:
    """重なりのある格子。短辺方向は2分割、長辺方向は比率に応じて2〜4分割。小さい画像は空。"""
    if min(w, h) < 2 * min_short_side:
        return []
    ratio = max(w, h) / min(w, h)
    n_long = min(4, max(2, int(round(2 * ratio))))
    nx, ny = (n_long, 2) if w >= h else (2, n_long)
    xs = _axis_boxes(w, nx, overlap)
    ys = _axis_boxes(h, ny, overlap)
    return [(x0, y0, x1, y1) for (y0, y1) in ys for (x0, x1) in xs]


def normalized_boxes(w: int, h: int, overlap: float, min_short_side: int) -> np.ndarray:
    """tile_boxes と同じ格子を (T, 4) の [0, 1] 座標（x0, y0, x1, y1 を幅・高さで割る）で返す。タイルなしは (0, 4)。"""
    boxes = tile_boxes(w, h, overlap, min_short_side)
    if not boxes:
        return np.zeros((0, 4), np.float32)
    return (np.asarray(boxes, dtype=np.float32) / np.array([w, h, w, h], dtype=np.float32)).astype(np.float32)


def oriented_size(path: Path) -> tuple[int, int]:
    """EXIF 回転を反映した後の（幅, 高さ）。ヘッダーだけ読む（load_image の img.size と同じ値）。"""
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(0x0112) in (5, 6, 7, 8):  # exif_transpose で縦横が入れ替わる向き
            w, h = h, w
    return int(w), int(h)


def to_array(
    img: Image.Image,
    size: tuple[int, int],
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """リサイズして正規化した float32 の (3, H, W)。size は (幅, 高さ)。"""
    if img.size != size:
        img = img.resize(size, Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    norm = (arr - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)


def build_views(
    img: Image.Image,
    *,
    long_side: int,
    tile_overlap: float,
    min_short_side: int,
    mean: Sequence[float],
    std: Sequence[float],
    with_tiles: bool = True,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """全体ビュー1枚と、タイルのビュー（0枚以上）を返す。with_tiles が偽ならタイルを作らない（全体ビューは同じ）。"""
    w, h = img.size
    glob = to_array(img, target_size(w, h, long_side, min_short_side), mean, std)
    tiles = []
    for box in tile_boxes(w, h, tile_overlap, min_short_side) if with_tiles else []:
        t = img.crop(box)
        tiles.append(to_array(t, target_size(*t.size, long_side, min_short_side), mean, std))
    return glob, tiles
