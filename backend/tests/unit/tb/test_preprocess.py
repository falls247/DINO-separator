from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.ml.preprocess import build_views, load_image, target_size, tile_boxes

MEAN = STD = (0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    ("w", "h"),
    [(600, 1800), (1800, 600), (1000, 1000), (3000, 500), (100, 100), (5000, 3333), (50, 900)],
)
def test_target_size(w: int, h: int) -> None:
    tw, th = target_size(w, h, 768, 224)
    assert tw % 16 == 0 and th % 16 == 0
    assert min(tw, th) >= 224
    if min(w, h) >= 224 and max(w, h) / min(w, h) < 3:
        assert max(tw, th) <= 768
    assert abs(tw / th - w / h) / (w / h) < 0.08 or min(tw, th) == 224  # 比率が保たれる


@pytest.mark.parametrize(("w", "h", "n"), [(1000, 1000, 4), (600, 1800, 8), (1800, 900, 8), (400, 900, 0), (300, 300, 0)])
def test_tiles_cover_and_overlap(w: int, h: int, n: int) -> None:
    boxes = tile_boxes(w, h, 0.2, 224)
    assert len(boxes) == n
    if n:
        cover = np.zeros((h, w), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
            cover[y0:y1, x0:x1] = True
        assert cover.all()
        xs = sorted({b[0] for b in boxes})
        first = next(b for b in boxes if b[0] == xs[0])
        second = next(b for b in boxes if b[0] == xs[1])
        assert second[0] < first[2]  # 隣接タイルが重なる


def test_load_image_modes(tmp_path: Path) -> None:
    rgba = Image.new("RGBA", (20, 20), (255, 0, 0, 0))
    rgba.save(tmp_path / "a.png")
    assert load_image(tmp_path / "a.png").getpixel((0, 0)) == (255, 255, 255)  # 透過は白
    Image.new("L", (10, 10), 7).save(tmp_path / "l.png")
    assert load_image(tmp_path / "l.png").mode == "RGB"
    pal = Image.new("P", (10, 10))
    pal.save(tmp_path / "p.gif")
    assert load_image(tmp_path / "p.gif").mode == "RGB"
    exif = Image.new("RGB", (40, 20), (1, 2, 3))
    e = Image.Exif()
    e[0x0112] = 6  # 90 度回転
    exif.save(tmp_path / "e.jpg", exif=e)
    assert load_image(tmp_path / "e.jpg").size == (20, 40)
    (tmp_path / "bad.png").write_bytes(b"not an image")
    with pytest.raises(Exception):  # noqa: B017, PT011
        load_image(tmp_path / "bad.png")


def test_build_views_shapes() -> None:
    img = Image.new("RGB", (1000, 1000), (10, 20, 30))
    g, tiles = build_views(img, long_side=768, tile_overlap=0.2, min_short_side=224, mean=MEAN, std=STD)
    assert g.shape == (3, 768, 768) and g.dtype == np.float32
    assert len(tiles) == 4 and all(t.shape[1] % 16 == 0 and t.shape[2] % 16 == 0 for t in tiles)
