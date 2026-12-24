"""学習画面で選んだ学習方法（ADR-013）が、本番の経路（HTTP → 特徴ストア → 学習 → 版 → 受信箱の分類）で動くこと。

軽い抽出器（ColorExtractor）を使い GPU は要らない。タイル統合・パッチ特徴のヘッドの学習に torch を使うので、
torch がなければ飛ばす。学習の回数は小さくして時間を抑える。
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.contracts import api_models as m
from app.main import build_container, create_app
from app.ml import hierarchical, patch_heads, view_heads
from app.ml.trainer import SklearnTrainer
from app.pipeline.fake_extractor import FakeModelIdSettings

from .test_pipeline_e2e import Env

pytest.importorskip("torch")

COLORS = {"A": (200, 40, 40), "B": (40, 40, 200), "C": (40, 200, 40)}
PER_DEST = 8


class _HeadSettings(FakeModelIdSettings):
    """軽い抽出器の model_id だけを差し替え、学習方法は設定のまま使う（FakeModelIdSettings は logreg に固定する）。"""

    @property
    def head(self) -> str:
        return str(self._inner.head)


def png(color: tuple[int, int, int], seed: int, size: tuple[int, int] = (96, 72)) -> bytes:
    """短辺 72 画素。設定の min_short_side = 32 でタイルが 6 枚できる。"""
    jitter = (seed * 5) % 17 - 8
    c = tuple(max(0, min(255, v + jitter)) for v in color)
    im = Image.new("RGB", size, c)  # type: ignore[arg-type]
    im.putpixel((seed % size[0], seed // size[0] % size[1]), (seed % 251, 1, 2))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Env]:
    monkeypatch.setenv("DINO_SEPARATOR_FAKE_FEATURES", "1")
    for mod in (view_heads, patch_heads):  # 小さいデータなので更新回数を減らす
        monkeypatch.setattr(mod, "EPOCHS", 30)
        monkeypatch.setattr(mod, "MIN_STEPS", 30)
    monkeypatch.setattr(hierarchical, "EPOCHS", 15)
    monkeypatch.setattr(hierarchical, "MIN_STEPS", 30)
    (tmp_path / "config.toml").write_text(
        '[paths]\nlibrary_root = "./library"\ntemp_dir = "./temp"\ndata_dir = "./data"\n'
        "[extractor]\nmodel_id = \"x\"\nmin_short_side = 32\n",
        encoding="utf-8",
    )
    (tmp_path / "temp").mkdir()
    seed = 0
    for dest, color in COLORS.items():
        for _ in range(PER_DEST):
            seed += 1
            p = tmp_path / "library" / dest / f"{seed}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(png(color, seed))
    container = build_container(tmp_path / "config.toml")
    container = replace(container, trainer=SklearnTrainer(_HeadSettings(container.settings)))  # type: ignore[arg-type]
    with TestClient(create_app(container)) as client:
        yield Env(tmp_path, container, client)


def set_classifier(env: Env, **values: Any) -> None:
    body = env.get("/api/settings", m.SettingsResponse)["settings"]
    body["classifier"].update(values)
    env.check(env.client.put("/api/settings", json=body), m.SettingsResponse)


def upload_all(env: Env) -> dict[str, str]:
    ids = {}
    for i, (dest, color) in enumerate(COLORS.items()):
        files = [("files", (f"in{i}.png", png(color, 1000 + i), "image/png"))]
        body = env.post("/api/inbox/upload", m.UploadResponse, files=files)
        ids[body["results"][0]["item_id"]] = dest
    return ids


def top_targets(env: Env, ids: dict[str, str]) -> dict[str, str]:
    items = env.inbox()
    return {i: items[i]["candidates"][0]["target"] for i in ids}


def patch_files(env: Env) -> list[Path]:
    return list((env.root / "data" / "features").rglob("*.patches.npy"))


def test_patch_head_trains_and_classifies_with_the_grid_of_the_version(env: Env) -> None:
    """パッチ特徴の方法：選んだときだけパッチを抽出・保存し、分類は版の格子で抽出する。設定を一括判定に戻しても
    パッチ特徴の版で分類でき、設定がパッチ特徴のままでも一括判定の版を使える。"""
    n_images = len(COLORS) * PER_DEST
    env.train()  # 既定（一括判定。ここでは軽い構成なのでタイルなし）。パッチは保存しない
    assert patch_files(env) == []
    set_classifier(env, head="patch_xattn", patch_grid=4)
    assert env.get("/api/train/summary", m.TrainSummary)["n_uncached"] == n_images  # パッチつきは未計算
    v2 = env.train()["model_version"]
    assert len(patch_files(env)) == n_images
    detail = env.get(f"/api/models/{v2}", m.ModelDetail)
    assert detail["head"] == "patch_xattn" and detail["metrics"]["patch_grid"] == 4 and detail["usable"]
    assert env.get("/api/train/summary", m.TrainSummary)["n_uncached"] == 0

    ids = upload_all(env)
    before = len(patch_files(env))
    assert env.classify(list(ids))["n_classified"] == len(ids)
    assert len(patch_files(env)) == before + len(ids)  # 受信箱の画像もパッチつきで抽出する
    assert top_targets(env, ids) == ids

    # 設定の格子・学習方法を変えても、使用中の版は記録した格子（4）で分類する
    set_classifier(env, head="mlp", patch_grid=8)
    assert env.get(f"/api/models/{v2}", m.ModelDetail)["usable"]
    assert env.classify(list(ids))["n_classified"] == len(ids)
    assert len(patch_files(env)) == before + len(ids)  # 抽出済みのパッチを使う（作り直さない）
    # 設定がパッチ特徴のままでも、一括判定の版（版 1）に切り替えて分類できる
    set_classifier(env, head="patch_xattn")
    env.post("/api/models/1/activate", m.ModelSummary)
    assert env.classify(list(ids))["n_classified"] == len(ids)
    env.post(f"/api/models/{v2}/activate", m.ModelSummary)
    assert env.classify(list(ids))["n_classified"] == len(ids)


def test_coordinate_head_trains_and_classifies_with_tile_boxes(env: Env) -> None:
    set_classifier(env, head="view_mvt_xy", train_with_tiles=True)
    v = env.train()["model_version"]
    detail = env.get(f"/api/models/{v}", m.ModelDetail)
    assert detail["head"] == "view_mvt_xy" and detail["train_with_tiles"] is True and detail["usable"]
    assert patch_files(env) == []
    ids = upload_all(env)
    assert env.classify(list(ids))["n_classified"] == len(ids)
    assert top_targets(env, ids) == ids


def test_unavailable_head_is_rejected_before_a_job_is_created(env: Env) -> None:
    set_classifier(env, head="patch_mean", train_with_tiles=True)
    heads = {h["head"]: h for h in env.get("/api/train/heads", m.TrainHeads)["heads"]}
    assert not heads["patch_mean"]["available"] and "タイル" in heads["patch_mean"]["reason"]
    assert heads["view_mean"]["available"] and heads["mlp"]["available"]
    resp = env.client.post("/api/train")
    assert resp.status_code == 400 and resp.json()["code"] == "INVALID_SETTINGS"
    assert "タイル" in resp.json()["message"]
    set_classifier(env, head="view_mean", train_with_tiles=False)
    assert env.client.post("/api/train").status_code == 400
    assert env.get("/api/jobs", list[m.JobResponse]) == []  # ジョブを作っていない
    assert env.client.get("/api/jobs/latest?kind=train").json() is None


def test_hierarchical_head_trains_and_classifies_end_to_end(env: Env) -> None:
    n_images = len(COLORS) * PER_DEST
    set_classifier(env, head="hierarchical", train_with_tiles=False, patch_grid=4)
    heads = {h["head"]: h for h in env.get("/api/train/heads", m.TrainHeads)["heads"]}
    assert not heads["hierarchical"]["available"] and "タイル" in heads["hierarchical"]["reason"]
    resp = env.client.post("/api/train")
    assert resp.status_code == 400 and resp.json()["code"] == "INVALID_SETTINGS"
    assert env.get("/api/jobs", list[m.JobResponse]) == []

    set_classifier(env, head="hierarchical", train_with_tiles=True, patch_grid=4)
    assert env.get("/api/train/summary", m.TrainSummary)["n_uncached"] == n_images
    v = env.train()["model_version"]
    assert len(patch_files(env)) == n_images
    detail = env.get(f"/api/models/{v}", m.ModelDetail)
    assert detail["head"] == "hierarchical" and detail["train_with_tiles"] is True
    assert detail["metrics"]["patch_grid"] == 4 and detail["usable"]
    assert env.get("/api/train/summary", m.TrainSummary)["n_uncached"] == 0

    ids = upload_all(env)
    before = len(patch_files(env))
    assert env.classify(list(ids))["n_classified"] == len(ids)
    assert len(patch_files(env)) == before + len(ids)
    assert top_targets(env, ids) == ids

    set_classifier(env, head="mlp", patch_grid=8)
    assert env.get(f"/api/models/{v}", m.ModelDetail)["usable"]
    assert env.classify(list(ids))["n_classified"] == len(ids)
    assert len(patch_files(env)) == before + len(ids)
