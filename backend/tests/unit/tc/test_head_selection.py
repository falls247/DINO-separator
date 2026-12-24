"""学習方法を設定から選ぶ（ADR-013）：契約の学習方法の集合と ml の種別の一致、版の要る特徴、is_usable、投入前の検査。

torch のない環境でも走る（学習はしない）。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args

import pytest

from app.contracts.api_models import HeadName
from app.contracts.types import (
    BOX_HEADS,
    HIERARCHICAL_HEADS,
    PATCH_HEADS,
    VIEW_HEADS,
    FeatureNeed,
    FeatureSignature,
    ModelBundle,
    TrainPlan,
    bundle_need,
)
from app.fakes.features import FakeFeatureStore
from app.fakes.ml import FakeTrainer
from app.fakes.settings import FakeSettings
from app.ml import model_store as ms
from app.ml.hierarchical import HIERARCHICAL_KINDS
from app.ml.model_store import META_FILE, SqliteModelStore
from app.ml.patch_heads import PATCH_KINDS
from app.ml.trainer import ARTIFACT_FILE, HEADS
from app.ml.view_heads import VIEW_KINDS
from app.pipeline.jobs import build_train_heads, train_problem
from app.store.db import Database

BASE = FeatureSignature("m", 2, "768:0.2:224")
PATCH16 = FeatureSignature("m", 2, "768:0.2:224:patch=16:f16", patch_grid=16)
HIER8 = FeatureSignature("m", 2, "768:0.2:224:patch=8:f16:views-v1", patch_grid=8)


def test_contract_head_sets_match_ml_kinds() -> None:
    assert set(get_args(HeadName)) == set(HEADS)
    assert set(VIEW_KINDS) == VIEW_HEADS and set(PATCH_KINDS) == PATCH_HEADS
    assert set(HIERARCHICAL_KINDS) == HIERARCHICAL_HEADS
    assert {k for k, (_, coords) in VIEW_KINDS.items() if coords} == BOX_HEADS


def test_plan_and_bundle_need() -> None:
    assert TrainPlan("mlp", True).need == FeatureNeed()  # 既定はパッチも座標も要らない
    assert TrainPlan("patch_xattn", False, 8).need == FeatureNeed(patch_grid=8)
    assert TrainPlan("hierarchical", True, 8).need == FeatureNeed(
        patch_grid=8, tile_boxes=True, view_patches=True
    )
    assert TrainPlan("view_mvt_xy", True).need == FeatureNeed(tile_boxes=True)
    assert TrainPlan("view_mvt_xy", False).need == FeatureNeed()
    # 版は設定ではなく記録した値で決まる（古い版は head がなくても 2段階判定として読む）
    assert bundle_need({}) == FeatureNeed()
    assert bundle_need({"head": "patch_mean", "patch_grid": 16}) == FeatureNeed(patch_grid=16)
    assert bundle_need({"head": "patch_mean"}) is None  # 格子の記録がない
    assert bundle_need({"head": "hierarchical", "patch_grid": 8}) == FeatureNeed(
        patch_grid=8, tile_boxes=True, view_patches=True
    )
    assert bundle_need({"head": "hierarchical"}) is None
    assert bundle_need({"head": "view_mvt_xy", "train_with_tiles": True}) == FeatureNeed(tile_boxes=True)


def test_train_problem_rejects_tile_combinations_and_unavailable_heads() -> None:
    trainer = FakeTrainer(unavailable={"mlp": "torch がない"})
    assert train_problem(TrainPlan("mlp", False), trainer) == "torch がない"
    assert train_problem(TrainPlan("logreg", True), trainer) is None
    assert "タイル" in (train_problem(TrainPlan("patch_xattn", True), trainer) or "")
    assert train_problem(TrainPlan("patch_xattn", False), trainer) is None
    assert "タイル" in (train_problem(TrainPlan("view_mean", False), trainer) or "")
    assert train_problem(TrainPlan("view_mvt_xy", True), trainer) is None
    assert "タイル" in (train_problem(TrainPlan("hierarchical", False), trainer) or "")
    assert train_problem(TrainPlan("hierarchical", True), trainer) is None


def _bundle(tmp_path: Path, version: int, metrics: dict[str, object], sig: FeatureSignature) -> ModelBundle:
    d = tmp_path / f"v{version}"
    d.mkdir()
    (d / ARTIFACT_FILE).write_bytes(b"x")
    (d / META_FILE).write_text("{}", encoding="utf-8")
    return ModelBundle(version, d, metrics, {"tau1": 0.0, "tau2": 0.0}, sig, 4, 1, datetime.now(UTC))


def test_is_usable_compares_with_the_signature_of_the_version_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """版の要る特徴の署名と比べる。設定の学習方法・パッチ格子には左右されない。推論に torch が要る版は torch を確かめる。"""
    settings = FakeSettings(tmp_path)
    db = Database(settings.data_dir / "dino.sqlite3")
    db.migrate()
    asked: list[FeatureNeed] = []

    def sig(need: FeatureNeed) -> FeatureSignature:
        asked.append(need)
        if need.patch_grid is None:
            return BASE
        suffix = f":patch={need.patch_grid}:f16" + (":views-v1" if need.view_patches else "")
        return replace(PATCH16, params=f"{BASE.params}{suffix}", patch_grid=need.patch_grid)

    store = SqliteModelStore(settings, db, sig)
    mlp = _bundle(tmp_path, 1, {"head": "mlp"}, BASE)
    patch = _bundle(tmp_path, 2, {"head": "patch_xattn", "patch_grid": 16}, PATCH16)
    hier = _bundle(tmp_path, 7, {"head": "hierarchical", "patch_grid": 8}, HIER8)
    assert store.is_usable(mlp) == (True, None) and store.is_usable(patch) == (True, None)
    assert store.is_usable(hier) == (True, None)
    assert asked == [
        FeatureNeed(),
        FeatureNeed(patch_grid=16),
        FeatureNeed(patch_grid=8, tile_boxes=True, view_patches=True),
    ]
    settings.head, settings.patch_grid = "patch_xattn", 8  # 設定を変えても、どの版も使える
    assert store.is_usable(mlp)[0] and store.is_usable(patch)[0] and store.is_usable(hier)[0]
    # 格子の記録がないパッチ特徴・階層型の版、未知の学習方法は使えない
    assert not store.is_usable(_bundle(tmp_path, 3, {"head": "patch_xattn"}, PATCH16))[0]
    assert not store.is_usable(_bundle(tmp_path, 8, {"head": "hierarchical"}, HIER8))[0]
    assert not store.is_usable(_bundle(tmp_path, 4, {"head": "tile_attention"}, BASE))[0]
    # torch がない環境：推論に torch を使う版だけ使えない（MLP・平均・重み付けの推論は numpy）
    monkeypatch.setattr(ms, "torch_available", lambda: False)
    ok, reason = store.is_usable(patch)
    assert not ok and reason is not None and "torch" in reason
    ok_h, reason_h = store.is_usable(hier)
    assert not ok_h and reason_h is not None and "torch" in reason_h
    assert not store.is_usable(_bundle(tmp_path, 5, {"head": "view_mvt"}, BASE))[0]
    assert store.is_usable(mlp)[0] and store.is_usable(_bundle(tmp_path, 6, {"head": "view_attn"}, BASE))[0]


def test_heads_follow_the_plan_when_the_trainer_ignores_the_selection(tmp_path: Path) -> None:
    """フェイクの特徴の構成（Trainer が常に logreg）では、torch がなくても選択中の方法を「使えない」にしない
    （POST /api/train は logreg で通るので、画面の開始ボタンと食い違わせない）。"""
    settings = FakeSettings(tmp_path)
    settings.head = "mlp"
    trainer = FakeTrainer(unavailable={h: "torch がない" for h in HEADS if h != "logreg"})
    heads = {h.head: h for h in build_train_heads(settings, trainer, FakeFeatureStore()).heads}
    assert heads["mlp"].available and heads["patch_xattn"].available
    # 設定の学習方法で学習する Trainer では、方法ごとに判定する
    trainer = FakeTrainer(unavailable={"mlp": "torch がない"}, plan=TrainPlan("mlp", False))
    heads = {h.head: h for h in build_train_heads(settings, trainer, FakeFeatureStore()).heads}
    assert not heads["mlp"].available and heads["mlp"].reason == "torch がない" and heads["logreg"].available
