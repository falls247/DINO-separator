"""scripts/eval_configs.py の通しと、抽出器の出力切り替え（署名・キャッシュ鍵）。"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.fakes.settings import FakeSettings
from app.ml.features import CachedFeatureStore
from app.store.db import Database
from tests.unit.tb.conftest import DummyExtractor

_spec = importlib.util.spec_from_file_location(
    "eval_configs", Path(__file__).parents[3] / "scripts" / "eval_configs.py"
)
assert _spec is not None and _spec.loader is not None
ev = importlib.util.module_from_spec(_spec)
sys.modules["eval_configs"] = ev
_spec.loader.exec_module(ev)

COLORS = {"red": (220, 40, 40), "green": (40, 200, 60), "blue": (40, 60, 220)}


def _make_tree(root: Path, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    for name, rgb in COLORS.items():
        for i in range(n):
            arr = np.clip(np.array(rgb) + rng.normal(0, 15, (64, 80, 3)), 0, 255).astype(np.uint8)
            (root / name).mkdir(parents=True, exist_ok=True)
            Image.fromarray(arr).save(root / name / f"{i}.png")


def test_output_mode_changes_signature_but_default_is_unchanged(tmp_path: Path) -> None:
    s = FakeSettings(tmp_path)
    db = Database(s.data_dir / "dino.sqlite3")
    db.migrate()
    default = CachedFeatureStore(s, db, DummyExtractor()).signature()
    assert default == CachedFeatureStore(s, db, DummyExtractor(), output_mode="concat").signature()
    assert ":out=" not in default.params  # 既存のキャッシュ・モデルを無効にしない
    cls = CachedFeatureStore(s, db, DummyExtractor(), output_mode="cls")
    assert cls.signature().params.endswith(":out=cls") and cls.signature() != default
    assert cls._rel_path("x") != CachedFeatureStore(s, db, DummyExtractor())._rel_path("x")
    with pytest.raises(ValueError):
        CachedFeatureStore(s, db, DummyExtractor(), output_mode="bogus")


def test_eval_script_end_to_end_and_cache_reuse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    lib, kind = tmp_path / "lib", tmp_path / "kind"
    _make_tree(lib, 8, 0)
    _make_tree(kind, 3, 1)  # 正解フォルダと別の画像
    cfgs = tmp_path / "c.json"
    cfgs.write_text(
        json.dumps([{"name": "base"}, {"name": "cls", "output": "cls"}, {"name": "tiles", "train_with_tiles": True}])
    )
    work = tmp_path / "work"
    out = tmp_path / "out.csv"
    args = [str(lib), "--configs", str(cfgs), "--work-dir", str(work), "--kind", f"簡略={kind}", "--fake",
            "--format", "csv", "--output", str(out)]

    assert ev.main(args) == 0
    rows = [line.split(",") for line in out.read_text("utf-8-sig").splitlines()]
    head = rows[0]
    assert "kind:簡略" in head and len(rows) == 4
    first = {r[0]: dict(zip(head, r, strict=True)) for r in rows[1:]}
    assert float(first["base"]["accuracy"]) > 0.9 and first["base"]["error"] == ""
    assert float(first["base"]["kind:簡略"]) > 0.9
    assert int(first["base"]["extracted"]) == 33  # 24 + 9
    # 抽出器の出力が違う設定は別キャッシュ。同じ前処理・出力の設定は再利用する
    assert int(first["cls"]["extracted"]) == 33 and int(first["tiles"]["extracted"]) == 0

    assert ev.main(args) == 0  # 同じ設定の再実行では抽出しない
    again = [line.split(",") for line in out.read_text("utf-8-sig").splitlines()]
    assert all(r[head.index("extracted")] == "0" for r in again[1:])
    # 実行ごとに新しい記録ファイル（画像集合・分割・シード・設定・結果）。前の記録は残る
    recs = sorted((work / "eval_runs").glob("*.json"))
    assert len(recs) == 2
    run = json.loads(recs[0].read_text("utf-8"))["runs"][0]
    assert run["config"] == {"name": "base"} and run["image_set"]["n_images"] == 24
    assert run["split"]["seed"] == 0 and run["split"]["n_splits"] >= 2 and run["result"]["accuracy"] > 0.9
    digests = {json.loads(r.read_text("utf-8"))["runs"][0]["image_set"]["digest"] for r in recs}
    assert len(digests) == 1  # 同じ画像集合は同じ識別子
    assert (work / "data" / "dino.sqlite3").is_file() and not (lib / "dino.sqlite3").exists()


def test_eval_script_rejects_work_dir_inside_library(tmp_path: Path) -> None:
    lib = tmp_path / "lib"
    _make_tree(lib, 2, 0)
    cfgs = tmp_path / "c.json"
    cfgs.write_text('[{"name": "a"}]')
    with pytest.raises(SystemExit):
        ev.main([str(lib), "--configs", str(cfgs), "--work-dir", str(lib / "work"), "--fake"])


def test_eval_script_compares_view_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """タイル統合ヘッドを比べられる。学習時間・更新回数・保存容量・通過した誤り・タイル枚数別の列が埋まり、シードを記録する。"""
    torch = pytest.importorskip("torch")
    from app.ml import view_heads

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(view_heads, "EPOCHS", 20)
    monkeypatch.setattr(view_heads, "MIN_STEPS", 20)
    lib, kind = tmp_path / "lib", tmp_path / "kind"
    _make_tree(lib, 8, 0)
    _make_tree(kind, 2, 1)
    cfgs = tmp_path / "c.json"
    cfgs.write_text(json.dumps([
        {"name": "attn", "head": "view_attn", "train_with_tiles": True, "seed": 3},
        {"name": "xy", "head": "view_mvt_xy", "train_with_tiles": True},
    ]))
    work, out = tmp_path / "work", tmp_path / "out.csv"
    assert ev.main([str(lib), "--configs", str(cfgs), "--work-dir", str(work), "--kind", f"k={kind}", "--fake",
                    "--format", "csv", "--output", str(out)]) == 0
    rows = [line.split(",") for line in out.read_text("utf-8-sig").splitlines()]
    got = {r[0]: dict(zip(rows[0], r, strict=True)) for r in rows[1:]}
    for name in ("attn", "xy"):
        r = got[name]
        assert r["error"] == "" and float(r["accuracy"]) > 0.8
        assert int(r["train_steps"]) > 0 and float(r["artifact_kb"]) > 0 and float(r["infer_ms"]) > 0
        assert int(r["pass_errors"]) >= 0 and r["by_tiles"].startswith("0=")  # 小さい画像はタイルなし
    assert got["attn"]["kind:k"] != "" and got["xy"]["kind:k"] == ""  # 座標つきは SklearnPredictor で分類できない
    run = json.loads(next((work / "eval_runs").glob("*.json")).read_text("utf-8"))["runs"]
    assert run[0]["split"]["seed"] == 3 and run[1]["split"]["seed"] == 0
    assert set(run[0]["result"]["recall"]) == set(COLORS)


def test_eval_script_rejects_invalid_patch_configs(tmp_path: Path) -> None:
    for cfg in ({"name": "a", "head": "patch_xattn"},  # パッチ格子なし
                {"name": "a", "head": "patch_xattn", "patch_grid": 16, "train_with_tiles": True},  # タイルは作らない
                {"name": "a", "patch_grid": -1}, {"name": "a", "patch_grid": True}):
        path = tmp_path / "c.json"
        path.write_text(json.dumps([cfg]))
        with pytest.raises(SystemExit):
            ev.load_configs(path)


def test_eval_hierarchical_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from app.ml import hierarchical

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hierarchical, "EPOCHS", 2)
    monkeypatch.setattr(hierarchical, "MIN_STEPS", 2)
    lib = tmp_path / "lib"
    _make_tree(lib, 4, 0)
    cfgs = tmp_path / "config.json"
    cfgs.write_text(json.dumps([{"name": "hierarchy", "head": "hierarchical", "patch_grid": 8,
                                 "train_with_tiles": True}]))
    out = tmp_path / "out.csv"
    assert ev.main([str(lib), "--configs", str(cfgs), "--work-dir", str(tmp_path / "work"), "--fake",
                    "--format", "csv", "--output", str(out)]) == 0
    lines = [line.split(",") for line in out.read_text("utf-8-sig").splitlines()]
    result = dict(zip(lines[0], lines[1], strict=True))
    assert result["error"] == "" and result["accuracy"] and float(result["infer_ms"]) > 0
    assert float(result["feat_kb"]) > 0 and float(result["load_ms"]) > 0
    assert float(result["patch_tokens"]) > 0 and int(result["train_steps"]) > 0
    assert float(result["artifact_kb"]) > 0


def test_eval_script_rejects_invalid_hierarchical_configs(tmp_path: Path) -> None:
    for cfg in (
        {"name": "a", "head": "hierarchical", "train_with_tiles": True},
        {"name": "a", "head": "hierarchical", "patch_grid": 8},
        {"name": "a", "head": "hierarchical", "patch_grid": 8, "train_with_tiles": False},
    ):
        path = tmp_path / "c.json"
        path.write_text(json.dumps([cfg]))
        with pytest.raises(SystemExit):
            ev.load_configs(path)
    preset = ev.load_configs(Path(__file__).parents[3] / "scripts" / "eval_configs.hierarchical.json")
    assert {c["head"] for c in preset} >= {"hierarchical", "hierarchical_1", "hierarchical_mean"}


def test_eval_script_compares_patch_heads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """パッチ特徴のヘッドを全体画像だけの MLP と比べられる。容量・読み込み時間・パッチ数の列が埋まり、格子の形を記録する。"""
    torch = pytest.importorskip("torch")
    from app.ml import patch_heads

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(patch_heads, "EPOCHS", 20)
    monkeypatch.setattr(patch_heads, "MIN_STEPS", 20)
    lib, kind = tmp_path / "lib", tmp_path / "kind"
    _make_tree(lib, 8, 0)
    _make_tree(kind, 2, 1)
    cfgs = tmp_path / "c.json"
    cfgs.write_text(json.dumps([
        {"name": "mlp", "head": "logreg"},
        {"name": "xattn", "head": "patch_xattn", "patch_grid": 16},
    ]))
    work, out = tmp_path / "work", tmp_path / "out.csv"
    assert ev.main([str(lib), "--configs", str(cfgs), "--work-dir", str(work), "--kind", f"k={kind}", "--fake",
                    "--format", "csv", "--output", str(out)]) == 0
    rows = [line.split(",") for line in out.read_text("utf-8-sig").splitlines()]
    got = {r[0]: dict(zip(rows[0], r, strict=True)) for r in rows[1:]}
    x = got["xattn"]
    assert x["error"] == "" and float(x["accuracy"]) > 0.8 and int(x["extracted"]) == 24  # 別キャッシュ。評価用フォルダは抽出しない
    assert float(x["feat_kb"]) > float(got["mlp"]["feat_kb"]) > 0 and float(x["load_ms"]) > 0
    assert float(x["patch_tokens"]) == 14 * 16 and got["mlp"]["patch_tokens"] == ""  # 80×64 → 288×224 → 14×18 → 14×16
    assert float(x["infer_ms"]) > 0 and int(x["train_steps"]) > 0 and float(x["rss_mb"]) > 0
    assert x["kind:k"] == "" and got["mlp"]["kind:k"] != ""  # パッチ特徴のヘッドは SklearnPredictor で分類できない
    run = json.loads(next((work / "eval_runs").glob("*.json")).read_text("utf-8"))["runs"]
    assert run[1]["result"]["patch_grids"] == {"14x16": 24} and "patch=16:f16" in run[1]["feature_signature"]
