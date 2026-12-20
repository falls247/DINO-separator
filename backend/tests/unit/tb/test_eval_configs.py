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
