"""設定の組み合わせを実データで比べる評価スクリプト（V1〜V5、手動）。

使い方：
  uv run python scripts/eval_configs.py LIBRARY_ROOT --configs configs.json --work-dir DIR \\
      [--kind 複数コマ=PATH ...] [--format md|csv] [--output FILE] [--fake]

- LIBRARY_ROOT：正解フォルダ（直下のフォルダ名が分類対象、その下は振り分け先）。読むだけで書かない。
- --configs：設定の一覧（JSON の配列）。例は scripts/eval_configs.example.json。タイル統合ヘッドの比較（Issue #20）は
  scripts/eval_configs.tile_heads.json（同じ画像・同じ分割で、タイルありの現行 MLP と比べる）。パッチ特徴のヘッドの
  比較（Issue #21）は scripts/eval_configs.patch_heads.json（全体画像だけの現行 MLP、タイルありの現行 MLP と比べる）。
  階層型ヘッドの比較（Issue #22）は scripts/eval_configs.hierarchical.json（タイルありの MLP・view_attn・patch_xattn と比べる）。
  各要素のキー：name（必須）、long_side、tile_overlap、min_short_side、batch_size、model_id、model_path、
  output（cls / patch_mean / concat）、head（mlp / logreg / view_mean / view_attn / view_mvt / view_mvt_xy /
  patch_mean / patch_xattn / patch_xattn2 / hierarchical / hierarchical_1 / hierarchical_mean。省略時は logreg。
  view_* は全体とタイルを統合するヘッドで設定画面からは選べない。view_mean は単純平均、view_attn は Attention MIL、
  view_mvt は Multi-View Transformer、view_mvt_xy はタイル座標の埋め込みつき。patch_* は全体画像の CLS とパッチ格子を使う
  ヘッドで、patch_xattn は 8 個の Query の Cross-Attention 1 層、patch_xattn2 は 2 層、patch_mean はパッチ列の単純平均の
  対照条件。hierarchical_* は全体画像と全タイルのパッチ格子・タイル座標を使う階層型ヘッドで、train_with_tiles=true と
  patch_grid が必須）、train_with_tiles、
  global_weight、second_stage、min_class_size、tau1、tau2、seed（交差検証の分割と学習の乱数。省略時は trainer.SEED）、
  patch_grid（パッチ格子を保存する特徴にする。各軸この数以下へ面積平均で縮める。0 は全パッチ。patch_* と hierarchical_*
  では必須。patch_* は全体画像だけを抽出しタイルを作らないので train_with_tiles とは併用できない。キャッシュは構成ごとに別）。
  全パッチ（patch_grid=0）は 768×768 で 1 枚約 4.5 MiB になる。先に少数画像の正解フォルダで feat_kb を測ってから使う。
- --work-dir：作業用の data_dir（特徴キャッシュ・DB）。リポジトリと LIBRARY_ROOT の外に置く（本番の data_dir は使わない）。
  特徴キャッシュは設定間・実行間で再利用する。同じ設定の再実行では抽出しない（抽出枚数が 0 になる）。
- --kind：種類別の評価用フォルダ（名前=パス、複数可。LIBRARY_ROOT と同じ構成）。正解フォルダで学習した分類器で
  分類し、種類ごとの1位の正解率（分類対象の単位）を出す。正解フォルダと同一内容の画像は除く。
- --fake：軽い色特徴の抽出器を使う（GPU・重み不要。CI とスクリプトの動作確認用）。

出力の列：
  accuracy / top3 は交差検証、unknown_rate は metrics.unknown_detection（分類対象抜き検証の mean_rate）、
  hold_rate は交差検証の保留率（max_prob < τ1 または max_sim < τ2 の割合。スコアは最大 2,000 件の標本）、
  sec_per_img は抽出した画像の 1 枚あたりの時間（全部キャッシュなら、前に計測した値を引き継ぐ）、
  extracted はこの実行で抽出した枚数、vram_mb はこの実行のピーク VRAM（抽出しなければ空）、
  train_sec は学習時間（metrics.duration_sec）、train_steps は最後の学習の更新回数（MLP とタイル統合ヘッド）、
  train_vram_mb は学習のピーク VRAM、infer_ms は 1 枚ずつ予測したときの 1 枚あたりの時間（SklearnPredictor.predict。
  座標つきのヘッドとパッチ特徴のヘッドは SklearnPredictor で分類できないため、ヘッドの計算だけ。パッチ特徴のヘッドは
  torch で、CUDA があれば GPU。パッチのファイルの読み込みを含む）、artifact_kb は model.joblib の大きさ、
  pass_errors は保留されずに通過した誤り（交差検証の全画像）、by_tiles はタイル枚数別の第1候補の正解率（枚数=正解率(画像数)）。
  feat_kb は特徴キャッシュの 1 枚あたりの大きさ（パッチ格子のファイルを含む）、load_ms は特徴の読み込み（パッチは
  全部読む）の 1 枚あたりの時間（最大 200 枚。抽出の直後はページキャッシュに乗るので短めに出る）、
  patch_tokens はパッチの 1 枚あたりの平均の数（記録には格子の形ごとの枚数 patch_grids も残す）、
  rss_mb はプロセスの最大常駐メモリ（それまでに実行した設定を含む。設定ごとに測るなら 1 設定ずつ実行する）。
  座標つきのヘッドとパッチ特徴のヘッドは --kind の評価を飛ばす（空欄）。

記録：実行のたびに work-dir/eval_runs/<時刻>.json を新規に書く（画像集合の識別子と枚数、分割の種類・乱数シード・
  分割数、設定、特徴の署名、計測結果）。既存の記録・本番の data_dir・使用中の版は書き換えない。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import resource
import sys
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.contracts.errors import AppError
from app.contracts.types import FeatureNeed, ImageFeatures, ImageRef, ProgressDetail, TrainingSample
from app.fakes.settings import FakeSettings
from app.ml import trainer as trainer_mod
from app.ml.extractor import DEFAULT_OUTPUT, OUTPUT_MODES, DinoExtractor, Extractor
from app.ml.features import CachedFeatureStore
from app.ml.heads import FEATURES_GLOBAL_TILES, HeadInput
from app.ml.hierarchical import HIERARCHICAL_KINDS
from app.ml.patch_heads import PATCH_KINDS
from app.ml.predictor import SklearnPredictor
from app.ml.trainer import ARTIFACT_FILE, CV_RESULTS_FILE, SEED, ClassifierArtifact, SklearnTrainer
from app.ml.view_heads import VIEW_KINDS, normalized_tile_boxes
from app.store.db import Database

# SklearnPredictor で --kind と推論時間を測る特徴の形式。座標つき・パッチ特徴のヘッドは、評価用の特徴に座標が
# ないことがある（古いキャッシュ）ので、ヘッドを直接呼んで推論時間だけを測る（本番の分類は特徴ストアが補う）
PREDICTOR_FORMATS = frozenset({FEATURES_GLOBAL_TILES})
EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
REPO_ROOT = Path(__file__).resolve().parents[2]
# 設定の JSON で上書きできる FakeSettings の属性
SETTING_KEYS = {
    "long_side",
    "tile_overlap",
    "min_short_side",
    "batch_size",
    "model_id",
    "model_path",
    "train_with_tiles",
    "global_weight",
    "second_stage",
    "min_class_size",
    "tau1",
    "tau2",
    "head",
}
TIMINGS_FILE = "eval_timings.json"
HASHES_FILE = "eval_hashes.json"
INFER_IMAGES = 200  # infer_ms を測る画像の枚数
RUNS_DIR = "eval_runs"  # 実行ごとの記録（画像集合・分割・乱数シード・設定・計測結果）。実行ごとに新しいファイル


@dataclass
class Row:
    name: str
    error: str | None = None
    accuracy: float | None = None
    top3: float | None = None
    unknown_rate: float | None = None
    hold_rate: float | None = None
    sec_per_img: float | None = None
    extracted: int = 0
    vram_mb: float | None = None
    kinds: dict[str, float | None] = field(default_factory=dict)
    cv_folds: int | None = None
    seed: int = SEED
    train_sec: float | None = None
    train_steps: int | None = None
    train_vram_mb: float | None = None
    infer_ms: float | None = None
    artifact_kb: float | None = None
    pass_errors: int | None = None
    by_tiles: dict[str, tuple[float, int]] = field(default_factory=dict)  # タイル枚数 → (正解率, 画像数)
    recall: dict[str, float] = field(default_factory=dict)  # 分類対象別の再現率（記録のみ）
    feat_kb: float | None = None
    load_ms: float | None = None
    patch_tokens: float | None = None
    patch_grids: dict[str, int] = field(default_factory=dict)  # パッチ格子の形（縦x横）→ 画像数（記録のみ）
    rss_mb: float | None = None


def image_set_digest(samples: Sequence[TrainingSample]) -> str:
    """画像集合の識別子。(sha256, 分類対象, 振り分け先) の並びから作る。同じ集合なら実行間で同じ値。"""
    h = hashlib.sha256()
    for x in sorted(samples, key=lambda x: (x.ref.sha256, x.target, x.dest_path)):
        h.update(f"{x.ref.sha256}\t{x.target}\t{x.dest_path}\n".encode())
    return h.hexdigest()


def run_record(
    cfg: dict[str, Any], samples: Sequence[TrainingSample], row: Row, signature: str | None
) -> dict[str, Any]:
    """1設定ぶんの記録。分割は trainer の層化 K 分割（random_state=seed、K=cv_folds）で決まる。"""
    return {
        "config": cfg,
        "feature_signature": signature,
        "image_set": {"n_images": len(samples), "digest": image_set_digest(samples)},
        "split": {"kind": "stratified_kfold_by_target", "seed": row.seed, "n_splits": row.cv_folds},
        "result": {k: v for k, v in asdict(row).items() if k != "name"},
    }


def write_run_record(work: Path, records: Sequence[dict[str, Any]]) -> Path:
    """work/eval_runs/ に新しいファイルとして書く。既存の記録や使用中の版は上書きしない。"""
    d = work / RUNS_DIR
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')}.json"
    with open(path, "x", encoding="utf-8") as fh:  # 'x'：同名があれば失敗させる
        json.dump({"created_at": datetime.now(UTC).isoformat(), "runs": list(records)}, fh, ensure_ascii=False, indent=1)
    return path


def _is_inside(path: Path, root: Path) -> bool:
    p, r = path.resolve(), root.resolve()
    return p == r or p.is_relative_to(r) or r.is_relative_to(p)


def check_work_dir(work: Path, library: Path, kinds: Sequence[Path]) -> None:
    """作業用 data_dir がリポジトリ・正解フォルダ・評価用フォルダと重ならないことを確かめる。"""
    for other, label in [(REPO_ROOT, "リポジトリ"), (library, "正解フォルダ"), *[(k, "評価用フォルダ") for k in kinds]]:
        if _is_inside(work, other):
            raise SystemExit(f"--work-dir は{label}（{other}）と重ならない場所に置く: {work}")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Hasher:
    """パス・サイズ・更新時刻をキーにした sha256 のキャッシュ（作業フォルダに保存）。"""

    def __init__(self, work: Path) -> None:
        self._file = work / HASHES_FILE
        self._cache: dict[str, str] = json.loads(self._file.read_text("utf-8")) if self._file.is_file() else {}

    def sha(self, path: Path) -> str:
        st = path.stat()
        key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
        if key not in self._cache:
            self._cache[key] = _sha256(path)
        return self._cache[key]

    def save(self) -> None:
        self._file.write_text(json.dumps(self._cache), "utf-8")


def collect_samples(root: Path, hasher: Hasher) -> list[TrainingSample]:
    """root 直下のフォルダ＝分類対象、画像のあるフォルダ＝振り分け先。root 直下の画像は対象外。"""
    out: list[TrainingSample] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in EXTS:
            continue
        rel = p.relative_to(root)
        if len(rel.parts) < 2 or any(part.startswith(".") for part in rel.parts):
            continue
        try:
            sha = hasher.sha(p)
        except OSError:
            continue
        out.append(TrainingSample(ImageRef(sha, p), rel.parts[0], rel.parent.as_posix()))
    return out


def load_configs(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text("utf-8"))
    if not isinstance(raw, list) or not raw:
        raise SystemExit("--configs は設定の JSON 配列（1 件以上）")
    names: set[str] = set()
    for c in raw:
        if not isinstance(c, dict) or not c.get("name"):
            raise SystemExit(f"設定に name がない: {c}")
        if c["name"] in names:
            raise SystemExit(f"設定名が重複: {c['name']}")
        names.add(c["name"])
        unknown = set(c) - SETTING_KEYS - {"name", "output", "seed", "patch_grid"}
        if unknown:
            raise SystemExit(f"設定 {c['name']} に未知のキー: {sorted(unknown)}")
        if c.get("output", DEFAULT_OUTPUT) not in OUTPUT_MODES:
            raise SystemExit(f"設定 {c['name']} の output は {OUTPUT_MODES} のいずれか")
        grid = c.get("patch_grid")
        if grid is not None and (isinstance(grid, bool) or not isinstance(grid, int) or grid < 0):
            raise SystemExit(f"設定 {c['name']} の patch_grid は 0 以上の整数（0 は全パッチ）")
        if grid is not None and c.get("train_with_tiles") and c.get("head") not in HIERARCHICAL_KINDS:
            raise SystemExit(f"設定 {c['name']}：patch_grid の特徴はタイルを作らない（train_with_tiles と併用できない）")
        if (c.get("head") in PATCH_KINDS or c.get("head") in HIERARCHICAL_KINDS) and grid is None:
            raise SystemExit(f"設定 {c['name']}：head {c['head']} には patch_grid が必要")
        if c.get("head") in HIERARCHICAL_KINDS and not c.get("train_with_tiles"):
            raise SystemExit(f"設定 {c['name']}：階層型には train_with_tiles が必要")
    return raw


class Evaluator:
    def __init__(self, work: Path, fake: bool) -> None:
        self.work = work
        self.fake = fake
        work.mkdir(parents=True, exist_ok=True)
        self.db = Database(work / "data" / "dino.sqlite3")
        self.db.migrate()
        self.hasher = Hasher(work)
        tf = work / TIMINGS_FILE
        self.timings: dict[str, float] = json.loads(tf.read_text("utf-8")) if tf.is_file() else {}
        self._extractors: dict[tuple[str, str, str], Extractor] = {}
        self.signatures: dict[str, str] = {}  # 設定名 → 特徴の署名（記録用）

    # 抽出器はモデル・出力ごとに1つ作って設定間で共有する（重みの読み直しを避ける）
    def _extractor(self, model_id: str, model_path: Path | None, output: str) -> Extractor:
        key = (model_id, str(model_path), output)
        if key not in self._extractors:
            if self.fake:
                from app.pipeline.fake_extractor import ColorExtractor

                self._extractors[key] = ColorExtractor()
            else:
                self._extractors[key] = DinoExtractor(model_id, model_path, output=output)
        return self._extractors[key]

    def close(self) -> None:
        for ex in self._extractors.values():
            ex.close()
        self.hasher.save()
        (self.work / TIMINGS_FILE).write_text(json.dumps(self.timings, indent=1), "utf-8")

    def _settings(self, cfg: dict[str, Any]) -> FakeSettings:
        s = FakeSettings(self.work)
        s.data_dir = self.work / "data"
        for k in SETTING_KEYS & set(cfg):
            v = cfg[k]
            setattr(s, k, Path(v) if k == "model_path" and v else v)
        if self.fake:
            from app.pipeline.fake_extractor import FAKE_MODEL_ID

            s.model_id, s.model_path = FAKE_MODEL_ID, None  # 実モデルのキャッシュと混ぜない
        return s

    def _extract(
        self,
        store: CachedFeatureStore,
        samples: Sequence[TrainingSample],
        need: FeatureNeed | None = None,
    ) -> tuple[dict[str, ImageFeatures], int, float]:
        """(特徴, 抽出した枚数, 抽出にかかった秒) を返す。"""
        last: list[ProgressDetail | None] = [None]

        def on_progress(done: int, total: int, phase: str, detail: ProgressDetail | None = None, /) -> None:
            last[0] = detail

        refs = [s.ref for s in samples]
        t0 = time.perf_counter()
        res = store.get_or_compute(refs, on_progress, need)
        dt = time.perf_counter() - t0
        n = last[0].computed if last[0] is not None else 0
        return res.features, n, dt

    def run(
        self,
        cfg: dict[str, Any],
        samples: Sequence[TrainingSample],
        kinds: dict[str, list[TrainingSample]],
    ) -> Row:
        row = Row(cfg["name"], seed=int(cfg.get("seed", SEED)))
        s = self._settings(cfg)
        output = cfg.get("output", DEFAULT_OUTPUT)
        ex = self._extractor(s.model_id, s.model_path, output)
        store = CachedFeatureStore(s, self.db, extractor=ex, output_mode=output, patch_grid=cfg.get("patch_grid"),
                                   view_patches=cfg.get("head") in HIERARCHICAL_KINDS)
        try:
            torch = _torch()
            if torch is not None:
                torch.cuda.reset_peak_memory_stats()
            head_name = cfg.get("head")
            need = FeatureNeed(
                patch_grid=cfg.get("patch_grid"),
                tile_boxes=bool(
                    cfg.get("train_with_tiles")
                    and (
                        head_name in HIERARCHICAL_KINDS
                        or (head_name in VIEW_KINDS and VIEW_KINDS[head_name][1])
                    )
                ),
                view_patches=head_name in HIERARCHICAL_KINDS,
            )
            feats, n, dt = self._extract(store, samples, need)
            # パッチつきの特徴のヘッドは --kind を評価しない（SklearnPredictor で分類できない）ので、評価用フォルダは抽出しない
            for ks in kinds.values() if cfg.get("patch_grid") is None else []:
                f, n2, dt2 = self._extract(store, ks, need)
                feats.update(f)
                n, dt = n + n2, dt + dt2
            row.extracted = n
            tkey = f"{store.signature()}"
            self.signatures[cfg["name"]] = tkey
            if n:
                self.timings[tkey] = dt / n
                if torch is not None:
                    row.vram_mb = torch.cuda.max_memory_allocated() / 2**20
            row.sec_per_img = self.timings.get(tkey)
            row.feat_kb, row.load_ms = storage_cost(store, samples)
            grids = [f.patches.shape[:2] for x in samples if (f := feats.get(x.ref.sha256)) is not None and f.patches is not None]
            if grids:
                row.patch_tokens = float(np.mean([h * w for h, w in grids]))
                row.patch_grids = {f"{h}x{w}": n for (h, w), n in sorted(Counter(grids).items())}
            else:
                view_totals = [
                    sum(len(p) for p in f.view_patches)
                    for x in samples
                    if (f := feats.get(x.ref.sha256)) is not None and f.view_patches is not None
                ]
                if view_totals:
                    row.patch_tokens = float(np.mean(view_totals))

            store.release()  # 学習のピーク VRAM に抽出器を入れない
            if torch is not None:
                torch.cuda.reset_peak_memory_stats()
            trainer_mod.SEED = row.seed  # 分割と学習の乱数（trainer は呼び出し時にモジュールの SEED を読む）
            try:
                bundle = SklearnTrainer(s).fit(samples, feats, store.signature())
            finally:
                trainer_mod.SEED = SEED
            if torch is not None:
                row.train_vram_mb = torch.cuda.max_memory_allocated() / 2**20
            m = bundle.metrics
            row.train_sec = m["duration_sec"]
            row.recall = {t["target"]: t["recall"] for t in m["stage1"]["per_target"]}
            art: ClassifierArtifact = joblib.load(bundle.artifact_dir / ARTIFACT_FILE)
            row.artifact_kb = (bundle.artifact_dir / ARTIFACT_FILE).stat().st_size / 1024
            row.train_steps = (art.head_config or {}).get("train_steps")
            row.cv_folds = m["cv_folds"]
            row.accuracy, row.top3 = m["accuracy"], m["top3_accuracy"]
            row.unknown_rate = m["unknown_detection"]["mean_rate"]
            tau1 = s.tau1 if s.tau1 is not None else bundle.thresholds["tau1"]
            tau2 = s.tau2 if s.tau2 is not None else bundle.thresholds["tau2"]
            p = np.asarray(m["cv_scores"]["max_prob"])
            sim = np.asarray(m["cv_scores"]["max_sim"])
            row.hold_rate = float(np.mean((p < tau1) | (sim < tau2))) if len(p) else None
            cv = json.loads((bundle.artifact_dir / CV_RESULTS_FILE).read_text("utf-8"))["items"]
            row.pass_errors, row.by_tiles = cv_breakdown(cv, feats, bool(s.second_stage), float(tau1), float(tau2))

            predictor = SklearnPredictor(s)
            row.infer_ms = infer_ms(predictor, bundle, art, samples, feats, s)
            if art.required_features() not in PREDICTOR_FORMATS:
                return row  # 座標つき・パッチ特徴のヘッドは --kind を測らない（空欄）
            train_shas = {x.ref.sha256 for x in samples}
            for kname, ks in kinds.items():
                hits = total = 0
                for x in ks:
                    f1 = feats.get(x.ref.sha256)
                    if f1 is None or x.ref.sha256 in train_shas:
                        continue
                    pred = predictor.predict(f1, bundle, 1)
                    total += 1
                    hits += int(bool(pred.candidates) and pred.candidates[0].target == x.target)
                row.kinds[kname] = hits / total if total else None
        except AppError as exc:
            row.error = f"{exc.code}: {exc}"
        except Exception as exc:  # 1 設定の失敗（重みの取得など）で全体を止めない
            row.error = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            store.release()
            row.rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux は KiB
        return row


def storage_cost(store: CachedFeatureStore, samples: Sequence[TrainingSample]) -> tuple[float | None, float | None]:
    """(キャッシュの 1 枚あたりの KiB, 読み込みの 1 枚あたりのミリ秒)。読み込みはパッチ格子を全部読むまでを測る。"""
    shas = list(dict.fromkeys(x.ref.sha256 for x in samples))
    sizes = [b for sha in shas if (b := store.stored_bytes(sha))]
    refs = list({x.ref.sha256: x.ref for x in samples}.values())[:INFER_IMAGES]
    if not sizes or not refs:
        return None, None
    t0 = time.perf_counter()
    loaded = store.get_or_compute(refs).features
    for f in loaded.values():
        if f.patches is not None:
            np.asarray(f.patches, dtype=np.float32)  # メモリマップを実際に読む
        if f.view_patches is not None:
            for patch in f.view_patches:
                np.asarray(patch, dtype=np.float32)
    dt = time.perf_counter() - t0
    return float(np.mean(sizes)) / 1024, dt / max(1, len(loaded)) * 1000


def cv_breakdown(
    items: Sequence[dict[str, Any]], feats: dict[str, ImageFeatures], second_stage: bool, tau1: float, tau2: float
) -> tuple[int, dict[str, tuple[float, int]]]:
    """cv_results.json の項目から (通過した誤りの数, タイル枚数別の (第1候補の正解率, 画像数))。"""
    errors = 0
    groups: dict[int, list[int]] = {}
    for it in items:
        truth = it["truth_dest"] if second_stage else it["truth_target"]
        ok = bool(it["candidates"]) and it["candidates"][0]["path"] == truth
        if not ok and it["max_prob"] >= tau1 and it["max_sim"] >= tau2:
            errors += 1
        f = feats.get(it["sha256"])
        n_tiles = int(np.asarray(f.tile_vecs).reshape(-1, len(f.global_vec)).shape[0]) if f is not None else -1
        groups.setdefault(n_tiles, []).append(int(ok))
    return errors, {str(k): (float(np.mean(v)), len(v)) for k, v in sorted(groups.items())}


def infer_ms(
    predictor: SklearnPredictor,
    bundle: Any,
    art: ClassifierArtifact,
    samples: Sequence[TrainingSample],
    feats: dict[str, ImageFeatures],
    s: FakeSettings,
) -> float | None:
    """1 枚ずつ予測したときの 1 枚あたりのミリ秒（最大 INFER_IMAGES 枚。学習画像で測る。速さだけを見る）。"""
    xs = [x for x in samples if x.ref.sha256 in feats][:INFER_IMAGES]
    if not xs:
        return None
    if art.required_features() in PREDICTOR_FORMATS:
        predictor.predict(feats[xs[0].ref.sha256], bundle, 3)  # 成果物の読み込みを計測に入れない
        t0 = time.perf_counter()
        for x in xs:
            predictor.predict(feats[x.ref.sha256], bundle, 3)
        return (time.perf_counter() - t0) / len(xs) * 1000
    head = art.image_head()
    use_xy = art.head in VIEW_KINDS and VIEW_KINDS[art.head][1] and art.train_with_tiles
    inputs = []
    for x in xs:
        f = feats[x.ref.sha256]
        if art.head in HIERARCHICAL_KINDS:
            inputs.append(trainer_mod.head_input(art.head, bool(art.train_with_tiles), f))
            continue
        boxes = normalized_tile_boxes(x.ref.abs_path, float(s.tile_overlap), int(s.min_short_side)) if use_xy else None
        patches = None if f.patches is None else [f.patches.reshape(-1, f.patches.shape[-1])]
        inputs.append(HeadInput(f.global_vec, f.tile_vecs, boxes, patches=patches, cls_vec=f.cls_vec))
    head.predict_images(inputs[:1], float(s.global_weight), bool(art.train_with_tiles))  # モデルの組み立てを計測に入れない
    t0 = time.perf_counter()
    for inp in inputs:
        head.predict_images([inp], float(s.global_weight), bool(art.train_with_tiles))
    return (time.perf_counter() - t0) / len(inputs) * 1000


def _torch() -> Any:
    try:
        import torch
    except ImportError:
        return None
    return torch if torch.cuda.is_available() else None


def render(rows: Sequence[Row], kind_names: Sequence[str], fmt: str) -> str:
    head = ["config", "accuracy", "top3", "unknown_rate", "hold_rate", "sec_per_img", "extracted", "vram_mb"]
    head += ["train_sec", "train_steps", "train_vram_mb", "infer_ms", "artifact_kb", "pass_errors", "by_tiles"]
    head += ["feat_kb", "load_ms", "patch_tokens", "rss_mb"]
    head += [f"kind:{k}" for k in kind_names] + ["error"]

    def f(v: float | None, nd: int = 3) -> str:
        return "" if v is None else f"{v:.{nd}f}"

    table = [
        [r.name, f(r.accuracy), f(r.top3), f(r.unknown_rate), f(r.hold_rate), f(r.sec_per_img), str(r.extracted), f(r.vram_mb, 0)]
        + [f(r.train_sec, 1), "" if r.train_steps is None else str(r.train_steps), f(r.train_vram_mb, 0), f(r.infer_ms, 2)]
        + [f(r.artifact_kb, 0), "" if r.pass_errors is None else str(r.pass_errors)]
        + [" ".join(f"{k}={a:.3f}({n})" for k, (a, n) in r.by_tiles.items())]
        + [f(r.feat_kb, 1), f(r.load_ms, 2), f(r.patch_tokens, 1), f(r.rss_mb, 0)]
        + [f(r.kinds.get(k)) for k in kind_names]
        + [r.error or ""]
        for r in rows
    ]
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(head)
        w.writerows(table)
        return buf.getvalue()
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(c.replace("|", "/") for c in r) + " |" for r in table]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("library_root", type=Path)
    ap.add_argument("--configs", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--kind", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--format", choices=["md", "csv"], default="md")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args(argv)

    kind_paths: dict[str, Path] = {}
    for k in a.kind:
        name, sep, path = k.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--kind は NAME=PATH の形: {k}")
        kind_paths[name] = Path(path)
    if not a.library_root.is_dir():
        raise SystemExit(f"正解フォルダがない: {a.library_root}")
    check_work_dir(a.work_dir, a.library_root, list(kind_paths.values()))
    configs = load_configs(a.configs)

    ev = Evaluator(a.work_dir, a.fake)
    try:
        samples = collect_samples(a.library_root, ev.hasher)
        kinds = {n: collect_samples(p, ev.hasher) for n, p in kind_paths.items()}
        if not samples:
            raise SystemExit("正解フォルダに画像がない")
        print(f"samples={len(samples)} kinds={ {n: len(v) for n, v in kinds.items()} }", file=sys.stderr)
        rows = []
        records = []
        for cfg in configs:
            print(f"running {cfg['name']} ...", file=sys.stderr)
            rows.append(ev.run(cfg, samples, kinds))
            records.append(run_record(cfg, samples, rows[-1], ev.signatures.get(cfg["name"])))
        print(f"record: {write_run_record(a.work_dir, records)}", file=sys.stderr)
    finally:
        ev.close()
    text = render(rows, list(kinds), a.format)
    if a.output:
        a.output.write_text(text, "utf-8-sig" if a.format == "csv" else "utf-8")
    print(text, end="")
    return 1 if all(r.error for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
