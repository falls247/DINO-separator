"""学習済みモデルの版管理（TC）。

- 成果物：`<data_dir>/models/v{n}/`（model.joblib と meta.json）。DB の models テーブルは要約
- 版番号は AUTOINCREMENT で、削除した版の番号は再利用しない
- 古い版は消さない。設定 training.auto_prune_history が true のときだけ、直近 KEEP_VERSIONS 件と使用中の版を残して削除する
"""

from __future__ import annotations

import builtins
import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import Row
from typing import Any

from app.contracts.errors import AppError
from app.contracts.interfaces import Settings
from app.contracts.types import FeatureNeed, FeatureSignature, ModelBundle, bundle_need
from app.ml.mlp_head import torch_available
from app.ml.trainer import ARTIFACT_FILE, HEADS, TORCH_INFERENCE_HEADS
from app.store.db import Database

KEEP_VERSIONS = 5
META_FILE = "meta.json"


class SqliteModelStore:
    """ModelStore の実装。current_signature は、要る特徴（FeatureNeed）ごとの現在の署名
    （TE が FeatureStore.signature を渡す）。is_usable は版の要る特徴（bundle_need）の署名と比べる。"""

    def __init__(
        self,
        settings: Settings,
        db: Database,
        current_signature: Callable[[FeatureNeed], FeatureSignature],
    ) -> None:
        self._s = settings
        self._db = db
        self._sig = current_signature

    # ---- helpers
    def _models_dir(self) -> Path:
        return Path(self._s.data_dir) / "models"

    def _to_bundle(self, row: Row) -> ModelBundle:
        art = Path(self._s.data_dir) / row["artifact_rel"]
        metrics: dict[str, Any] = {}
        meta = art / META_FILE
        if meta.is_file():
            try:
                metrics = json.loads(meta.read_text(encoding="utf-8")).get("metrics", {})
            except (OSError, ValueError):
                metrics = {}
        return ModelBundle(
            version=row["version"],
            artifact_dir=art,
            metrics=metrics,
            thresholds={"tau1": row["tau1"], "tau2": row["tau2"]},
            signature=FeatureSignature(
                row["model_id"], row["preprocess_version"], row["params"]
            ),
            feature_dim=row["feature_dim"],
            n_images=row["n_images"],
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ---- ModelStore
    def save(self, bundle: ModelBundle) -> ModelBundle:
        created = bundle.created_at
        if created.tzinfo is None:
            created = created.replace(tzinfo=UTC)
        src = bundle.artifact_dir
        if not (src / ARTIFACT_FILE).is_file():
            raise AppError("INTERNAL", f"model artifact is missing: {src / ARTIFACT_FILE}")
        with self._db.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO models(created_at, model_id, preprocess_version, feature_dim, "
                "n_images, accuracy, top3_accuracy, tau1, tau2, params) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    created.astimezone(UTC).isoformat(),
                    bundle.signature.model_id,
                    bundle.signature.preprocess_version,
                    bundle.feature_dim,
                    bundle.n_images,
                    bundle.metrics.get("accuracy"),
                    bundle.metrics.get("top3_accuracy"),
                    float(bundle.thresholds.get("tau1", 0.0)),
                    float(bundle.thresholds.get("tau2", 0.0)),
                    bundle.signature.params,
                ),
            )
            version = int(cur.lastrowid or 0)
            rel = f"models/v{version}"
            dest = Path(self._s.data_dir) / rel
            (src / META_FILE).write_text(
                json.dumps(
                    {
                        "version": version,
                        "created_at": created.astimezone(UTC).isoformat(),
                        "model_id": bundle.signature.model_id,
                        "preprocess_version": bundle.signature.preprocess_version,
                        "params": bundle.signature.params,
                        "feature_dim": bundle.feature_dim,
                        "n_images": bundle.n_images,
                        "thresholds": bundle.thresholds,
                        "metrics": bundle.metrics,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            if dest.exists():
                shutil.rmtree(dest)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            conn.execute("UPDATE models SET artifact_rel=? WHERE version=?", (rel, version))
        self._prune()
        saved = self.get(version)
        assert saved is not None
        return saved

    def _prune(self) -> None:
        if not self._s.auto_prune_history:
            return
        with self._db.transaction() as conn:
            rows = conn.execute(
                "SELECT version, artifact_rel, active FROM models ORDER BY version DESC"
            ).fetchall()
            drop = [r for r in rows[KEEP_VERSIONS:] if not r["active"]]
            for r in drop:
                conn.execute("DELETE FROM models WHERE version=?", (r["version"],))
        for r in drop:
            shutil.rmtree(Path(self._s.data_dir) / r["artifact_rel"], ignore_errors=True)

    def activate(self, version: int) -> bool:
        bundle = self.get(version)
        if bundle is None:
            raise AppError("NOT_FOUND", f"model version not found: {version}")
        ok, reason = self.is_usable(bundle)
        if not ok:
            raise AppError("MODEL_NOT_READY", reason or "model is not usable")
        with self._db.transaction() as conn:
            row = conn.execute("SELECT active FROM models WHERE version=?", (version,)).fetchone()
            if row is None:
                raise AppError("NOT_FOUND", f"model version not found: {version}")
            if row["active"]:
                return False
            conn.execute("UPDATE models SET active=0 WHERE active=1")
            conn.execute("UPDATE models SET active=1 WHERE version=?", (version,))
        return True

    def current(self) -> ModelBundle | None:
        """使用中の版。使用不可になっていても返す（is_usable で確認すること）。"""
        with self._db.connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE active=1").fetchone()
        return self._to_bundle(row) if row is not None else None

    def list(self) -> builtins.list[ModelBundle]:
        with self._db.connect() as conn:
            rows = conn.execute("SELECT * FROM models ORDER BY version DESC").fetchall()
        return [self._to_bundle(r) for r in rows]

    def get(self, version: int) -> ModelBundle | None:
        with self._db.connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE version=?", (version,)).fetchone()
        return self._to_bundle(row) if row is not None else None

    def is_usable(self, bundle: ModelBundle) -> tuple[bool, str | None]:
        """署名（版の学習方法が要る特徴の構成）、推論に要る torch、成果物のファイルを確かめる。model.joblib は読まない。"""
        head = bundle.metrics.get("head") or "logreg"
        if head not in HEADS:
            return False, f"unknown classifier head: {head}"
        need = bundle_need(bundle.metrics)
        if need is None:
            return False, "patch grid is not recorded for this model (train it again)"
        if head in TORCH_INFERENCE_HEADS and not torch_available():
            return False, f"torch is required to classify with this model (head: {head})"
        cur = self._sig(need)
        if bundle.signature.model_id != cur.model_id:
            return False, (
                f"model_id mismatch (trained: {bundle.signature.model_id}, current: {cur.model_id})"
            )
        if bundle.signature.preprocess_version != cur.preprocess_version:
            return False, (
                "preprocess_version mismatch "
                f"(trained: {bundle.signature.preprocess_version}, current: {cur.preprocess_version})"
            )
        if bundle.signature.params != cur.params:
            return False, (
                f"preprocess params mismatch (trained: {bundle.signature.params}, "
                f"current: {cur.params})"
            )
        for name in (ARTIFACT_FILE, META_FILE):
            if not (bundle.artifact_dir / name).is_file():
                return False, f"artifact file is missing: {name}"
        return True, None
