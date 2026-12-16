"""学習ジョブ・分類ジョブの組み立て（TE-1、TE-2）。

インターフェースだけに依存し、API ルーターから `make_*_job` で作った関数を JobRunner へ渡す。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.contracts.api_models import TrainSummary, TrainWarning
from app.contracts.errors import AppError
from app.contracts.interfaces import (
    FeatureStore,
    InboxIndex,
    LibraryIndex,
    ModelStore,
    PredictionWriter,
    Predictor,
    Settings,
    Trainer,
)
from app.contracts.types import ImageRef, JobFn, ModelBundle, ProgressDetail, ProgressFn

logger = logging.getLogger("dino.pipeline")

MAX_FAILURES = 100
CLASSIFY_CHUNK = 64  # 画像ごとの保存を、この枚数ぶんの特徴抽出ごとにまとめる


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _failure_list(
    failures: dict[str, str], paths: dict[str, str]
) -> list[dict[str, str]]:
    return [
        {"path": paths.get(sha, sha), "reason": reason}
        for sha, reason in list(failures.items())[:MAX_FAILURES]
    ]


def _release_on_cancel(features: FeatureStore, fn: JobFn) -> JobFn:
    """中止（JOB_CANCELLED）で止まったら、抽出器のモデルを GPU から外してから送出し直す。

    中止は scan・fit など特徴抽出の外でも起きる（前のジョブで読んだモデルが残っている）ので、ジョブの単位で外す。
    """

    def job(on_progress: ProgressFn) -> dict[str, Any] | None:
        try:
            return fn(on_progress)
        except AppError as e:
            if e.code == "JOB_CANCELLED":
                features.release()
            raise

    return job


def make_train_job(
    settings: Settings,
    library: LibraryIndex,
    features: FeatureStore,
    trainer: Trainer,
    models: ModelStore,
    writer: PredictionWriter,
) -> JobFn:
    def job(on_progress: ProgressFn) -> dict[str, Any]:
        samples = library.training_samples(on_progress)
        signature = features.signature()
        refs = [s.ref for s in samples]
        result = features.get_or_compute(refs, on_progress)
        root = settings.library_root
        paths = {s.ref.sha256: _display_path(s.ref.abs_path, root) for s in samples}
        used = [s for s in samples if s.ref.sha256 in result.features]
        # 順序は固定：fit → save → activate → invalidate_all
        bundle = trainer.fit(used, result.features, signature, on_progress)
        saved = models.save(bundle)
        models.activate(saved.version)
        writer.invalidate_all()
        return {
            "model_version": saved.version,
            "n_images": len(used),
            "n_failed": len(result.failures),
            "failures": _failure_list(result.failures, paths),
        }

    return _release_on_cancel(features, job)


def usable_model(models: ModelStore) -> ModelBundle:
    """使用中の版を返す。なし・使用不可なら MODEL_NOT_READY。"""
    bundle = models.current()
    if bundle is None:
        raise AppError("MODEL_NOT_READY", "no active model; train first")
    ok, reason = models.is_usable(bundle)
    if not ok:
        raise AppError("MODEL_NOT_READY", reason or "active model is not usable")
    return bundle


def _add_detail(a: ProgressDetail, b: ProgressDetail | None) -> ProgressDetail:
    """分類の内訳の累計。todo は塊ごとにしか分からないので持たない（残り時間は残りの枚数から出す）。"""
    if b is None:
        return a
    return ProgressDetail(
        computed=a.computed + b.computed, cached=a.cached + b.cached, failed=a.failed + b.failed
    )


def make_classify_job(
    settings: Settings,
    inbox: InboxIndex,
    features: FeatureStore,
    predictor: Predictor,
    models: ModelStore,
    writer: PredictionWriter,
    item_ids: Sequence[str] | None,
) -> JobFn:
    def job(on_progress: ProgressFn) -> dict[str, Any]:
        # 投入後に学習ジョブが先に終わることがあるため、版はジョブの中で取り直す
        bundle = usable_model(models)
        writer.prune(inbox.active_item_ids())
        pending = inbox.pending(item_ids)
        total = len(pending)
        n_done = 0
        n_failed = 0
        failed: dict[str, str] = {}
        names: dict[str, str] = {}
        # 特徴抽出の内訳は塊ごとに 0 から数え直されるので、済んだ塊のぶんを足して報告する
        acc = ProgressDetail()
        for start in range(0, total, CLASSIFY_CHUNK):
            chunk = pending[start : start + CLASSIFY_CHUNK]
            refs: list[ImageRef] = [ref for _, ref in chunk]
            names.update({ref.sha256: ref.abs_path.name for ref in refs})

            last: list[ProgressDetail | None] = [None]

            def extract_progress(
                done: int,
                _total: int,
                phase: str,
                detail: ProgressDetail | None = None,
                *,
                base: int = start,
                prev: ProgressDetail = acc,
                last: list[ProgressDetail | None] = last,
            ) -> None:
                last[0] = detail
                on_progress(base + done, total, phase, _add_detail(prev, detail))

            result = features.get_or_compute(refs, extract_progress)
            acc = _add_detail(acc, last[0])
            for item_id, ref in chunk:
                feat = result.features.get(ref.sha256)
                if feat is None:
                    n_failed += 1
                    failed.setdefault(ref.sha256, result.failures.get(ref.sha256, "unknown"))
                    continue
                try:
                    pred = predictor.predict(feat, bundle, settings.top_k)
                    writer.put(item_id, pred)
                    inbox.mark_predicted(item_id, pred.flags)
                except AppError:
                    raise
                except Exception as exc:  # noqa: BLE001 - 1枚の失敗で全体を止めない
                    logger.exception("classify failed for %s", item_id)
                    n_failed += 1
                    failed.setdefault(ref.sha256, f"{type(exc).__name__}: {exc}")
                    continue
                n_done += 1
            on_progress(start + len(chunk), total, "predict", acc)
        return {
            "n_classified": n_done,
            "n_failed": n_failed,
            "failures": _failure_list(failed, names),
        }

    return _release_on_cancel(features, job)


def build_train_summary(
    library: LibraryIndex, features: FeatureStore, models: ModelStore
) -> TrainSummary:
    # 要求の中ではハッシュを計算しない（大きなライブラリでは数十分かかる）。未計算の画像は未キャッシュに数える
    s = library.summary()
    n_uncached = s.n_unhashed + sum(1 for sha in s.sha256s if not features.has(sha))
    current = models.current()
    # 前回の学習に使った sha の一覧は持たないため、枚数の差で近似する（減った場合は 0）
    new = max(0, s.n_images - current.n_images) if current else s.n_images
    return TrainSummary(
        n_targets=s.n_targets,
        n_destinations=s.n_destinations,
        n_images=s.n_images,
        n_new_since_last=new,
        n_uncached=n_uncached,
        last_model_version=current.version if current else None,
        warnings=[TrainWarning.model_validate(vars(w)) for w in s.warnings],
    )
