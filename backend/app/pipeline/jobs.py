"""学習ジョブ・分類ジョブの組み立て（TE-1、TE-2）。

インターフェースだけに依存し、API ルーターから `make_*_job` で作った関数を JobRunner へ渡す。
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, get_args

from app.contracts.api_models import HeadName, HeadStatus, TrainHeads, TrainSummary, TrainWarning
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
from app.contracts.types import (
    HIERARCHICAL_HEADS,
    PATCH_HEADS,
    VIEW_HEADS,
    FeatureNeed,
    ImageRef,
    JobFn,
    ModelBundle,
    ProgressDetail,
    ProgressFn,
    TrainPlan,
    bundle_need,
)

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


def train_problem(plan: TrainPlan, trainer: Trainer) -> str | None:
    """学習方法とタイルの設定で学習を始められない理由（画面にそのまま出す）。始められるなら None。

    タイルとの組み合わせはここで止める（Trainer は止めない。評価スクリプトの組み合わせを変えないため）。
    """
    reason = trainer.head_unavailable(plan.head)
    if reason is not None:
        return reason
    if plan.head in PATCH_HEADS and plan.train_with_tiles:
        return "画像の細部（パッチ）で判定する方法は全体画像だけを使う。「タイルも学習に使う」を外す"
    if plan.head in VIEW_HEADS | HIERARCHICAL_HEADS and not plan.train_with_tiles:
        return "全体とタイルをまとめて判定する方法はタイルが必要。「タイルも学習に使う」をオンにする"
    return None


def patch_bytes_per_image(grid: int, channels: int, long_side: int) -> int:
    """パッチ格子 1 枚の容量の上限（float16）。0 は全パッチ（長辺 long_side の正方形で見積もる）。"""
    cells = grid if grid > 0 else max(1, long_side // 16)
    return cells * cells * channels * 2


def n_uncached(library: LibraryIndex, features: FeatureStore, need: FeatureNeed | None) -> int:
    """need の特徴が未計算の画像の数（ハッシュ未計算の画像も数える）。ハッシュは計算しない。"""
    s = library.summary()
    return s.n_unhashed + sum(1 for sha in s.sha256s if not features.has(sha, need))


def storage_problem(
    plan: TrainPlan, settings: Settings, library: LibraryIndex, features: FeatureStore
) -> str | None:
    """パッチを保存する方法で、未計算の画像のパッチが data_dir の空きに入らない見込みなら理由。"""
    need = plan.need
    if need.patch_grid is None:
        return None
    try:
        free = shutil.disk_usage(settings.data_dir).free
    except OSError:
        return None  # 空きが分からないときは止めない
    per = patch_bytes_per_image(need.patch_grid, features.patch_channels(), int(settings.long_side))
    required = n_uncached(library, features, need) * per * (9 if need.view_patches else 1)
    if required > free:
        gib = 1024**3
        return (
            f"パッチの保存に約 {required / gib:.1f} GiB 要るが、データフォルダの空きが {free / gib:.1f} GiB しかない"
            "（パッチ格子を小さくするか、空きを増やす）"
        )
    return None


def check_train(
    settings: Settings, library: LibraryIndex, features: FeatureStore, trainer: Trainer
) -> TrainPlan:
    """学習の投入前の検査。始められなければ INVALID_SETTINGS（ジョブを作らない）。通れば開始時の設定を返す。"""
    plan = trainer.plan()
    problem = train_problem(plan, trainer) or storage_problem(plan, settings, library, features)
    if problem is not None:
        raise AppError("INVALID_SETTINGS", problem)
    return plan


def build_train_heads(settings: Settings, trainer: Trainer, features: FeatureStore) -> TrainHeads:
    """学習方法ごとの、今の環境・タイルの設定で学習を始められるか。

    Trainer が設定の学習方法を使わない構成（フェイクの特徴の構成は常に logreg）では、どれを選んでも実際の
    plan で学習するので、全種類に実際の plan の結果を返す（POST /api/train の検査と食い違わせない）。
    """
    plan = trainer.plan()
    forced = plan.head != str(settings.head)
    heads = []
    for h in get_args(HeadName):
        reason = train_problem(plan if forced else replace(plan, head=h), trainer)
        heads.append(HeadStatus(head=h, available=reason is None, reason=reason))
    try:
        free: int | None = shutil.disk_usage(settings.data_dir).free
    except OSError:
        free = None
    return TrainHeads(
        heads=heads,
        torch_available=trainer.head_unavailable("mlp") is None,
        gpu_available=trainer.gpu_available(),
        patch_channels=features.patch_channels(),
        free_bytes=free,
    )


def make_train_job(
    settings: Settings,
    library: LibraryIndex,
    features: FeatureStore,
    trainer: Trainer,
    models: ModelStore,
    writer: PredictionWriter,
    plan: TrainPlan | None = None,
) -> JobFn:
    """plan は投入時に読んだ設定（check_train の戻り値）。省略するとジョブの開始時に読む。"""

    def job(on_progress: ProgressFn) -> dict[str, Any]:
        p = plan or trainer.plan()
        samples = library.training_samples(on_progress)
        # 抽出・署名・学習は同じ plan の値を使う（パッチ特徴の方法ならパッチつきの構成）
        signature = features.signature(p.need)
        refs = [s.ref for s in samples]
        result = features.get_or_compute(refs, on_progress, p.need)
        root = settings.library_root
        paths = {s.ref.sha256: _display_path(s.ref.abs_path, root) for s in samples}
        used = [s for s in samples if s.ref.sha256 in result.features]
        # 順序は固定：fit → save → activate → invalidate_all
        bundle = trainer.fit(used, result.features, signature, on_progress, p)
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
        # 特徴は設定の学習方法ではなく、版の学習方法が要るもの（パッチ格子は版の記録）で取る
        need = bundle_need(bundle.metrics)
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

            result = features.get_or_compute(refs, extract_progress, need)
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
    library: LibraryIndex,
    features: FeatureStore,
    models: ModelStore,
    need: FeatureNeed | None = None,
) -> TrainSummary:
    """need は選択中の学習方法が要る特徴（TrainPlan.need）。未計算の数はその特徴で数える。"""
    # 要求の中ではハッシュを計算しない（大きなライブラリでは数十分かかる）。未計算の画像は未キャッシュに数える
    s = library.summary()
    uncached = s.n_unhashed + sum(1 for sha in s.sha256s if not features.has(sha, need))
    current = models.current()
    # 前回の学習に使った sha の一覧は持たないため、枚数の差で近似する（減った場合は 0）
    new = max(0, s.n_images - current.n_images) if current else s.n_images
    return TrainSummary(
        n_targets=s.n_targets,
        n_destinations=s.n_destinations,
        n_images=s.n_images,
        n_new_since_last=new,
        n_uncached=uncached,
        last_model_version=current.version if current else None,
        warnings=[TrainWarning.model_validate(vars(w)) for w in s.warnings],
    )
