"""data_dir の掃除（`uv run python -m app.maintenance prune`）。

掃除の対象は data_dir の中だけ。正解ルート・temp・該当なし保存先のファイルには触れない
（それらを消す関数は `store/fsops.remove_file_safely` の1つだけ）。data_dir 内の削除は `_delete_in` の
1か所に集め、data_dir の外・シンボリックリンク経由のパスは消さない。

- thumbs：受信箱（moved=0）と直近の操作履歴にない sha256 のサムネイル、古い版、残った一時ファイル
- models/_tmp：`fit` の一時フォルダ（起動時にも空にする）
- jobs：終了から一定日数を過ぎた行
- images：現在の正解ルートの外の行（`--images-outside-root` を付けたときだけ）
- features：`app.ml.features.prune`（モデル識別子は config.toml から読む）
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.core.config import ConfigSettings, resolve_config_path
from app.ml.features import model_identity
from app.ml.features import prune as prune_features
from app.store.db import Database
from app.store.thumbs import THUMB_VERSION

logger = logging.getLogger("dino.maintenance")

DB_FILE = "dino.sqlite3"
TMP_MODELS = Path("models") / "_tmp"
DEFAULT_KEEP_OPERATIONS = 100
DEFAULT_JOBS_DAYS = 30
STALE_TMP_SECONDS = 3600  # サムネイルの書き込み途中の一時ファイルは、これより古いものだけ消す
KINDS = ("thumbs", "models_tmp", "jobs", "images", "features")

Report = dict[str, dict[str, int]]


def _size(p: Path) -> int:
    try:
        if p.is_symlink():
            return 0
        if p.is_dir():
            return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())
        return p.stat().st_size
    except OSError:
        return 0


def _delete_in(data_dir: Path, target: Path) -> int:
    """data_dir 内のファイルまたはフォルダを消し、消したバイト数を返す。外側・リンクのパスは消さない。"""
    root = data_dir.resolve()
    if not target.parent.resolve().is_relative_to(root):
        raise ValueError(f"refusing to delete outside data_dir: {target}")
    if target.is_symlink():
        target.unlink()  # リンク自体だけ消す（先は触らない）
        return 0
    n = _size(target)
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink(missing_ok=True)
    return n


def clean_model_tmp(data_dir: Path, dry_run: bool = False) -> dict[str, int]:
    """models/_tmp の中身を消す。ジョブは起動時にすべて中断扱いなので、使用中のものはない。"""
    out = {"count": 0, "bytes": 0}
    root = data_dir / TMP_MODELS
    if not root.is_dir() or root.is_symlink():
        return out
    for child in sorted(root.iterdir()):
        out["count"] += 1
        if dry_run:
            out["bytes"] += _size(child)
        else:
            try:
                out["bytes"] += _delete_in(data_dir, child)
            except OSError as e:
                logger.warning("cannot remove %s: %s", child, e)
    return out


def _keep_shas(db: Database, keep_operations: int) -> set[str]:
    with db.connect() as conn:
        inbox = conn.execute("SELECT sha256 FROM inbox_items WHERE moved = 0").fetchall()
        ops = conn.execute(
            "SELECT sha256 FROM operations ORDER BY seq DESC LIMIT ?", (keep_operations,)
        ).fetchall()
    return {r["sha256"] for r in inbox} | {r["sha256"] for r in ops}


def prune_thumbs(
    db: Database, data_dir: Path, keep_operations: int = DEFAULT_KEEP_OPERATIONS, dry_run: bool = False
) -> dict[str, int]:
    keep = {f"{sha}.v{THUMB_VERSION}.webp" for sha in _keep_shas(db, keep_operations)}
    out = {"count": 0, "bytes": 0}
    root = data_dir / "thumbs"
    if not root.is_dir() or root.is_symlink():
        return out
    now = time.time()
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.name.startswith(".tmp-"):
            try:
                if now - p.stat().st_mtime < STALE_TMP_SECONDS:
                    continue
            except OSError:
                continue
        elif p.name in keep:
            continue
        out["count"] += 1
        out["bytes"] += _size(p) if dry_run else _delete_in(data_dir, p)
    if not dry_run:
        for d in sorted((x for x in root.rglob("*") if x.is_dir() and not x.is_symlink()), reverse=True):
            if not any(d.iterdir()):
                _delete_in(data_dir, d)
    return out


def prune_jobs(db: Database, days: int, dry_run: bool = False) -> dict[str, int]:
    cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat()
    where = "state IN ('succeeded','failed') AND finished_at IS NOT NULL AND finished_at < ?"
    with db.transaction() as conn:
        n = conn.execute(f"SELECT COUNT(*) FROM jobs WHERE {where}", (cutoff,)).fetchone()[0]
        if not dry_run:
            conn.execute(f"DELETE FROM jobs WHERE {where}", (cutoff,))
    return {"count": n, "bytes": 0}


def prune_images(db: Database, library_root: Path, dry_run: bool = False) -> dict[str, int]:
    """正解ルートの外の images 行を消す（行だけ。ファイルには触れない）。"""
    root = library_root.resolve()
    with db.transaction() as conn:
        outside = [
            (r["path"],) for r in conn.execute("SELECT path FROM images") if not Path(r["path"]).is_relative_to(root)
        ]
        if outside and not dry_run:
            conn.executemany("DELETE FROM images WHERE path = ?", outside)
    return {"count": len(outside), "bytes": 0}


def prune_all(
    settings: ConfigSettings,
    data_dir: Path,
    *,
    dry_run: bool = False,
    jobs_days: int = DEFAULT_JOBS_DAYS,
    keep_operations: int = DEFAULT_KEEP_OPERATIONS,
    images_outside_root: bool = False,
) -> Report:
    db = Database(data_dir / DB_FILE)
    db.migrate()
    report: Report = {
        "thumbs": prune_thumbs(db, data_dir, keep_operations, dry_run),
        "models_tmp": clean_model_tmp(data_dir, dry_run),
        "jobs": prune_jobs(db, jobs_days, dry_run),
    }
    if images_outside_root:
        report["images"] = prune_images(db, settings.library_root, dry_run)
    f = prune_features(db, data_dir, model_identity(settings), dry_run)
    report["features"] = {"count": f["rows"] + f["files"] + f["tmp"], "bytes": f["bytes"]}
    return report


def _format(report: Report, dry_run: bool) -> str:
    head = "[dry-run] 削除予定" if dry_run else "削除済み"
    lines = [head]
    for k in KINDS:
        if k in report:
            lines.append(f"  {k:<11} {report[k]['count']:>7} 件  {report[k]['bytes']:>12,} bytes")
        else:
            lines.append(f"  {k:<11} 対象外")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.maintenance")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prune", help="data_dir に溜まったデータを掃除する（サーバー停止中に実行）")
    pr.add_argument("--data-dir", type=Path, help="省略時は config.toml の data_dir")
    pr.add_argument("--config", type=Path, help="config.toml のパス（省略時は DINO_SEPARATOR_CONFIG か ./config.toml）")
    pr.add_argument("--dry-run", action="store_true", help="削除せず、種類ごとの件数とバイト数だけ表示")
    pr.add_argument("--jobs-days", type=int, default=DEFAULT_JOBS_DAYS, help="終了からこの日数を過ぎたジョブ行を消す")
    pr.add_argument(
        "--keep-operations", type=int, default=DEFAULT_KEEP_OPERATIONS, help="サムネイルを残す直近の操作履歴の件数"
    )
    pr.add_argument("--images-outside-root", action="store_true", help="正解ルートの外の images 行も消す")
    args = ap.parse_args(argv)
    cfg = (args.config or resolve_config_path()).expanduser()
    if not cfg.is_file():  # ConfigSettings は無いと雛形を作ってしまうため先に確認する
        print(f"config.toml が見つからない: {cfg}", file=sys.stderr)
        return 2
    settings = ConfigSettings(cfg)
    data_dir = (args.data_dir or settings.data_dir).resolve()
    report = prune_all(
        settings,
        data_dir,
        dry_run=args.dry_run,
        jobs_days=args.jobs_days,
        keep_operations=args.keep_operations,
        images_outside_root=args.images_outside_root,
    )
    print(_format(report, args.dry_run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
