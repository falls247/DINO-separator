"""受信箱（temp フォルダ）の状態管理（TD）。InboxIndex の実装。

構築：`InboxStore(db, settings, path_guard)`。
- temp 直下の画像だけが対象（サブフォルダ・隠しファイル・リンクは対象外）
- 移動済み（moved=1）の行は消さない。取り消しで同じ item_id に戻す
- temp が存在しないときは同期を行わない（ドライブ未接続で行を消さないため）
"""

from __future__ import annotations

import hashlib
import os
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

from app.contracts.api_models import (
    CandidateOut,
    InboxCounts,
    InboxItem,
    NeighborOut,
    PredictionDetailOut,
    SortKey,
    TileTargetOut,
)
from app.contracts.errors import AppError
from app.contracts.interfaces import PathGuard, PredictionReader, Settings
from app.contracts.types import ImageRef, Prediction, PredictionDetail
from app.store.db import Database
from app.store.fsops import (
    CHUNK,
    FILE_LOCK,
    FORMAT_BY_EXT,
    ImageHeader,
    has_image_ext,
    is_hidden,
    open_reserved,
    read_image_header,
    regular_stat,
    remove_file_safely,
    reserve_name,
    sha256_file,
)

KNOWN_FLAGS = ("unknown", "mixed")


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def new_item_id() -> str:
    return "itm_" + uuid.uuid4().hex[:16]


@dataclass(frozen=True)
class UploadOutcome:
    item_id: str
    stored_filename: str


@dataclass(frozen=True)
class ListQuery:
    status: str | None = None
    flag: str | None = None
    target: str | None = None  # 第1候補の分類対象
    min_score: float | None = None  # 第1候補のスコア
    max_score: float | None = None
    sort: SortKey = "score_desc"
    page: int = 1
    page_size: int = 200


@dataclass(frozen=True)
class ListResult:
    items: list[InboxItem]
    total: int
    counts: InboxCounts


def safe_upload_name(raw: str) -> str:
    """アップロード名からディレクトリ成分・制御文字・先頭のドットを除く。空なら ValueError。"""
    name = Path(raw.replace("\\", "/")).name
    name = "".join(c for c in name if c.isprintable() and c not in '<>:"|?*').strip().lstrip(".")
    if not name:
        raise ValueError("empty file name")
    return name[:200]


class InboxStore:
    def __init__(self, db: Database, settings: Settings, path_guard: PathGuard) -> None:
        self._db = db
        self._settings = settings
        self._guard = path_guard

    # -------------------------------------------------------------- 場所
    def temp_root(self) -> Path:
        return self._guard.resolve_temp("")

    # -------------------------------------------------------------- 同期
    def sync(self) -> tuple[int, int]:
        """temp 直下を走査し、(追加数, 削除数) を返す。ファイルは変更しない。"""
        with FILE_LOCK:
            temp = self.temp_root()
            if not temp.is_dir():
                return 0, 0
            found: dict[str, os.stat_result] = {}
            try:
                names = sorted(os.listdir(temp))
            except OSError:
                return 0, 0
            for name in names:
                if is_hidden(name) or not has_image_ext(name):
                    continue
                st = regular_stat(temp / name)
                if st is not None:
                    found[str(temp / name)] = st
            # ヘッダー読み込みとハッシュ計算はトランザクションの外で行う（大量の画像でも書き込みを止めない）
            with self._db.connect() as conn:
                snapshot = {
                    r["path"]: (r["size_bytes"], r["mtime_ns"])
                    for r in conn.execute(
                        "SELECT path, size_bytes, mtime_ns FROM inbox_items WHERE moved = 0"
                    )
                }
            computed: dict[tuple[str, int, int], tuple[ImageHeader, str] | None] = {}
            for path, st in found.items():
                if snapshot.get(path) == (st.st_size, st.st_mtime_ns):
                    continue
                try:
                    header = read_image_header(Path(path))
                    computed[(path, st.st_size, st.st_mtime_ns)] = (header, sha256_file(Path(path)))
                except (ValueError, OSError):
                    computed[(path, st.st_size, st.st_mtime_ns)] = None
            added = removed = 0
            with self._db.transaction() as conn:
                rows = {
                    r["path"]: r for r in conn.execute("SELECT * FROM inbox_items WHERE moved = 0")
                }
                for path, row in rows.items():
                    if path not in found:
                        conn.execute("DELETE FROM inbox_items WHERE id = ?", (row["id"],))
                        removed += 1
                for path, st in found.items():
                    row = rows.get(path)
                    if (
                        row is not None
                        and row["size_bytes"] == st.st_size
                        and row["mtime_ns"] == st.st_mtime_ns
                    ):
                        continue
                    key = (path, st.st_size, st.st_mtime_ns)
                    if key not in computed:
                        continue  # 計算後に行が変わった。次の同期で扱う
                    result = computed[key]
                    if result is None:
                        if row is not None:  # 壊れたファイルは一覧から外す
                            conn.execute("DELETE FROM inbox_items WHERE id = ?", (row["id"],))
                            removed += 1
                        continue
                    header, sha = result
                    if row is None:
                        conn.execute(
                            "INSERT INTO inbox_items(id, path, filename, sha256, size_bytes, "
                            "mtime_ns, width, height, added_at) VALUES (?,?,?,?,?,?,?,?,?)",
                            (
                                new_item_id(),
                                path,
                                Path(path).name,
                                sha,
                                st.st_size,
                                st.st_mtime_ns,
                                header.width,
                                header.height,
                                now_iso(),
                            ),
                        )
                        added += 1
                    else:
                        reset = row["sha256"] != sha  # 中身が変わったら再分類が必要
                        conn.execute(
                            "UPDATE inbox_items SET sha256=?, size_bytes=?, mtime_ns=?, width=?, "
                            "height=?, status=CASE WHEN ? THEN 'unclassified' ELSE status END, "
                            "hold_reason=CASE WHEN ? THEN NULL ELSE hold_reason END WHERE id=?",
                            (
                                sha,
                                st.st_size,
                                st.st_mtime_ns,
                                header.width,
                                header.height,
                                reset,
                                reset,
                                row["id"],
                            ),
                        )
            return added, removed

    # -------------------------------------------------------------- 行の取得
    def get_row(self, item_id: str, *, include_moved: bool = False) -> sqlite3.Row:
        sql = "SELECT * FROM inbox_items WHERE id = ?" + ("" if include_moved else " AND moved = 0")
        with self._db.connect() as conn:
            row: sqlite3.Row | None = conn.execute(sql, (item_id,)).fetchone()
        if row is None:
            raise AppError("NOT_FOUND", f"item not found: {item_id}")
        return row

    def count_active(self) -> int:
        with self._db.connect() as conn:
            n: int = conn.execute("SELECT COUNT(*) FROM inbox_items WHERE moved = 0").fetchone()[0]
        return n

    # -------------------------------------------------------------- InboxIndex
    def pending(self, item_ids: Sequence[str] | None) -> list[tuple[str, ImageRef]]:
        self.sync()
        with self._db.connect() as conn:
            if item_ids is None:
                rows = conn.execute(
                    "SELECT id, sha256, path FROM inbox_items "
                    "WHERE moved = 0 AND status = 'unclassified' ORDER BY added_at, id"
                ).fetchall()
            else:
                ids = list(dict.fromkeys(item_ids))
                found: dict[str, sqlite3.Row] = {}
                for i in range(0, len(ids), 500):
                    chunk = ids[i : i + 500]
                    marks = ",".join("?" * len(chunk))
                    for r in conn.execute(
                        f"SELECT id, sha256, path FROM inbox_items "
                        f"WHERE moved = 0 AND id IN ({marks})",
                        chunk,
                    ):
                        found[r["id"]] = r
                rows = [found[i] for i in ids if i in found]
        return [(r["id"], ImageRef(r["sha256"], Path(r["path"]))) for r in rows]

    def mark_predicted(self, item_id: str, flags: frozenset[str]) -> None:
        status, reason = ("held", "auto") if flags else ("predicted", None)
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE inbox_items SET status=?, hold_reason=? WHERE id=? AND moved=0 "
                "AND NOT (status='held' AND hold_reason='user')",
                (status, reason, item_id),
            )

    def reset_predictions(self) -> None:
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE inbox_items SET status='unclassified', hold_reason=NULL "
                "WHERE moved=0 AND (status='predicted' OR (status='held' AND hold_reason='auto'))"
            )

    def active_item_ids(self) -> set[str]:
        with self._db.connect() as conn:
            return {r[0] for r in conn.execute("SELECT id FROM inbox_items WHERE moved = 0")}

    # -------------------------------------------------------------- アップロード
    def add_upload(self, filename: str, stream: BinaryIO) -> UploadOutcome:
        """stream を temp に保存して登録する。拡張子と実際の形式の一致・サイズ上限を検証する。"""
        try:
            name = safe_upload_name(filename)
        except ValueError:
            raise AppError("INVALID_NAME", f"invalid file name: {filename!r}") from None
        ext = Path(name).suffix.lower()
        if ext not in FORMAT_BY_EXT:
            raise AppError("INVALID_IMAGE", f"unsupported file type: {name}")
        limit = self._settings.upload_max_bytes
        with FILE_LOCK:
            temp = self.temp_root()
            temp.mkdir(parents=True, exist_ok=True)
            res = reserve_name(temp, name)
            try:
                size = 0
                h = hashlib.sha256()
                with open_reserved(res) as out:
                    while chunk := stream.read(CHUNK):
                        size += len(chunk)
                        if size > limit:
                            raise AppError("FILE_TOO_LARGE", f"file exceeds {limit} bytes: {name}")
                        h.update(chunk)
                        out.write(chunk)
                try:
                    header = read_image_header(res.path)
                except ValueError as e:
                    raise AppError("INVALID_IMAGE", f"{name}: {e}") from None
                if header.format != FORMAT_BY_EXT[ext]:
                    raise AppError(
                        "INVALID_IMAGE",
                        f"{name}: extension does not match content ({header.format})",
                    )
                st = os.stat(res.path)
                item_id = new_item_id()
                with self._db.transaction() as conn:
                    conn.execute(
                        "INSERT INTO inbox_items(id, path, filename, sha256, size_bytes, mtime_ns, "
                        "width, height, added_at) VALUES (?,?,?,?,?,?,?,?,?)",
                        (
                            item_id,
                            str(res.path),
                            res.path.name,
                            h.hexdigest(),
                            st.st_size,
                            st.st_mtime_ns,
                            header.width,
                            header.height,
                            now_iso(),
                        ),
                    )
            except BaseException:
                remove_file_safely(res.path, own=res)  # 自分で作った不完全なファイルだけを片付ける
                raise
        return UploadOutcome(item_id, res.path.name)

    # -------------------------------------------------------------- 一覧
    def list_items(self, reader: PredictionReader, q: ListQuery) -> ListResult:
        self.sync()
        with self._db.connect() as conn:
            rows = conn.execute("SELECT * FROM inbox_items WHERE moved = 0").fetchall()
        counts = {"unclassified": 0, "predicted": 0, "held": 0}
        for r in rows:
            counts[r["status"]] += 1
        preds = reader.get_many([r["id"] for r in rows])

        def top(r: sqlite3.Row) -> tuple[str | None, float | None]:
            p = preds.get(r["id"])
            if p is None or not p.candidates:
                return None, None
            return p.candidates[0].target, p.candidates[0].score

        selected: list[tuple[sqlite3.Row, float | None]] = []
        for r in rows:
            if q.status and r["status"] != q.status:
                continue
            p = preds.get(r["id"])
            if q.flag and (p is None or q.flag not in p.flags):
                continue
            target, score = top(r)
            if q.target is not None and target != q.target:
                continue
            if q.min_score is not None and (score is None or score < q.min_score):
                continue
            if q.max_score is not None and (score is None or score > q.max_score):
                continue
            selected.append((r, score))

        selected.sort(key=lambda t: (t[0]["filename"].casefold(), t[0]["id"]))
        if q.sort in ("filename_asc", "filename_desc"):
            selected.sort(
                key=lambda t: t[0]["filename"].casefold(), reverse=q.sort.endswith("desc")
            )
        else:  # スコアのない項目は昇順・降順どちらでも末尾
            scored = [t for t in selected if t[1] is not None]
            unscored = [t for t in selected if t[1] is None]
            scored.sort(key=lambda t: t[1] or 0.0, reverse=q.sort == "score_desc")
            selected = scored + unscored
        start = (q.page - 1) * q.page_size
        page_rows = selected[start : start + q.page_size]
        return ListResult(
            items=[_to_item(r, preds.get(r["id"])) for r, _ in page_rows],
            total=len(selected),
            counts=InboxCounts(**counts),
        )


def _to_item(r: sqlite3.Row, p: Prediction | None) -> InboxItem:
    return InboxItem.model_validate(
        {
            "id": r["id"],
            "filename": r["filename"],
            "width": r["width"],
            "height": r["height"],
            "size_bytes": r["size_bytes"],
            "sha256": r["sha256"],
            "status": r["status"],
            "hold_reason": r["hold_reason"],
            "flags": sorted(f for f in (p.flags if p else ()) if f in KNOWN_FLAGS),
            "candidates": [
                CandidateOut(
                    path=c.path,
                    target=c.target,
                    score=c.score,
                    score1=c.score1,
                    score2=c.score2,
                    stage2_method=c.stage2_method,
                )
                for c in (p.candidates if p else [])
            ],
            "detail": _detail_out(p.detail) if p and p.detail else None,
            "model_version": p.model_version if p else None,
            "stale": p.stale if p else False,
            "added_at": r["added_at"],
        }
    )


def _detail_out(d: PredictionDetail) -> PredictionDetailOut:
    return PredictionDetailOut(
        max_prob=d.max_prob,
        max_sim=d.max_sim,
        tau1=d.tau1,
        tau2=d.tau2,
        tile_targets=[TileTargetOut(target=t, prob=p) for t, p in d.tile_targets],
        neighbors=[
            NeighborOut(sha256=n.sha256, dest=n.dest, similarity=n.similarity) for n in d.neighbors
        ],
    )
