"""移動（保存・該当なし保存）・保留・取り消し・操作ログ（TD）。ユーザーのファイルを動かす唯一の層。

構築：`FileOperations(db, settings, path_guard)`（内部で `InboxStore` を同じ材料から組み立てる）。

安全性：
- 移動元は temp 直下の通常ファイルだけ。移動先は PathGuard の検証後、さらに正解ルート／該当なし保存先の
  配下であることを自分でも確認する（多重防御）
- 上書き・削除はしない。実際の移動と唯一の削除は app.store.fsops にある
- 移動の直前に操作ログを pending で書き、移動後に done にする。ファイルの移動後に記録が失敗しても
  ファイルは移動先に残る（失われない）
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.contracts.api_models import Operation, OperationsResponse, UndoResponse
from app.contracts.errors import AppError
from app.contracts.interfaces import PathGuard, PredictionReader, Settings
from app.store.db import Database
from app.store.fsops import (
    FILE_LOCK,
    is_hidden,
    move_without_overwrite,
    regular_stat,
    sha256_file,
)
from app.store.inbox import InboxStore, now_iso
from app.store.library import normalize_rel


@dataclass(frozen=True)
class MoveOutcome:
    operation_id: str
    dest_path: str  # dest_area からの相対（ファイル名を含む）


def _new_op_id() -> str:
    return "op_" + uuid.uuid4().hex[:16]


class FileOperations:
    def __init__(self, db: Database, settings: Settings, path_guard: PathGuard) -> None:
        self._db = db
        self._settings = settings
        self._guard = path_guard
        self.inbox = InboxStore(db, settings, path_guard)

    # -------------------------------------------------------------- 場所の検証
    def _library_root(self) -> Path:
        return self._settings.library_root.resolve()

    def _unknown_root(self) -> Path:
        dest = self._guard.resolve_unknown_dest()
        if dest is None:
            raise AppError("UNKNOWN_DEST_NOT_SET", "unknown destination folder is not set")
        dest = dest.resolve()
        temp = self.inbox.temp_root().resolve()
        if dest == temp or dest.is_relative_to(temp) or temp.is_relative_to(dest):
            raise AppError("PATH_OUT_OF_ROOT", "unknown destination overlaps the temp folder")
        return dest

    def _recorded_dir_ok(self, folder: Path, area: str, area_root: Path) -> bool:
        """記録した移動先フォルダが今も許可された場所か。library は PathGuard を通して同じパスに
        なること（辿ってよいリンクだけを経由する）、unknown はリンクを含まないこと。"""
        if not folder.is_relative_to(area_root):
            return False
        if area != "library":
            return folder.resolve() == folder
        rel = folder.relative_to(area_root).as_posix()
        try:
            return self._guard.resolve_library("" if rel == "." else rel) == folder
        except AppError:
            return False

    def _source_path(self, row: sqlite3.Row) -> Path:
        src = Path(row["path"])
        temp = self.inbox.temp_root().resolve()
        if src.parent.resolve() != temp:
            raise AppError("PATH_OUT_OF_ROOT", "source is not directly inside the temp folder")
        if regular_stat(src) is None:
            raise AppError("NOT_FOUND", f"file not found in temp: {src.name}")
        return src

    def _item_sha(self, row: sqlite3.Row, src: Path) -> str:
        """DB のハッシュを使う。更新時刻・サイズが変わっていたら計算し直して DB も直す。"""
        st = regular_stat(src)
        if st is None:
            raise AppError("NOT_FOUND", f"file not found in temp: {src.name}")
        if st.st_size == row["size_bytes"] and st.st_mtime_ns == row["mtime_ns"]:
            return str(row["sha256"])
        sha = sha256_file(src)
        with self._db.transaction() as conn:
            conn.execute(
                "UPDATE inbox_items SET sha256=?, size_bytes=?, mtime_ns=? WHERE id=?",
                (sha, st.st_size, st.st_mtime_ns, row["id"]),
            )
        return sha

    # -------------------------------------------------------------- 保存
    def save(self, item_id: str, dest_rel: str) -> MoveOutcome:
        rel = normalize_rel(dest_rel)
        if not rel:
            raise AppError("PATH_OUT_OF_ROOT", "destination must be a folder inside the library")
        if any(is_hidden(p) for p in rel.split("/")):
            raise AppError("INVALID_NAME", f"invalid destination: {dest_rel}")
        dest_dir = self._guard.resolve_library(rel)  # リンク経由ならリンクを解決しないパス（走査と同じ形）
        root = self._library_root()
        if dest_dir == root or not dest_dir.is_relative_to(root):
            raise AppError("PATH_OUT_OF_ROOT", f"destination is outside the library: {dest_rel}")
        return self._move(item_id, "save", "library", dest_dir, root)

    def save_unknown(self, item_id: str) -> MoveOutcome:
        dest = self._unknown_root()
        return self._move(item_id, "save_unknown", "unknown", dest, dest)

    def _move(
        self, item_id: str, op_type: str, area: str, dest_dir: Path, area_root: Path
    ) -> MoveOutcome:
        with FILE_LOCK:
            self.inbox.sync()
            row = self.inbox.get_row(item_id)
            src = self._source_path(row)
            sha = self._item_sha(row, src)
            temp = self.inbox.temp_root().resolve()
            real = dest_dir.resolve()
            if real == temp or real.is_relative_to(temp):
                raise AppError("PATH_OUT_OF_ROOT", "destination is inside the temp folder")
            if area == "unknown":
                dest_dir.mkdir(parents=True, exist_ok=True)
            elif not dest_dir.is_dir():
                raise AppError("NOT_FOUND", f"destination folder not found: {dest_dir.name}")
            op_id = _new_op_id()
            with self._db.transaction() as conn:
                conn.execute(
                    "INSERT INTO operations(id, state, created_at, type, item_id, src_path, "
                    "src_filename, dest_area, sha256, prev_status, prev_hold_reason) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        op_id,
                        "pending",
                        now_iso(),
                        op_type,
                        item_id,
                        str(src),
                        src.name,
                        area,
                        sha,
                        row["status"],
                        row["hold_reason"],
                    ),
                )
            try:
                final = move_without_overwrite(src, dest_dir, src.name, sha)
            except BaseException:
                with self._db.transaction() as conn:
                    conn.execute("DELETE FROM operations WHERE id = ? AND state='pending'", (op_id,))
                raise
            dest_rel = final.relative_to(area_root).as_posix()
            try:
                st = final.stat()
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE operations SET state='done', dest_abs=?, dest_path=?, filename=? "
                        "WHERE id=?",
                        (str(final), dest_rel, final.name, op_id),
                    )
                    conn.execute("UPDATE inbox_items SET moved = 1 WHERE id = ?", (item_id,))
                    if final.is_relative_to(self._library_root()):
                        conn.execute(
                            "INSERT INTO images(path, sha256, size_bytes, mtime_ns, width, height) "
                            "VALUES (?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
                            "sha256=excluded.sha256, size_bytes=excluded.size_bytes, "
                            "mtime_ns=excluded.mtime_ns, width=excluded.width, "
                            "height=excluded.height",
                            (str(final), sha, st.st_size, st.st_mtime_ns, row["width"], row["height"]),
                        )
            except Exception as e:
                raise AppError(
                    "INTERNAL", f"file was moved to {final} but the record failed: {e}"
                ) from e
            return MoveOutcome(op_id, dest_rel)

    # -------------------------------------------------------------- 保留
    def hold(self, item_id: str) -> None:
        with FILE_LOCK:
            self.inbox.get_row(item_id)
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE inbox_items SET status='held', hold_reason='user' "
                    "WHERE id=? AND moved=0",
                    (item_id,),
                )

    def unhold(self, item_id: str, reader: PredictionReader) -> None:
        """保留を解除する。分類結果があれば結果に従う状態（predicted／held(auto)）、なければ未分類に戻す。"""
        with FILE_LOCK:
            row = self.inbox.get_row(item_id)
            if row["status"] != "held":
                return
            status, reason = self._restored_state("predicted", None, item_id, reader)
            pred = reader.get_many([item_id]).get(item_id)
            if pred is not None and pred.flags:
                status, reason = "held", "auto"
            with self._db.transaction() as conn:
                conn.execute(
                    "UPDATE inbox_items SET status=?, hold_reason=? WHERE id=? AND moved=0",
                    (status, reason, item_id),
                )

    @staticmethod
    def _restored_state(
        prev_status: str, prev_reason: str | None, item_id: str, reader: PredictionReader
    ) -> tuple[str, str | None]:
        if prev_status == "held" and prev_reason == "user":
            return "held", "user"
        if prev_status == "unclassified":
            return "unclassified", None
        if item_id not in reader.get_many([item_id]):
            return "unclassified", None  # 結果がなければ再分類の対象に戻す
        return prev_status, prev_reason

    # -------------------------------------------------------------- 取り消し
    def undo(self, operation_id: str, reader: PredictionReader) -> UndoResponse:
        with FILE_LOCK:
            self.inbox.sync()
            with self._db.connect() as conn:
                op: sqlite3.Row | None = conn.execute(
                    "SELECT * FROM operations WHERE id = ? AND state = 'done'", (operation_id,)
                ).fetchone()
            if op is None:
                raise AppError("NOT_FOUND", f"operation not found: {operation_id}")
            if op["undone"]:
                raise AppError("UNDO_NOT_POSSIBLE", "operation was already undone")
            row = self.inbox.get_row(op["item_id"], include_moved=True)
            if not row["moved"]:
                raise AppError("UNDO_NOT_POSSIBLE", "item is already back in the inbox")
            dest = Path(op["dest_abs"])
            area_root = (
                self._library_root() if op["dest_area"] == "library" else self._safe_unknown_root()
            )
            if not self._recorded_dir_ok(dest.parent, op["dest_area"], area_root):
                raise AppError("UNDO_NOT_POSSIBLE", "destination is outside the allowed folder")
            if regular_stat(dest) is None:
                raise AppError("UNDO_NOT_POSSIBLE", "destination file no longer exists")
            if sha256_file(dest) != op["sha256"]:
                raise AppError("UNDO_NOT_POSSIBLE", "destination file content has changed")
            temp = self.inbox.temp_root()
            temp.mkdir(parents=True, exist_ok=True)
            restored = move_without_overwrite(dest, temp.resolve(), op["src_filename"], op["sha256"])
            status, reason = self._restored_state(
                op["prev_status"], op["prev_hold_reason"], op["item_id"], reader
            )
            try:
                st = restored.stat()
                with self._db.transaction() as conn:
                    conn.execute(
                        "UPDATE operations SET undone=1, undone_at=? WHERE id=?",
                        (now_iso(), operation_id),
                    )
                    conn.execute(
                        "UPDATE inbox_items SET path=?, filename=?, size_bytes=?, mtime_ns=?, "
                        "status=?, hold_reason=?, moved=0 WHERE id=?",
                        (
                            str(restored),
                            restored.name,
                            st.st_size,
                            st.st_mtime_ns,
                            status,
                            reason,
                            op["item_id"],
                        ),
                    )
                    conn.execute("DELETE FROM images WHERE path = ?", (str(dest),))
            except Exception as e:
                raise AppError(
                    "INTERNAL", f"file was restored to {restored} but the record failed: {e}"
                ) from e
            return UndoResponse(
                operation=self._get_operation(operation_id),
                item_id=op["item_id"],
                restored_filename=restored.name,
            )

    def _safe_unknown_root(self) -> Path:
        try:
            return self._unknown_root()
        except AppError:
            raise AppError("UNDO_NOT_POSSIBLE", "unknown destination is not available") from None

    # -------------------------------------------------------------- 操作ログ
    def _get_operation(self, operation_id: str) -> Operation:
        with self._db.connect() as conn:
            r = conn.execute("SELECT * FROM operations WHERE id = ?", (operation_id,)).fetchone()
        return _to_operation(r)

    def list_operations(self, page: int, page_size: int) -> OperationsResponse:
        with self._db.connect() as conn:
            total: int = conn.execute(
                "SELECT COUNT(*) FROM operations WHERE state='done'"
            ).fetchone()[0]
            rows = conn.execute(
                "SELECT * FROM operations WHERE state='done' ORDER BY seq DESC LIMIT ? OFFSET ?",
                (page_size, (page - 1) * page_size),
            ).fetchall()
        return OperationsResponse(items=[_to_operation(r) for r in rows], total=total)

    def current_location(self, item_id: str) -> tuple[Path, str | None]:
        """画像配信用：項目の現在のファイルと、既知のハッシュ。temp・正解ルート・該当なし保存先の外は返さない。"""
        row = self.inbox.get_row(item_id, include_moved=True)
        if not row["moved"]:
            src = self._source_path(row)
            return src, self._item_sha(row, src)
        with self._db.connect() as conn:
            op = conn.execute(
                "SELECT * FROM operations WHERE item_id=? AND state='done' AND undone=0 "
                "ORDER BY seq DESC LIMIT 1",
                (item_id,),
            ).fetchone()
        if op is None:
            raise AppError("NOT_FOUND", f"image not found: {item_id}")
        dest = Path(op["dest_abs"])
        root = self._library_root() if op["dest_area"] == "library" else self._safe_unknown_root()
        if op["dest_area"] == "library":
            inside = self._recorded_dir_ok(dest.parent, "library", root)
        else:
            inside = dest.parent.resolve().is_relative_to(root)
        if not inside or regular_stat(dest) is None:
            raise AppError("NOT_FOUND", f"image not found: {item_id}")
        return dest, None


def _to_operation(r: sqlite3.Row) -> Operation:
    return Operation.model_validate(
        {
            "id": r["id"],
            "created_at": r["created_at"],
            "type": r["type"],
            "item_id": r["item_id"],
            "filename": r["filename"],
            "src_filename": r["src_filename"],
            "dest_area": r["dest_area"],
            "dest_path": r["dest_path"],
            "undone": bool(r["undone"]),
            "undone_at": r["undone_at"],
        }
    )
