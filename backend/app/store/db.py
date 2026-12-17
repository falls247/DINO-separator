"""SQLite 接続とマイグレーション（T0 所有）。

- 接続は操作ごとに開く（ジョブはワーカースレッド、API はスレッドプールで動くため共有しない）
- マイグレーション：`NNN_<トラック>_<名前>.sql` を番号順に1回だけ適用する。適用済みは schema_migrations に記録
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.contracts.errors import AppError

MIGRATION_NAME = re.compile(r"^(\d{3})_(T0|TA|TB|TC|TD|TE)_[A-Za-z0-9_]+\.sql$")
DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


class Database:
    def __init__(
        self, path: Path, migrations_dir: Path | None = None, busy_timeout: float = 30.0
    ) -> None:
        self.path = path
        self.busy_timeout = busy_timeout
        self.migrations_dir = migrations_dir or DEFAULT_MIGRATIONS_DIR

    def _open(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.path,
            check_same_thread=False,
            isolation_level=None,
            timeout=self.busy_timeout,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """1操作ぶんの接続。閉じるだけで、トランザクションは張らない。"""
        conn = self._open()
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """BEGIN IMMEDIATE で始め、正常終了で COMMIT、例外で ROLLBACK する。"""
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def migration_files(self) -> list[Path]:
        if not self.migrations_dir.is_dir():
            return []
        files = sorted(p for p in self.migrations_dir.glob("*.sql"))
        for p in files:
            if not MIGRATION_NAME.match(p.name):
                raise AppError("INTERNAL", f"invalid migration file name: {p.name}")
        return files

    def migrate(self) -> list[str]:
        """未適用のマイグレーションを番号順に適用し、適用したファイル名を返す。"""
        applied_now: list[str] = []
        with self.connect() as conn:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_migrations'"
            ).fetchone()
            done: set[str] = set()
            if has_table:
                done = {r["name"] for r in conn.execute("SELECT name FROM schema_migrations")}
            for path in self.migration_files():
                if path.name in done:
                    continue
                sql = path.read_text(encoding="utf-8")
                record = path.name.replace("'", "''")
                script = (
                    "BEGIN IMMEDIATE;\n"
                    f"{sql}\n;\n"
                    "INSERT INTO schema_migrations(name, applied_at) "
                    f"VALUES ('{record}', strftime('%Y-%m-%dT%H:%M:%fZ','now'));\n"
                    "COMMIT;"
                )
                try:
                    conn.executescript(script)
                except sqlite3.Error:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                applied_now.append(path.name)
        return applied_now
