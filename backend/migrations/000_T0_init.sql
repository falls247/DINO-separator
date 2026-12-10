-- マイグレーションの適用記録。他のテーブルは各トラックが自分の番号帯で追加する。
CREATE TABLE IF NOT EXISTS schema_migrations (
    name       TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);
