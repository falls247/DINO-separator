-- TE：分類結果。受信箱の項目（item_id）ごとに最新の1件だけを持つ。
CREATE TABLE IF NOT EXISTS predictions (
    item_id       TEXT    PRIMARY KEY,
    candidates    TEXT    NOT NULL,            -- JSON: [{"path":..., "target":..., "score":...}]
    flags         TEXT    NOT NULL,            -- JSON: ["unknown", "mixed"]
    model_version INTEGER NOT NULL,
    stale         INTEGER NOT NULL DEFAULT 0,  -- 1: 分類器の版が変わり、再分類が必要
    created_at    TEXT    NOT NULL
);
