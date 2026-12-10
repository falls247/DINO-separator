-- TD：ライブラリ画像・受信箱・操作ログ。folders テーブルは持たず、フォルダ構成は常に実ファイルシステムから得る。

-- 正解ルート配下の画像。(path, size, mtime) が同じならハッシュを再計算しない。
CREATE TABLE IF NOT EXISTS images (
    path       TEXT PRIMARY KEY,          -- 絶対パス
    sha256     TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    mtime_ns   INTEGER NOT NULL,
    width      INTEGER NOT NULL,
    height     INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_sha ON images(sha256);

-- 受信箱。移動済み（moved=1）の行も消さず、取り消しで同じ id のまま復元する。
CREATE TABLE IF NOT EXISTS inbox_items (
    id          TEXT PRIMARY KEY,         -- itm_...
    path        TEXT NOT NULL,            -- temp 直下の絶対パス（moved=1 では移動前の値）
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    size_bytes  INTEGER NOT NULL,
    mtime_ns    INTEGER NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    status      TEXT NOT NULL DEFAULT 'unclassified'
                CHECK (status IN ('unclassified', 'predicted', 'held')),
    hold_reason TEXT CHECK (hold_reason IS NULL OR hold_reason IN ('auto', 'user')),
    moved       INTEGER NOT NULL DEFAULT 0,
    added_at    TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_inbox_active_path ON inbox_items(path) WHERE moved = 0;

-- 操作ログ。state='pending' は移動の直前に書き、移動後に 'done' にする（途中で落ちた痕跡を残す）。
CREATE TABLE IF NOT EXISTS operations (
    seq              INTEGER PRIMARY KEY AUTOINCREMENT,
    id               TEXT NOT NULL UNIQUE,   -- op_...
    state            TEXT NOT NULL CHECK (state IN ('pending', 'done')),
    created_at       TEXT NOT NULL,
    type             TEXT NOT NULL CHECK (type IN ('save', 'save_unknown')),
    item_id          TEXT NOT NULL,
    src_path         TEXT NOT NULL,
    src_filename     TEXT NOT NULL,
    dest_area        TEXT NOT NULL CHECK (dest_area IN ('library', 'unknown')),
    dest_abs         TEXT,                   -- 移動後の絶対パス（pending の間は NULL）
    dest_path        TEXT,                   -- dest_area からの相対パス
    filename         TEXT,                   -- 移動後のファイル名
    sha256           TEXT NOT NULL,
    prev_status      TEXT NOT NULL,
    prev_hold_reason TEXT,
    undone           INTEGER NOT NULL DEFAULT 0,
    undone_at        TEXT
);
CREATE INDEX IF NOT EXISTS idx_operations_item ON operations(item_id);
