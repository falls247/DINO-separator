-- 特徴キャッシュの索引。実体は <data_dir>/<rel_path> の .npz（global と tiles）。
-- 主キーは contract の署名（model_id、preprocess_version）に、前処理パラメータ（params）を加えたもの。
CREATE TABLE IF NOT EXISTS features (
    sha256             TEXT    NOT NULL,
    model_id           TEXT    NOT NULL,
    preprocess_version INTEGER NOT NULL,
    params             TEXT    NOT NULL,
    rel_path           TEXT    NOT NULL,
    dim                INTEGER NOT NULL,
    n_tiles            INTEGER NOT NULL,
    created_at         TEXT    NOT NULL,
    PRIMARY KEY (sha256, model_id, preprocess_version, params)
);
