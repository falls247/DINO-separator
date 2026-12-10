-- TC：学習済みモデルの版。指標の全体は成果物フォルダの meta.json にあり、ここには要約だけを持つ。
CREATE TABLE IF NOT EXISTS models (
    version            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at         TEXT    NOT NULL,
    active             INTEGER NOT NULL DEFAULT 0,
    artifact_rel       TEXT    NOT NULL DEFAULT '',  -- data_dir からの相対パス
    model_id           TEXT    NOT NULL,
    preprocess_version INTEGER NOT NULL,
    feature_dim        INTEGER NOT NULL,
    n_images           INTEGER NOT NULL,
    accuracy           REAL,
    top3_accuracy      REAL,
    tau1               REAL    NOT NULL,
    tau2               REAL    NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_models_single_active ON models(active) WHERE active = 1;
