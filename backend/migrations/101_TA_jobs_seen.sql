-- 終わったジョブの結果を画面に出したか。NULL は未表示（起動時の完了トーストの対象）。
-- 既存の終了済みジョブは表示済みとして扱い、アップグレード直後に古い結果のトーストが出ないようにする。
ALTER TABLE jobs ADD COLUMN seen_at TEXT;
UPDATE jobs SET seen_at = finished_at WHERE state IN ('succeeded', 'failed') AND finished_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_jobs_kind_finished ON jobs(kind, finished_at);
