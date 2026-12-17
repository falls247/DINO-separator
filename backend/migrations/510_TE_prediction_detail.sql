-- TE：分類結果の内訳（第1段の最大確率・しきい値・タイルごとの第1候補・似ている学習画像）。
-- NULL は内訳のない古い結果。
ALTER TABLE predictions ADD COLUMN detail TEXT;
