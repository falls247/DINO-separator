-- TC：学習時の前処理パラメータ（長辺・重なり・短辺下限）。署名の比較に使う。
ALTER TABLE models ADD COLUMN params TEXT NOT NULL DEFAULT '';
