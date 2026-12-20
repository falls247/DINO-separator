import { errorMessage } from '../../api/client';
import { useSaveSettings, useSettings } from '../../api/queries';
import { toast } from '../../stores';

export const TILE_DESCRIPTION =
  '画像を重なりのある格子に切った領域（タイル）も、元画像と同じ正解で学習に加える。学習の行数が約7倍になり、学習時間が延びる。推論でタイルの確率を混ぜるのは、この設定で学習した版だけ';

/** 版の記録の表示。タイルを学習に入れたかを記録していない古い版（null）は出さない。 */
export const tileLabel = (withTiles: boolean | null | undefined): string | null =>
  withTiles == null ? null : `タイル：${withTiles ? 'あり' : 'なし'}`;

/**
 * 「タイルも学習に使う」のチェックボックス。変えるとその場で設定（classifier.train_with_tiles）に保存し、次の学習から使う。
 * 設定画面の「詳細」にある同名の項目と同じ値を指す。
 */
export function TileToggle({ disabled }: { disabled: boolean }) {
  const settings = useSettings();
  const save = useSaveSettings();
  const checked = settings.data?.settings.classifier.train_with_tiles ?? false;
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted">
      <input
        type="checkbox"
        aria-describedby="tile-description"
        checked={checked}
        disabled={disabled || !settings.data || save.isPending}
        onChange={(e) => {
          const next = e.target.checked;
          save.mutate((s) => ({ ...s, classifier: { ...s.classifier, train_with_tiles: next } }), {
            onError: (err) => toast.error(`タイルの設定を保存できなかった：${errorMessage(err)}`),
          });
        }}
      />
      タイルも学習に使う
    </label>
  );
}

/** チェックボックスの説明。変えるとその場で保存されるので、変える前に読めるよう常に出す。 */
export function TileDescription({ className = '' }: { className?: string }) {
  return (
    <p id="tile-description" className={`text-xs text-muted ${className}`}>
      <span className="font-bold">タイルも学習に使う</span>：{TILE_DESCRIPTION}
    </p>
  );
}
