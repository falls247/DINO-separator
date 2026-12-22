import { errorMessage } from '../../api/client';
import { useSaveSettings, useSettings } from '../../api/queries';
import { toast } from '../../stores';

export const HISTORY_PRUNE_DESCRIPTION =
  'オンにすると、学習が終わるたびに、新しい5版と使用中の版を残して古い版を削除する（元に戻せない）。オフではすべての版を残し、学習1回ごとに約100MB増える';

/** 「履歴の自動削除」のチェックボックス。変えるとその場で設定（training.auto_prune_history）に保存する。削除するのは次の学習の完了時。 */
export function HistoryPruneToggle() {
  const settings = useSettings();
  const save = useSaveSettings();
  const checked = settings.data?.settings.training.auto_prune_history ?? false;
  return (
    <div className="mb-2 border-b border-border pb-2">
      <label className="flex items-center gap-1.5 text-xs">
        <input
          type="checkbox"
          aria-describedby="history-prune-description"
          checked={checked}
          disabled={!settings.data || save.isPending}
          onChange={(e) => {
            const next = e.target.checked;
            save.mutate((s) => ({ ...s, training: { ...s.training, auto_prune_history: next } }), {
              onError: (err) => toast.error(`履歴の自動削除の設定を保存できなかった：${errorMessage(err)}`),
            });
          }}
        />
        履歴の自動削除
      </label>
      <p id="history-prune-description" className="mt-1 text-[11px] text-muted">{HISTORY_PRUNE_DESCRIPTION}</p>
    </div>
  );
}
