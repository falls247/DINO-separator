import { errorMessage } from '../../api/client';
import { useSaveSettings, useSettings } from '../../api/queries';
import { inputCls } from '../../components/ui';
import { toast } from '../../stores';

export type Head = 'mlp' | 'logreg';

export const HEAD_LABEL: Record<Head, string> = { mlp: 'MLP', logreg: '従来の方法' };
const HEAD_HINT: Record<Head, string> = {
  mlp: '振り分け先を直接分類するニューラルネット（学習に GPU を使う）。',
  logreg: '分類対象 → 振り分け先の2段階のロジスティック回帰。',
};

/** 版の学習方法の表示名。項目のない古い版は従来の方法。 */
export const headLabel = (head: Head | null | undefined): string => HEAD_LABEL[head ?? 'logreg'];

/** 学習方法の選択欄。選ぶとその場で設定（classifier.head）に保存し、次の学習から使う。 */
export function HeadSelect({ disabled }: { disabled: boolean }) {
  const settings = useSettings();
  const save = useSaveSettings();
  const head: Head = settings.data?.settings.classifier.head ?? 'mlp';
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted" title={HEAD_HINT[head]}>
      学習方法
      <select
        aria-label="学習方法"
        className={`${inputCls} !w-auto !py-1`}
        value={head}
        disabled={disabled || !settings.data || save.isPending}
        onChange={(e) => {
          const next = e.target.value as Head;
          save.mutate((s) => ({ ...s, classifier: { ...s.classifier, head: next } }), {
            onError: (err) => toast.error(`学習方法を保存できなかった：${errorMessage(err)}`),
          });
        }}
      >
        {(Object.keys(HEAD_LABEL) as Head[]).map((h) => (
          <option key={h} value={h}>
            {HEAD_LABEL[h]}
          </option>
        ))}
      </select>
    </label>
  );
}
