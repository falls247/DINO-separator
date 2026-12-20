import { errorMessage } from '../../api/client';
import { useSaveSettings, useSettings } from '../../api/queries';
import { inputCls } from '../../components/ui';
import { toast } from '../../stores';

export type Head = 'mlp' | 'logreg';

/**
 * 学習方法の表示名と説明。初めて見る人が選べるように、方式の中身（何をどう見分けるか）で呼び、
 * 両方の説明を選択欄の下に常に出す。「従来」「新方式」のような経緯を知らないと分からない呼び方をしない。
 */
export const HEAD_LABEL: Record<Head, string> = {
  mlp: '一括判定（ニューラルネット）',
  logreg: '2段階判定（ロジスティック回帰）',
};
export const HEAD_DESCRIPTION: Record<Head, string> = {
  mlp: 'すべての振り分け先（サブフォルダを含む保存先）を、1つのニューラルネットで一度に見分ける。正解率を優先するときに選ぶ。学習に GPU を使う（GPU がないと時間がかかる）。',
  logreg: 'まず分類対象（最上位のフォルダ）を見分け、次にその中の振り分け先を見分ける。GPU がなくても学習できる。一括判定より正解率が下がることがある。',
};

/** 版に記録される学習方法。設定で選べる Head に、評価スクリプトだけで学習する比較実験用の方法を足したもの。 */
export type RecordedHead =
  | Head
  | 'view_mean'
  | 'view_attn'
  | 'view_mvt'
  | 'view_mvt_xy'
  | 'patch_mean'
  | 'patch_xattn'
  | 'patch_xattn2';
const EXPERIMENT_LABEL: Record<Exclude<RecordedHead, Head>, string> = {
  view_mean: '比較実験：全体とタイルを平均して判定',
  view_attn: '比較実験：全体とタイルを重み付けして判定',
  view_mvt: '比較実験：全体とタイルを互いに参照して判定',
  view_mvt_xy: '比較実験：全体とタイルを位置つきで互いに参照して判定',
  patch_mean: '比較実験：画像の細部（小区画）を平均して判定',
  patch_xattn: '比較実験：画像の細部（小区画）から注目する所を選んで判定',
  patch_xattn2: '比較実験：画像の細部（小区画）から注目する所を2段階で選んで判定',
};

/** 版の学習方法の表示名。学習方法を記録していない古い版は、すべて2段階判定で学習したもの。 */
export const headLabel = (head: RecordedHead | null | undefined): string => {
  const h = head ?? 'logreg';
  return h === 'mlp' || h === 'logreg' ? HEAD_LABEL[h] : EXPERIMENT_LABEL[h];
};

function useHead(): { head: Head; ready: boolean } {
  const settings = useSettings();
  return { head: settings.data?.settings.classifier.head ?? 'mlp', ready: !!settings.data };
}

/** 学習方法の選択欄。選ぶとその場で設定（classifier.head）に保存し、次の学習から使う。 */
export function HeadSelect({ disabled }: { disabled: boolean }) {
  const { head, ready } = useHead();
  const save = useSaveSettings();
  return (
    <label className="flex items-center gap-1.5 text-xs text-muted">
      学習方法
      <select
        aria-label="学習方法"
        aria-describedby="head-description"
        className={`${inputCls} !w-auto !py-1`}
        value={head}
        disabled={disabled || !ready || save.isPending}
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

/**
 * 学習方法の説明。2つの方法の違いを、選択欄の近くに両方とも常に出す
 * （ツールチップに隠さない。選び直すとその場で保存されるので、選ぶ前に読めるようにする）。
 */
export function HeadDescription({ className = '' }: { className?: string }) {
  const { head, ready } = useHead();
  if (!ready) return null;
  return (
    <ul id="head-description" className={`space-y-1 text-xs text-muted ${className}`}>
      {(Object.keys(HEAD_LABEL) as Head[]).map((h) => (
        <li key={h} className={h === head ? 'text-fg' : undefined}>
          <span className="font-bold">
            {HEAD_LABEL[h]}
            {h === head && '（選択中）'}
          </span>
          ：{HEAD_DESCRIPTION[h]}
        </li>
      ))}
    </ul>
  );
}
