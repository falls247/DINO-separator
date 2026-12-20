import type { ModelDetail } from '../../api/types';

type Metrics = ModelDetail['metrics'];
export type Method = 'logreg' | 'knn' | 'none' | 'mlp';

export interface TargetRow {
  target: string;
  precision: number;
  recall: number;
  support: number;
  /** 第2段の情報。古い版などで無いときは null */
  method: Method | null;
  nClasses: number | null;
  accuracy: number | null;
  /** 振り分け先ごとの学習枚数（多い順） */
  dests: { path: string; count: number; few: boolean }[];
}

export type SortKey = 'recall' | 'accuracy' | 'support';

export const METHOD_LABEL: Record<Method, string> = { logreg: 'ロジスティック回帰', knn: 'k 近傍法', none: 'なし', mlp: 'ニューラルネット' };
export const METHOD_HINT: Record<Method, string> = {
  logreg: '振り分け先ごとの学習枚数が十分あるため、ロジスティック回帰で決める。',
  knn: '枚数の少ない振り分け先があるため、似ている学習画像5枚で決める。',
  none: '振り分け先が1つしかないため、第2段は使わない。',
  mlp: '学習方法が MLP のとき。1つのニューラルネットがすべての振り分け先を一度に見分ける。正解率は、この分類対象の振り分け先だけで比べた値。',
};

/** 第1段の表に第2段の方式・正解率・振り分け先ごとの枚数を結合する。minSize 未満の振り分け先に few を立てる。 */
export function buildTargetRows(m: Metrics, minSize: number): TargetRow[] {
  const s2 = new Map((m.stage2 ?? []).map((x) => [x.target, x]));
  const counts = m.class_counts ?? [];
  return m.stage1.per_target.map((r) => {
    const x = s2.get(r.target);
    const dests = counts
      .filter((c) => c.target === r.target)
      .map((c) => ({ path: c.path, count: c.count, few: c.count < minSize }))
      .sort((a, b) => b.count - a.count || a.path.localeCompare(b.path, 'ja'));
    return { target: r.target, precision: r.precision, recall: r.recall, support: r.support, method: x?.method ?? null, nClasses: x?.n_classes ?? null, accuracy: x?.accuracy ?? null, dests };
  });
}

/** 昇順で返す。null は方向に関わらず末尾。 */
export function sortRows(rows: TargetRow[], key: SortKey | null, desc: boolean): TargetRow[] {
  if (!key) return rows;
  const val = (r: TargetRow) => r[key];
  return [...rows].sort((a, b) => {
    const x = val(a);
    const y = val(b);
    if (x == null && y == null) return 0;
    if (x == null) return 1;
    if (y == null) return -1;
    return desc ? y - x : x - y;
  });
}
