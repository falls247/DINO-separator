import type { Candidate, PredictionDetail } from '../../api/types';

const METHOD_LABEL: Record<string, string> = { logreg: 'ロジスティック回帰', knn: 'k 近傍法', none: 'なし', mlp: 'ニューラルネット' };
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;

/** 候補のスコア内訳（第1段 × 第2段）。内訳のない古い結果では null。 */
export function breakdownText(c: Candidate): string | null {
  if (c.score1 == null) return null;
  const s2 = c.score2 == null ? '' : ` × ${pct(c.score2)}`;
  return `分類対象 ${pct(c.score1)}${s2}（第2段: ${METHOD_LABEL[c.stage2_method ?? 'none'] ?? c.stage2_method}）`;
}

/** 「該当なし」と判定された根拠。τ1 未満の確率と τ2 未満の類似度の両方を挙げる。 */
export function unknownReasons(d: PredictionDetail): string[] {
  const out: string[] = [];
  if (d.max_prob < d.tau1) out.push(`最大確率 ${pct(d.max_prob)} が τ1（${pct(d.tau1)}）未満`);
  if (d.max_sim < d.tau2) out.push(`最大類似度 ${d.max_sim.toFixed(3)} が τ2（${d.tau2.toFixed(3)}）未満`);
  return out;
}

/** 「混在」の根拠：タイルごとの第1候補の分類対象を、件数の多い順にまとめる。 */
export function tileSummary(d: PredictionDetail): { target: string; count: number }[] {
  const m = new Map<string, number>();
  for (const t of d.tile_targets ?? []) m.set(t.target, (m.get(t.target) ?? 0) + 1);
  return [...m].map(([target, count]) => ({ target, count })).sort((a, b) => b.count - a.count || a.target.localeCompare(b.target));
}
