/**
 * 保留率の目安（T0a 6節）：交差検証の各サンプルで「max_prob < τ1 または max_sim < τ2」の割合。
 * 配列の同じ添字が同じサンプル。長さが違う場合は短いほうに合わせる。
 */
export function holdRate(maxProb: readonly number[], maxSim: readonly number[], tau1: number, tau2: number): number | null {
  const n = Math.min(maxProb.length, maxSim.length);
  if (n === 0) return null;
  let hit = 0;
  for (let i = 0; i < n; i++) if ((maxProb[i] as number) < tau1 || (maxSim[i] as number) < tau2) hit++;
  return hit / n;
}
