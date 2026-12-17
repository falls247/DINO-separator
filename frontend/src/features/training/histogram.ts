export interface HistBin {
  x0: number;
  x1: number;
  /** しきい値未満（保留になる側）の件数 */
  held: number;
  /** しきい値以上の件数 */
  kept: number;
}

export interface Histogram {
  bins: HistBin[];
  total: number;
  /** しきい値未満の件数（保留になる件数） */
  heldCount: number;
}

/**
 * [lo, hi] を bins 等分し、各区間の件数を「しきい値未満 / 以上」に分けて数える。
 * 範囲外の値は端の区間に含める。値 hi は最後の区間に入る。非有限値は無視する。
 * 保留判定は holdRate と同じく `値 < しきい値`。
 */
export function histogram(values: readonly number[], threshold: number, bins = 20, lo = 0, hi = 1): Histogram {
  const n = Math.max(1, Math.floor(bins));
  const w = (hi - lo) / n;
  const out: HistBin[] = Array.from({ length: n }, (_, i) => ({ x0: lo + i * w, x1: lo + (i + 1) * w, held: 0, kept: 0 }));
  let total = 0;
  let heldCount = 0;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    const i = Math.min(n - 1, Math.max(0, Math.floor((v - lo) / w)));
    const b = out[i] as HistBin;
    if (v < threshold) {
      b.held++;
      heldCount++;
    } else b.kept++;
    total++;
  }
  return { bins: out, total, heldCount };
}
