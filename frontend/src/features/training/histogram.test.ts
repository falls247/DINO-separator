import { describe, expect, it } from 'vitest';
import { histogram } from './histogram';

describe('histogram', () => {
  it('空配列は全区間 0 件', () => {
    const h = histogram([], 0.5, 10);
    expect(h.bins).toHaveLength(10);
    expect(h.total).toBe(0);
    expect(h.heldCount).toBe(0);
    expect(h.bins.every((b) => b.held + b.kept === 0)).toBe(true);
  });

  it('全件同値は 1 区間に集まり、しきい値で保留側/通過側が決まる', () => {
    const v = Array(7).fill(0.42);
    const below = histogram(v, 0.5, 10);
    expect(below.heldCount).toBe(7);
    expect(below.bins[4]).toMatchObject({ held: 7, kept: 0 });
    expect(below.bins.reduce((s, b) => s + b.held + b.kept, 0)).toBe(7);
    // 値 == しきい値は保留にしない（holdRate と同じ「未満」）
    expect(histogram(v, 0.42, 10).heldCount).toBe(0);
  });

  it('しきい値が端（0 と 1）でも件数が合う。値 1 は最後の区間に入る', () => {
    const v = [0, 0.3, 0.99, 1];
    const lo = histogram(v, 0, 10);
    expect(lo.heldCount).toBe(0);
    expect(lo.bins[9]?.kept).toBe(2);
    const hi = histogram(v, 1, 10);
    expect(hi.heldCount).toBe(3);
    expect(hi.total).toBe(4);
  });

  it('範囲外・非有限値の扱い', () => {
    const h = histogram([-0.2, 1.3, Number.NaN], 0.5, 4);
    expect(h.total).toBe(2);
    expect(h.bins[0]?.held).toBe(1);
    expect(h.bins[3]?.kept).toBe(1);
  });
});
