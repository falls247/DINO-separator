import { describe, expect, it } from 'vitest';
import type { InboxItem } from '../../api/types';
import { imageUrl } from '../../api/client';
import { holdRate } from '../training/holdRate';
import { buildRows, flatOrder, neighbour, nextCursorAfter } from './grid';
import { breakdownText, tileSummary, unknownReasons } from './explain';
import { resolveKey } from './keymap';
import { EMPTY_SEL, extendSel, pruneSel, selectOnly, targetIds, toggleSel } from './selection';

const item = (id: string, target?: string): InboxItem => ({
  id,
  filename: `${id}.png`,
  width: 10,
  height: 10,
  size_bytes: 1,
  sha256: 'a'.repeat(64),
  status: 'predicted',
  hold_reason: null,
  flags: [],
  candidates: target ? [{ path: target, target, score: 0.9 }] : [],
  model_version: 1,
  stale: false,
  added_at: '2026-01-01T00:00:00Z',
});
const items = ['a', 'b', 'c', 'd', 'e', 'f', 'g'].map((id) => item(id));

describe('選択状態', () => {
  const order = flatOrder(buildRows(items, 3, false));

  it('クリックで1件、Ctrl で追加・解除、Shift で範囲', () => {
    let s = selectOnly('b');
    s = toggleSel(s, 'e');
    expect([...s.selected].sort()).toEqual(['b', 'e']);
    s = toggleSel(s, 'b');
    expect([...s.selected]).toEqual(['e']);
    s = extendSel(selectOnly('b'), 'e', order);
    expect([...s.selected]).toEqual(['b', 'c', 'd', 'e']);
    expect(s.anchorId).toBe('b');
  });

  it('操作対象は選択があれば選択（画面順）、なければカーソル。消えた項目は外れる', () => {
    expect(targetIds({ ...EMPTY_SEL, cursorId: 'c' }, order)).toEqual(['c']);
    expect(targetIds(extendSel(selectOnly('e'), 'c', order), order)).toEqual(['c', 'd', 'e']);
    const pruned = pruneSel(extendSel(selectOnly('b'), 'd', order), new Set(['a', 'c', 'd']), 'a');
    expect([...pruned.selected]).toEqual(['c', 'd']);
    expect(pruned.cursorId).toBe('d');
    expect(nextCursorAfter(order, new Set(['c', 'd']), 'd')).toBe('e');
    expect(nextCursorAfter(order, new Set(['g']), 'g')).toBe('f');
  });
});

describe('キーボード操作', () => {
  it('キーをコマンドへ変換する', () => {
    expect(resolveKey({ key: 'Enter' })).toEqual({ type: 'save', index: 0 });
    expect(resolveKey({ key: '2' })).toEqual({ type: 'save', index: 1 });
    expect(resolveKey({ key: 'ArrowDown', shiftKey: true })).toEqual({ type: 'move', dir: 'down', extend: true });
    expect(resolveKey({ key: 'H' })).toEqual({ type: 'hold' });
    expect(resolveKey({ key: 'u' })).toEqual({ type: 'saveUnknown' });
    expect(resolveKey({ key: 'f' })).toEqual({ type: 'openPicker' });
    expect(resolveKey({ key: ' ' })).toEqual({ type: 'toggleDetail' });
    expect(resolveKey({ key: 'z', ctrlKey: true })).toEqual({ type: 'undo' });
    expect(resolveKey({ key: 'Enter', ctrlKey: true })).toBeNull();
    expect(resolveKey({ key: 'h', altKey: true })).toBeNull();
  });

  it('方向キーでグリッドを移動する（端では動かない・見出しは飛ばす）', () => {
    const rows = buildRows(items, 3, false); // a b c / d e f / g
    expect(neighbour(rows, 'b', 'right')).toBe('c');
    expect(neighbour(rows, 'c', 'right')).toBe('d');
    expect(neighbour(rows, 'd', 'left')).toBe('c');
    expect(neighbour(rows, 'e', 'down')).toBe('g'); // 最終行は列を詰める
    expect(neighbour(rows, 'b', 'up')).toBeNull();
    expect(neighbour(rows, 'g', 'right')).toBeNull();

    const grouped = buildRows([item('p1', 'X'), item('p2', 'X'), item('p3', 'X'), item('q1', 'Y')], 2, true);
    expect(grouped.map((r) => r.kind)).toEqual(['header', 'items', 'items', 'header', 'items']);
    expect(neighbour(grouped, 'p3', 'down')).toBe('q1');
    expect(flatOrder(grouped)).toEqual(['p1', 'p2', 'p3', 'q1']);
  });
});

describe('保留率の目安', () => {
  it('max_prob < τ1 または max_sim < τ2 の割合', () => {
    expect(holdRate([0.9, 0.2, 0.9, 0.9], [0.9, 0.9, 0.1, 0.9], 0.35, 0.4)).toBe(0.5);
    expect(holdRate([], [], 0.35, 0.4)).toBeNull();
  });
});

describe('imageUrl', () => {
  it('中身が変わると URL が変わる（同じ項目 ID でもキャッシュを使わない）', () => {
    const before = imageUrl.thumb({ id: 'itm_1', sha256: 'a'.repeat(64) });
    const after = imageUrl.thumb({ id: 'itm_1', sha256: 'b'.repeat(64) });
    expect(before).not.toBe(after);
    expect(before).toBe(`/api/images/itm_1/thumb?v=${'a'.repeat(16)}`);
  });
});

describe('スコアの内訳と判定根拠', () => {
  const d = { max_prob: 0.42, max_sim: 0.3, tau1: 0.5, tau2: 0.45, tile_targets: [{ target: 'B', prob: 0.9 }, { target: 'A', prob: 0.8 }, { target: 'A', prob: 0.7 }], neighbors: [] };

  it('内訳は第1段×第2段と方式を示し、古い結果（内訳なし）では出さない', () => {
    expect(breakdownText({ path: 'A/x', target: 'A', score: 0.5, score1: 0.9, score2: 0.5, stage2_method: 'knn' })).toBe('分類対象 90.0% × 50.0%（第2段: k 近傍法）');
    expect(breakdownText({ path: 'A', target: 'A', score: 0.9, score1: 0.9, score2: null, stage2_method: 'none' })).toBe('分類対象 90.0%（第2段: なし）');
    expect(breakdownText({ path: 'A', target: 'A', score: 0.9 })).toBeNull();
  });

  it('該当なしの根拠は τ1・τ2 の下回った方だけを挙げ、混在はタイルの分類対象を多い順に数える', () => {
    expect(unknownReasons(d)).toHaveLength(2);
    expect(unknownReasons({ ...d, max_sim: 0.9 })).toEqual(['最大確率 42.0% が τ1（50.0%）未満']);
    expect(tileSummary(d)).toEqual([{ target: 'A', count: 2 }, { target: 'B', count: 1 }]);
  });
});
