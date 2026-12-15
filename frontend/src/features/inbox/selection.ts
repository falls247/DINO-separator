import { create } from 'zustand';

export interface Sel {
  cursorId: string | null;
  anchorId: string | null;
  selected: ReadonlySet<string>;
}

export const EMPTY_SEL: Sel = { cursorId: null, anchorId: null, selected: new Set() };

/** 1件だけを選んでカーソルを置く（矢印キー・通常クリック）。 */
export function selectOnly(id: string): Sel {
  return { cursorId: id, anchorId: id, selected: new Set([id]) };
}

/** Ctrl クリック：選択の追加・解除。カーソルはその項目へ。 */
export function toggleSel(s: Sel, id: string): Sel {
  const next = new Set(s.selected);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return { cursorId: id, anchorId: id, selected: next };
}

/** Shift クリック・Shift+矢印：アンカーから id までを選択（アンカーは保つ）。 */
export function extendSel(s: Sel, id: string, order: readonly string[]): Sel {
  const anchor = s.anchorId ?? s.cursorId ?? id;
  const a = order.indexOf(anchor);
  const b = order.indexOf(id);
  if (a < 0 || b < 0) return selectOnly(id);
  const [lo, hi] = a < b ? [a, b] : [b, a];
  return { cursorId: id, anchorId: anchor, selected: new Set(order.slice(lo, hi + 1)) };
}

export function selectAllSel(s: Sel, order: readonly string[]): Sel {
  return { cursorId: s.cursorId ?? order[0] ?? null, anchorId: s.anchorId, selected: new Set(order) };
}

/** 一覧から消えた項目を選択から外し、カーソルが消えたら fallback へ。 */
export function pruneSel(s: Sel, valid: ReadonlySet<string>, fallback: string | null): Sel {
  const selected = new Set([...s.selected].filter((id) => valid.has(id)));
  const cursorId = s.cursorId && valid.has(s.cursorId) ? s.cursorId : fallback;
  const anchorId = s.anchorId && valid.has(s.anchorId) ? s.anchorId : cursorId;
  if (selected.size === s.selected.size && cursorId === s.cursorId && anchorId === s.anchorId) return s;
  return { cursorId, anchorId, selected };
}

/** 操作の対象：選択があればそれ、なければカーソルの1件。 */
export function targetIds(s: Sel, order: readonly string[]): string[] {
  if (s.selected.size > 0) return order.filter((id) => s.selected.has(id));
  return s.cursorId ? [s.cursorId] : [];
}

interface Store extends Sel {
  set: (s: Sel) => void;
}
export const useSelection = create<Store>((set) => ({ ...EMPTY_SEL, set: (s) => set({ cursorId: s.cursorId, anchorId: s.anchorId, selected: s.selected }) }));
