import type { InboxItem } from '../../api/types';
import type { Dir } from './keymap';

export type Row = { kind: 'header'; key: string; label: string; count: number } | { kind: 'items'; key: string; items: InboxItem[] };

export const NO_TARGET_LABEL = '候補なし';

export function targetOf(it: InboxItem): string {
  return it.candidates?.[0]?.target ?? NO_TARGET_LABEL;
}

/** 一覧を仮想化用の行へ並べ直す。grouped なら第1候補の分類対象ごとに見出し行を挟む。 */
export function buildRows(items: InboxItem[], columns: number, grouped: boolean): Row[] {
  const cols = Math.max(1, columns);
  const chunk = (list: InboxItem[], prefix: string): Row[] => {
    const rows: Row[] = [];
    for (let i = 0; i < list.length; i += cols) rows.push({ kind: 'items', key: `${prefix}:${i}`, items: list.slice(i, i + cols) });
    return rows;
  };
  if (!grouped) return chunk(items, 'all');
  const groups = new Map<string, InboxItem[]>();
  for (const it of items) {
    const t = targetOf(it);
    const g = groups.get(t);
    if (g) g.push(it);
    else groups.set(t, [it]);
  }
  const names = [...groups.keys()].sort((a, b) => (a === NO_TARGET_LABEL ? 1 : b === NO_TARGET_LABEL ? -1 : a.localeCompare(b, 'ja')));
  return names.flatMap((name) => {
    const list = groups.get(name) as InboxItem[];
    return [{ kind: 'header', key: `h:${name}`, label: name, count: list.length } as Row, ...chunk(list, `g:${name}`)];
  });
}

/** 画面上の並び順（移動・範囲選択の基準）。 */
export function flatOrder(rows: Row[]): string[] {
  const out: string[] = [];
  for (const r of rows) if (r.kind === 'items') for (const it of r.items) out.push(it.id);
  return out;
}

/** 方向キーの移動先。端では null（その場にとどまる）。見出し行は飛ばす。 */
export function neighbour(rows: Row[], id: string, dir: Dir): string | null {
  const itemRows = rows.filter((r): r is Extract<Row, { kind: 'items' }> => r.kind === 'items');
  let ri = -1;
  let ci = -1;
  for (let r = 0; r < itemRows.length && ri < 0; r++) {
    const c = (itemRows[r] as Extract<Row, { kind: 'items' }>).items.findIndex((it) => it.id === id);
    if (c >= 0) {
      ri = r;
      ci = c;
    }
  }
  if (ri < 0) return null;
  const row = itemRows[ri] as Extract<Row, { kind: 'items' }>;
  switch (dir) {
    case 'left':
      if (ci > 0) return (row.items[ci - 1] as InboxItem).id;
      if (ri > 0) return lastOf(itemRows[ri - 1]);
      return null;
    case 'right':
      if (ci < row.items.length - 1) return (row.items[ci + 1] as InboxItem).id;
      if (ri < itemRows.length - 1) return ((itemRows[ri + 1] as typeof row).items[0] as InboxItem).id;
      return null;
    case 'up':
    case 'down': {
      const t = itemRows[ri + (dir === 'up' ? -1 : 1)];
      if (!t) return null;
      return (t.items[Math.min(ci, t.items.length - 1)] as InboxItem).id;
    }
  }
}

function lastOf(r: Extract<Row, { kind: 'items' }> | undefined): string | null {
  return r ? (r.items[r.items.length - 1] as InboxItem).id : null;
}

/** 保存・保留で消える項目を除いたうえで、次にカーソルを置く項目。 */
export function nextCursorAfter(order: string[], acted: ReadonlySet<string>, from: string | null): string | null {
  const start = from ? order.indexOf(from) : -1;
  for (let i = Math.max(start, 0); i < order.length; i++) if (!acted.has(order[i] as string)) return order[i] as string;
  for (let i = Math.min(start, order.length) - 1; i >= 0; i--) if (!acted.has(order[i] as string)) return order[i] as string;
  return null;
}
