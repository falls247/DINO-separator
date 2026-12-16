import type { TreeNode } from '../../api/types';

export type CheckState = 'checked' | 'unchecked' | 'indeterminate';

const isUnder = (path: string, ancestor: string) => path === ancestor || path.startsWith(ancestor + '/');

export function normalizeExcluded(paths: Iterable<string>): string[] {
  const sorted = [...new Set(paths)].sort();
  return sorted.filter((p) => !sorted.some((q) => q !== p && p.startsWith(q + '/')));
}

/** 祖先を含めて除外されているか。 */
export function isEffectivelyExcluded(excluded: ReadonlySet<string>, path: string): boolean {
  for (const e of excluded) if (isUnder(path, e)) return true;
  return false;
}

/** 配下に学習対象外へ置けないフォルダ（該当なし保存先）は判定から除く。 */
function checkable(node: TreeNode): boolean {
  return !node.is_unknown_dest;
}

export function checkState(node: TreeNode, excluded: ReadonlySet<string>): CheckState {
  if (isEffectivelyExcluded(excluded, node.path)) return 'unchecked';
  let any = false;
  const walk = (n: TreeNode) => {
    for (const c of n.children ?? []) {
      if (!checkable(c)) continue;
      if (isEffectivelyExcluded(excluded, c.path)) any = true;
      else walk(c);
    }
  };
  walk(node);
  return any ? 'indeterminate' : 'checked';
}

export function findNode(root: TreeNode, path: string): TreeNode | null {
  if (root.path === path) return root;
  for (const c of root.children ?? []) {
    if (path === c.path || path.startsWith(c.path + '/')) return findNode(c, path);
  }
  return null;
}

/**
 * チェックの変更を除外リストへ反映する。
 * - 外す：そのフォルダを除外に加え、配下の個別の除外は吸収する（親を外すと配下もまとめて外れる）
 * - 入れる：そのフォルダ以下の除外をすべて解除する。祖先が除外済みなら、祖先の除外を外して
 *   「経路上の兄弟」を除外し直す（除外リストは「除外するフォルダ」だけを持つため）
 */
export function setChecked(root: TreeNode, excluded: ReadonlySet<string>, path: string, checked: boolean): Set<string> {
  const node = findNode(root, path);
  if (!node || node.is_unknown_dest) return new Set(excluded);
  const next = new Set([...excluded].filter((e) => !(e === path || e.startsWith(path + '/'))));
  if (!checked) {
    if (!isEffectivelyExcluded(next, path)) next.add(path);
    return new Set(normalizeExcluded(next));
  }
  const top = [...excluded].find((e) => path.startsWith(e + '/'));
  if (top) {
    next.delete(top);
    const parts = path.split('/');
    let cur = findNode(root, top);
    for (let depth = top.split('/').length; cur && depth <= parts.length; depth++) {
      const onPath = parts.slice(0, depth + 1).join('/');
      for (const c of cur.children ?? []) {
        if (c.path === onPath || c.is_unknown_dest || depth >= parts.length) continue;
        next.add(c.path);
      }
      cur = (cur.children ?? []).find((c) => c.path === onPath) ?? null;
    }
  }
  return new Set(normalizeExcluded(next));
}

export interface Totals {
  targets: number;
  destinations: number;
  images: number;
}

/** 現在の（未保存を含む）除外設定での学習対象の合計。 */
export function computeTotals(root: TreeNode, excluded: ReadonlySet<string>): Totals {
  const targets = new Set<string>();
  let destinations = 0;
  let images = 0;
  const walk = (n: TreeNode, top: string) => {
    if (n.path && checkable(n) && !isEffectivelyExcluded(excluded, n.path) && n.direct_count > 0) {
      destinations++;
      images += n.direct_count;
      targets.add(top);
    }
    for (const c of n.children ?? []) if (checkable(c)) walk(c, top || c.path);
  };
  walk(root, '');
  return { targets: targets.size, destinations, images };
}

export function serverExcluded(root: TreeNode): string[] {
  const out: string[] = [];
  const walk = (n: TreeNode) => {
    if (n.excluded) out.push(n.path);
    for (const c of n.children ?? []) walk(c);
  };
  walk(root);
  return normalizeExcluded(out);
}

/**
 * ツリーのチェックから作った除外に、保存済みの除外のうちツリーにないフォルダ（設定画面で追加した、
 * まだ存在しないフォルダなど）を足す。除外の API は全置換なので、足さないと保存で消える。
 */
export function withMissingExcluded(root: TreeNode, excluded: Iterable<string>, saved: readonly string[]): string[] {
  const inTree = new Set<string>();
  const walk = (n: TreeNode) => {
    inTree.add(n.path);
    for (const c of n.children ?? []) walk(c);
  };
  walk(root);
  return normalizeExcluded([...excluded, ...saved.filter((p) => !inTree.has(p))]);
}

export function sameSet(a: ReadonlySet<string>, b: ReadonlySet<string>): boolean {
  return a.size === b.size && [...a].every((x) => b.has(x));
}
