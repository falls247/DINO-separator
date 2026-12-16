import type { TreeNode } from '../api/types';

export interface FolderEntry {
  node: TreeNode;
  depth: number;
  /** 親の path（最上位は null）。← で親へ戻るために持つ */
  parent: string | null;
  hasChildren: boolean;
}

/** 開いているフォルダの子だけをたどった、表示順の一覧。最上位は常に出る。 */
export function visibleFolders(root: TreeNode, expanded: ReadonlySet<string>): FolderEntry[] {
  const out: FolderEntry[] = [];
  const walk = (n: TreeNode, depth: number, parent: string | null) => {
    for (const c of n.children ?? []) {
      const hasChildren = (c.children ?? []).length > 0;
      out.push({ node: c, depth, parent, hasChildren });
      if (hasChildren && expanded.has(c.path)) walk(c, depth + 1, c.path);
    }
  };
  walk(root, 0, null);
  return out;
}

/** 検索：path に query を含むフォルダを、閉じているものも含めてすべて平らに返す。 */
export function searchFolders(root: TreeNode, query: string): FolderEntry[] {
  const q = query.trim().toLowerCase();
  const out: FolderEntry[] = [];
  const walk = (n: TreeNode) => {
    for (const c of n.children ?? []) {
      if (c.path.toLowerCase().includes(q)) out.push({ node: c, depth: 0, parent: null, hasChildren: false });
      walk(c);
    }
  };
  walk(root);
  return out;
}

/** path を見せるために開く必要のある祖先（"a/b/c" → "a"、"a/b"）。 */
export function ancestorsOf(path: string): string[] {
  const parts = path.split('/');
  return parts.slice(0, -1).map((_, i) => parts.slice(0, i + 1).join('/'));
}
