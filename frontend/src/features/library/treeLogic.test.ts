import { describe, expect, it } from 'vitest';
import type { TreeNode } from '../../api/types';
import { checkState, computeTotals, setChecked, withMissingExcluded } from './treeLogic';

const n = (path: string, direct: number, children: TreeNode[] = [], extra: Partial<TreeNode> = {}): TreeNode => ({
  path,
  name: path.split('/').pop() ?? '',
  direct_count: direct,
  total_count: direct + children.reduce((s, c) => s + c.total_count, 0),
  excluded: false,
  excluded_by_parent: false,
  is_unknown_dest: false,
  warnings: [],
  children,
  ...extra,
});

const Y = n('A/Y', 20, [n('A/Y/1', 5)]);
const A = n('A', 2, [n('A/X', 10), Y]);
const B = n('B', 30);
const U = n('U', 4, [], { is_unknown_dest: true });
const root = n('', 0, [A, B, U]);

describe('ツリーのチェック連動', () => {
  it('親を外すと配下もまとめて外れ、個別の除外は親に吸収される', () => {
    const ex = setChecked(root, new Set(['A/X']), 'A', false);
    expect([...ex]).toEqual(['A']);
    expect(checkState(Y, ex)).toBe('unchecked');
  });

  it('一部だけ外れた親は中間状態になり、全部戻すとチェック状態に戻る', () => {
    let ex = setChecked(root, new Set(), 'A/Y/1', false);
    expect(checkState(A, ex)).toBe('indeterminate');
    expect(checkState(Y, ex)).toBe('indeterminate');
    ex = setChecked(root, ex, 'A/Y/1', true);
    expect(checkState(A, ex)).toBe('checked');
  });

  it('除外済みの親の配下だけを入れ直すと、経路上の兄弟が除外に残る', () => {
    const ex = setChecked(root, new Set(['A']), 'A/Y/1', true);
    expect([...ex].sort()).toEqual(['A/X']);
    expect(checkState(A, ex)).toBe('indeterminate');
  });

  it('ツリーにない保存済みの除外は、ツリーから保存しても消えない', () => {
    // B のチェックを戻し、A/X を外した。設定画面で足した「未作成」はツリーにないので残す
    expect(withMissingExcluded(root, ['A/X'], ['B', '未作成/フォルダ'])).toEqual(['A/X', '未作成/フォルダ']);
  });

  it('該当なし保存先は変更できず、合計にも含めない', () => {
    expect(setChecked(root, new Set(), 'U', false).size).toBe(0);
    expect(computeTotals(root, new Set())).toEqual({ targets: 2, destinations: 5, images: 67 });
    expect(computeTotals(root, new Set(['A/Y']))).toEqual({ targets: 2, destinations: 3, images: 42 });
  });
});
