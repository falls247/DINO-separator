import { act, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { useState } from 'react';
import { describe, expect, it, vi } from 'vitest';
import type { TreeNode } from '../../api/types';
import { LoadingIndicator, TreeRow } from './LibraryPage';
import { setChecked } from './treeLogic';

const leaf = (path: string): TreeNode => ({ path, name: path.split('/').pop() ?? '', direct_count: 5, total_count: 5, excluded: false, excluded_by_parent: false, is_unknown_dest: false, warnings: [], children: [] });
const parent: TreeNode = { path: 'A', name: 'A', direct_count: 0, total_count: 10, excluded: false, excluded_by_parent: false, is_unknown_dest: false, warnings: [], children: [leaf('A/X'), leaf('A/Y')] };
const root: TreeNode = { ...parent, path: '', name: '', children: [parent] };

function Harness() {
  const [ex, setEx] = useState<Set<string>>(new Set());
  return (
    <ul>
      <TreeRow node={parent} depth={0} excluded={ex} collapsed={new Set()} onToggleCollapse={() => undefined} onCheck={(p, v) => setEx(setChecked(root, ex, p, v))} />
    </ul>
  );
}

describe('フォルダツリーの操作', () => {
  it('子を外すと親が中間状態になる。親の操作は配下へまとめて及ぶ', async () => {
    const user = userEvent.setup();
    render(<Harness />);
    const a = screen.getByRole('checkbox', { name: 'A を学習に使う' }) as HTMLInputElement;
    const x = screen.getByRole('checkbox', { name: 'A/X を学習に使う' }) as HTMLInputElement;
    const y = screen.getByRole('checkbox', { name: 'A/Y を学習に使う' }) as HTMLInputElement;

    await user.click(x);
    expect(x.checked).toBe(false);
    expect(a.indeterminate).toBe(true);

    await user.click(a); // 中間状態の親をクリック → 配下がすべて入る
    expect(a.checked).toBe(true);
    expect(a.indeterminate).toBe(false);
    expect(x.checked).toBe(true);
    expect(y.checked).toBe(true);

    await user.click(a); // 親を外す → 配下もまとめて外れる
    expect(a.checked).toBe(false);
    expect(x.checked).toBe(false);
    expect(y.checked).toBe(false);
  });
});

describe('ライブラリ読込みの進捗', () => {
  it('不定進捗バーと経過秒を出す', () => {
    vi.useFakeTimers();
    render(<LoadingIndicator />);
    expect(screen.getByRole('progressbar', { name: 'ライブラリを読み込み中…' })).toBeTruthy();
    expect(screen.queryByText(/秒経過/)).toBeNull();
    act(() => {
      vi.advanceTimersByTime(3000);
    });
    expect(screen.getByText('3 秒経過')).toBeTruthy();
    vi.useRealTimers();
  });
});
