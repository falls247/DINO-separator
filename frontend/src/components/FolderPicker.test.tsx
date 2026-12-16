import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import type { TreeNode } from '../api/types';
import { FolderPicker } from './FolderPicker';
import { visibleFolders } from './folderTree';

const node = (path: string, children: TreeNode[] = []): TreeNode => ({
  path,
  name: path.split('/').at(-1) ?? path,
  direct_count: 1,
  total_count: 1,
  excluded: false,
  excluded_by_parent: false,
  is_unknown_dest: false,
  children,
});
const tree = node('', [node('A', [node('A/sub', [node('A/sub/deep')])]), node('B')]);

vi.mock('../api/queries', async (orig) => ({
  ...(await orig<typeof import('../api/queries')>()),
  useTree: () => ({ data: { root: tree }, error: null }),
}));

const names = () => within(screen.getByRole('listbox', { name: 'フォルダ' })).getAllByRole('option').map((o) => o.textContent?.replace(/\d+ 枚.*$/, '').replace(/[▶▼]/g, ''));

Element.prototype.scrollIntoView = () => {}; // jsdom にはない

function open(props: { initialPath?: string; onPick?: (p: string) => void } = {}) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <FolderPicker onPick={props.onPick ?? (() => {})} onClose={() => {}} initialPath={props.initialPath} />
    </QueryClientProvider>,
  );
}

describe('保存先のフォルダ選択', () => {
  it('最初は最上位だけ。▶ で開いても保存しない。→ ← で開閉と親への移動', async () => {
    const user = userEvent.setup();
    const onPick = vi.fn();
    open({ onPick });
    expect(names()).toEqual(['A', 'B']);
    await user.click(screen.getByRole('button', { name: 'A を開く' }));
    expect(names()).toEqual(['A', 'sub', 'B']);
    expect(onPick).not.toHaveBeenCalled();

    const search = screen.getByLabelText('フォルダを検索');
    await user.keyboard('{ArrowDown}{ArrowRight}'); // sub を開く
    expect(names()).toEqual(['A', 'sub', 'deep', 'B']);
    await user.keyboard('{ArrowRight}{ArrowLeft}{ArrowLeft}'); // deep へ → 親の sub へ → sub を閉じる
    expect(names()).toEqual(['A', 'sub', 'B']);
    await user.keyboard('{Enter}');
    expect(onPick).toHaveBeenCalledWith('A/sub');
    expect(search).toBeTruthy();
  });

  it('initialPath の祖先を開いて選び、検索では閉じたフォルダも平らに出す', async () => {
    const user = userEvent.setup();
    open({ initialPath: 'A/sub/deep' });
    expect(names()).toEqual(['A', 'sub', 'deep', 'B']);
    expect(screen.getByRole('option', { selected: true }).id).toBe('fp-A/sub/deep');
    await user.click(screen.getByRole('button', { name: 'sub を閉じる' }));
    await user.type(screen.getByLabelText('フォルダを検索'), 'deep');
    expect(names()).toEqual(['A/sub/deep']);
  });

  it('visibleFolders は開いたフォルダの子だけをたどる', () => {
    expect(visibleFolders(tree, new Set(['A/sub'])).map((e) => e.node.path)).toEqual(['A', 'B']); // 親が閉じていれば出ない
    expect(visibleFolders(tree, new Set(['A'])).map((e) => [e.node.path, e.parent])).toEqual([['A', null], ['A/sub', 'A'], ['B', null]]);
  });
});
