import { useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { api, errorMessage } from '../api/client';
import { qk, useTree } from '../api/queries';
import type { TreeNode } from '../api/types';
import { Dialog } from './Dialog';
import { Badge, Button, inputCls } from './ui';

interface Entry {
  node: TreeNode;
  depth: number;
}

function flatten(root: TreeNode): Entry[] {
  const out: Entry[] = [];
  const walk = (n: TreeNode, depth: number) => {
    for (const c of n.children ?? []) {
      out.push({ node: c, depth });
      walk(c, depth + 1);
    }
  };
  walk(root, 0);
  return out;
}

/**
 * 検索つきフォルダ選択。正解ルート配下のフォルダを選ぶ（除外フォルダも手動の保存先としては選べる。ADR-007）。
 * 該当なし保存先は通常の保存先にできないため選べない。新規フォルダは選択中のフォルダの下に作る。
 */
export function FolderPicker({ title = '保存先のフォルダを選ぶ', onPick, onClose }: { title?: string; onPick: (path: string) => void; onClose: () => void }) {
  const { data, error } = useTree();
  const qc = useQueryClient();
  const [query, setQuery] = useState('');
  const [active, setActive] = useState(0);
  const [newName, setNewName] = useState('');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const listRef = useRef<HTMLUListElement>(null);

  const entries = useMemo(() => {
    if (!data) return [];
    const all = flatten(data.root);
    const q = query.trim().toLowerCase();
    return q ? all.filter((e) => e.node.path.toLowerCase().includes(q)).map((e) => ({ ...e, depth: 0 })) : all;
  }, [data, query]);

  const clampedActive = Math.min(active, Math.max(0, entries.length - 1));
  const current = entries[clampedActive]?.node ?? null;
  const parentForNew = current && !current.is_unknown_dest ? current.path : '';

  useEffect(() => {
    listRef.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  }, [clampedActive, entries]);

  const choose = (n: TreeNode | null) => {
    if (n && !n.is_unknown_dest) onPick(n.path);
  };

  const create = async () => {
    const name = newName.trim();
    if (!name) return;
    setBusy(true);
    setErr(null);
    try {
      const r = await api.createFolder(parentForNew, name);
      await qc.invalidateQueries({ queryKey: qk.tree });
      onPick(r.path);
    } catch (e) {
      setErr(errorMessage(e));
    } finally {
      setBusy(false);
    }
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (e.target instanceof HTMLInputElement && e.target.dataset.role === 'new-name') {
      if (e.key === 'Enter') {
        e.preventDefault();
        void create();
      }
      return;
    }
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setActive(Math.min(entries.length - 1, clampedActive + 1));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setActive(Math.max(0, clampedActive - 1));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      choose(current);
    }
  };

  return (
    <Dialog title={title} onClose={onClose} width="max-w-xl">
      <div onKeyDown={onKey} className="space-y-3">
        <input data-autofocus aria-label="フォルダを検索" role="combobox" aria-expanded aria-controls="folder-list" aria-activedescendant={current ? `fp-${current.path}` : undefined} className={`${inputCls} w-full`} placeholder="フォルダ名で検索…（↑↓で移動、Enter で決定）" value={query} onChange={(e) => { setQuery(e.target.value); setActive(0); }} />
        {error && <p className="text-danger">フォルダ一覧を取得できない：{errorMessage(error)}</p>}
        <ul id="folder-list" ref={listRef} role="listbox" aria-label="フォルダ" className="h-64 overflow-auto rounded-md border border-border">
          {entries.map((e, i) => (
            <li
              key={e.node.path}
              id={`fp-${e.node.path}`}
              role="option"
              aria-selected={i === clampedActive}
              aria-disabled={e.node.is_unknown_dest}
              onMouseEnter={() => setActive(i)}
              onClick={() => choose(e.node)}
              className={`flex cursor-pointer items-center gap-2 px-2 py-1 ${i === clampedActive ? 'bg-accent-soft' : ''} ${e.node.is_unknown_dest ? 'cursor-not-allowed opacity-50' : ''}`}
              style={{ paddingLeft: 8 + e.depth * 18 }}
            >
              <span className="truncate">{query ? e.node.path : e.node.name}</span>
              {e.node.excluded || e.node.excluded_by_parent ? <Badge tone="neutral">学習対象外</Badge> : null}
              {e.node.is_unknown_dest && <Badge tone="accent">該当なし保存先</Badge>}
              <span className="ml-auto text-xs text-muted tnum">{e.node.direct_count} 枚</span>
            </li>
          ))}
          {data && entries.length === 0 && <li className="px-3 py-4 text-muted">該当するフォルダがない</li>}
        </ul>
        <div className="rounded-md border border-border bg-surface2 p-2.5">
          <div className="mb-1 text-xs text-muted">
            新規フォルダ（作成先：<span className="font-mono text-fg">{parentForNew || '正解ルート直下'}</span>）
          </div>
          <div className="flex gap-2">
            <input data-role="new-name" aria-label="新規フォルダ名" className={`${inputCls} flex-1`} placeholder="フォルダ名" value={newName} onChange={(e) => setNewName(e.target.value)} />
            <Button disabled={!newName.trim() || busy} onClick={() => void create()}>
              作成して選ぶ
            </Button>
          </div>
          {err && <p role="alert" className="mt-1 text-xs text-danger">{err}</p>}
        </div>
        <div className="flex justify-end gap-2">
          <Button onClick={onClose}>キャンセル</Button>
          <Button variant="primary" disabled={!current || current.is_unknown_dest} onClick={() => choose(current)}>
            ここへ保存
          </Button>
        </div>
      </div>
    </Dialog>
  );
}
