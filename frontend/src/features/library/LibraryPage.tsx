import { useMutation, useQueryClient } from '@tanstack/react-query';
import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { api, errorMessage } from '../../api/client';
import { qk, useTree } from '../../api/queries';
import type { TreeNode } from '../../api/types';
import { Badge, Button, Card, ErrorNote, IndeterminateProgress, PageHeader } from '../../components/ui';
import { toast } from '../../stores';
import { checkState, computeTotals, sameSet, serverExcluded, setChecked, withMissingExcluded, type CheckState } from './treeLogic';

const WARN_LABEL: Record<string, string> = { FEW_IMAGES: '枚数不足', SINGLE_IMAGE_EXCLUDED: '1枚のみ（学習から除外）', DUPLICATES: '重複あり' };

export function LibraryPage() {
  const { data, error, refetch, isPending } = useTree();
  const qc = useQueryClient();
  const [draft, setDraft] = useState<Set<string> | null>(null);
  const [collapsed, setCollapsed] = useState<Set<string>>(new Set());

  const server = useMemo(() => new Set(data ? serverExcluded(data.root) : []), [data]);
  const excluded = draft ?? server;
  const dirty = draft !== null && !sameSet(draft, server);
  const totals = useMemo(() => (data ? computeTotals(data.root, excluded) : null), [data, excluded]);

  const save = useMutation({
    // 全置換 API。ツリーにない除外（設定画面で追加した未作成のフォルダなど）は保存直前の値から引き継ぐ
    mutationFn: async () => {
      const saved = (await api.getSettings()).settings.training.excluded ?? [];
      return api.putExclusions(data ? withMissingExcluded(data.root, excluded, saved) : [...excluded].sort());
    },
    onSuccess: async () => {
      await Promise.all([qc.refetchQueries({ queryKey: qk.tree }), qc.invalidateQueries({ queryKey: qk.settings }), qc.invalidateQueries({ queryKey: qk.trainSummary })]);
      setDraft(null);
      toast.success('除外設定を保存した（config.toml）');
    },
    onError: (e) => toast.error(`保存できなかった：${errorMessage(e)}`),
  });

  useEffect(() => {
    if (!dirty) return;
    const h = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', h);
    return () => window.removeEventListener('beforeunload', h);
  }, [dirty]);

  const toggleCollapse = (p: string) =>
    setCollapsed((s) => {
      const n = new Set(s);
      if (n.has(p)) n.delete(p);
      else n.add(p);
      return n;
    });

  return (
    <div className="h-full overflow-auto p-5">
      <PageHeader title="ライブラリ" sub="正解画像のフォルダ。チェックを外したフォルダは学習に使わない（手動での保存先としては選べる）。">
        {dirty && <Badge tone="warn">未保存の変更あり</Badge>}
        <Button disabled={!dirty || save.isPending} onClick={() => setDraft(null)}>
          変更を破棄
        </Button>
        <Button variant="primary" disabled={!dirty || save.isPending} onClick={() => save.mutate()}>
          {save.isPending ? '保存中…' : '保存'}
        </Button>
      </PageHeader>

      {error && <ErrorNote error={error} onRetry={() => void refetch()} />}
      {isPending && !error && <LoadingIndicator />}
      {data && totals && (
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_280px]">
          <Card title="フォルダツリー" actions={<span className="text-xs text-muted">正解ルート配下</span>}>
            {(data.root.children ?? []).length === 0 && <p className="text-muted">フォルダがない。設定画面で正解ルートを確認する。</p>}
            <ul role="tree" aria-label="フォルダツリー">
              {(data.root.children ?? []).map((c) => (
                <TreeRow key={c.path} node={c} depth={0} excluded={excluded} collapsed={collapsed} onToggleCollapse={toggleCollapse} onCheck={(p, v) => setDraft(setChecked(data.root, excluded, p, v))} />
              ))}
            </ul>
          </Card>

          <div className="space-y-4">
            <Card title={dirty ? '学習対象の合計（未保存の変更を反映）' : '学習対象の合計'}>
              <dl className="grid grid-cols-3 gap-2 text-center" aria-label="学習対象の合計">
                <Stat label="分類対象" value={totals.targets} />
                <Stat label="振り分け先" value={totals.destinations} />
                <Stat label="画像" value={totals.images} unit="枚" />
              </dl>
              {(data.summary.n_unhashed ?? 0) > 0 && (
                <p className="mt-3 text-xs text-muted" data-testid="n-unhashed">
                  ハッシュ未計算：{(data.summary.n_unhashed ?? 0).toLocaleString()} 枚（学習の開始時に計算する。大きなライブラリでは時間がかかる）
                </p>
              )}
              <p className="mt-3 text-xs text-muted">
                保存後、<Link to="/training" className="text-accent underline">学習</Link>画面で再学習する。
              </p>
            </Card>
            <Card title={`読めなかったファイル（${(data.unreadable ?? []).length} 件）`}>
              {(data.unreadable ?? []).length === 0 ? (
                <p className="text-muted">なし</p>
              ) : (
                <ul className="space-y-1.5 text-xs">
                  {(data.unreadable ?? []).map((u) => (
                    <li key={u.path}>
                      <div className="font-mono break-all">{u.path}</div>
                      <div className="text-muted">{u.reason}</div>
                    </li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}

export function LoadingIndicator() {
  const [sec, setSec] = useState(0);
  useEffect(() => {
    const t = setInterval(() => setSec((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, []);
  return (
    <div className="max-w-md" data-testid="library-loading">
      <IndeterminateProgress label="ライブラリを読み込み中…" elapsedSec={sec} />
      <p className="mt-1 text-xs text-muted">フォルダを走査して枚数を数えている。大きなライブラリでは時間がかかる。</p>
    </div>
  );
}

function Stat({ label, value, unit }: { label: string; value: number; unit?: string }) {
  return (
    <div className="rounded-md bg-surface2 px-1 py-2">
      <dt className="text-[11px] text-muted">{label}</dt>
      <dd className="text-lg font-bold tnum">
        {value.toLocaleString()}
        {unit && <span className="ml-0.5 text-xs font-normal">{unit}</span>}
      </dd>
    </div>
  );
}

function CheckBox({ state, disabled, label, onChange }: { state: CheckState; disabled?: boolean; label: string; onChange: (checked: boolean) => void }) {
  const ref = useRef<HTMLInputElement>(null);
  useEffect(() => {
    if (ref.current) ref.current.indeterminate = state === 'indeterminate';
  }, [state]);
  return (
    <input
      ref={ref}
      type="checkbox"
      className="h-4 w-4 accent-[var(--accent)]"
      aria-label={label}
      checked={state === 'checked'}
      aria-checked={state === 'indeterminate' ? 'mixed' : state === 'checked'}
      disabled={disabled}
      onChange={(e) => onChange(e.target.checked)}
    />
  );
}

export function TreeRow({ node, depth, excluded, collapsed, onToggleCollapse, onCheck }: { node: TreeNode; depth: number; excluded: ReadonlySet<string>; collapsed: ReadonlySet<string>; onToggleCollapse: (p: string) => void; onCheck: (path: string, checked: boolean) => void }) {
  const kids = node.children ?? [];
  const open = !collapsed.has(node.path);
  const unknown = node.is_unknown_dest;
  const state: CheckState = unknown ? 'unchecked' : checkState(node, excluded);
  return (
    <li role="treeitem" aria-expanded={kids.length ? open : undefined} aria-selected={false}>
      <div className={`flex items-center gap-2 rounded px-1.5 py-1 hover:bg-surface2 ${state === 'unchecked' ? 'text-muted' : ''}`} style={{ paddingLeft: depth * 22 + 6 }}>
        <button type="button" className={`h-5 w-5 text-xs text-muted ${kids.length ? '' : 'invisible'}`} aria-label={open ? `${node.name} を折りたたむ` : `${node.name} を展開`} onClick={() => onToggleCollapse(node.path)}>
          {open ? '▼' : '▶'}
        </button>
        <label className="flex min-w-0 flex-1 cursor-pointer items-center gap-2">
          <CheckBox state={state} disabled={unknown} label={`${node.path} を学習に使う`} onChange={(v) => onCheck(node.path, v)} />
          <span className={`truncate font-medium ${state === 'unchecked' ? 'line-through decoration-1' : ''}`}>{node.name}</span>
        </label>
        {unknown && <Badge tone="accent" title="該当なし保存先。常に学習対象外で、変更できない">該当なし保存先</Badge>}
        {(node.warnings ?? []).map((w) => (
          <Badge key={w} tone="warn">{WARN_LABEL[w] ?? w}</Badge>
        ))}
        <span className="w-28 shrink-0 text-right text-xs text-muted tnum" title="直下の枚数 / 配下を含む枚数">
          {node.direct_count.toLocaleString()}
          {kids.length > 0 && <span> / {node.total_count.toLocaleString()}</span>} 枚
        </span>
      </div>
      {kids.length > 0 && open && (
        <ul role="group">
          {kids.map((c) => (
            <TreeRow key={c.path} node={c} depth={depth + 1} excluded={excluded} collapsed={collapsed} onToggleCollapse={onToggleCollapse} onCheck={onCheck} />
          ))}
        </ul>
      )}
    </li>
  );
}
