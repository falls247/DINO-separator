import { Fragment, useState } from 'react';
import type { ModelDetail } from '../../api/types';
import { Badge, pct } from '../../components/ui';
import { buildTargetRows, METHOD_HINT, METHOD_LABEL, sortRows, type SortKey } from './targetRows';

export function TargetTable({ metrics, minSize }: { metrics: ModelDetail['metrics']; minSize: number }) {
  const [sort, setSort] = useState<{ key: SortKey; desc: boolean } | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const rows = sortRows(buildTargetRows(metrics, minSize), sort?.key ?? null, sort?.desc ?? false);
  const toggle = (key: SortKey) => setSort((s) => (s?.key === key ? { key, desc: !s.desc } : { key, desc: true }));
  const arrow = (key: SortKey) => (sort?.key === key ? (sort.desc ? ' ▼' : ' ▲') : '');
  const sortBtn = (key: SortKey, label: string) => (
    <button type="button" className="font-medium hover:text-fg" aria-label={`${label}で並び替え`} onClick={() => toggle(key)}>
      {label}
      {arrow(key)}
    </button>
  );
  return (
    <table className="mb-4 w-full tnum">
      <thead>
        <tr className="border-b border-border text-left text-xs text-muted">
          <th className="py-1 font-medium">分類対象</th>
          <th className="py-1 text-right font-medium">適合率</th>
          <th className="py-1 text-right">{sortBtn('recall', '再現率')}</th>
          <th className="py-1 text-right">{sortBtn('support', '枚数')}</th>
          <th className="py-1 pl-4 font-medium">第2段の方式</th>
          <th className="py-1 text-right font-medium">振り分け先</th>
          <th className="py-1 text-right">{sortBtn('accuracy', '第2段の正解率')}</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => {
          const isOpen = open === r.target;
          const max = Math.max(1, ...r.dests.map((d) => d.count));
          return (
            <Fragment key={r.target}>
              <tr className="border-b border-border last:border-0">
                <td className="py-1">
                  <button type="button" aria-expanded={isOpen} aria-label={`${r.target} の振り分け先を${isOpen ? '閉じる' : '開く'}`} className="mr-1 text-muted" onClick={() => setOpen(isOpen ? null : r.target)}>
                    {isOpen ? '▾' : '▸'}
                  </button>
                  {r.target}
                </td>
                <td className="py-1 text-right">{pct(r.precision, 1)}</td>
                <td className="py-1 text-right">{pct(r.recall, 1)}</td>
                <td className="py-1 text-right">{r.support.toLocaleString()}</td>
                <td className="py-1 pl-4">
                  {r.method ? (
                    <Badge tone={r.method === 'knn' ? 'warn' : r.method === 'logreg' || r.method === 'mlp' ? 'accent' : 'neutral'} title={METHOD_HINT[r.method]}>
                      {METHOD_LABEL[r.method]}
                    </Badge>
                  ) : (
                    '—'
                  )}
                </td>
                <td className="py-1 text-right">{r.nClasses ?? '—'}</td>
                <td className="py-1 text-right" data-testid={`s2acc-${r.target}`}>{r.accuracy == null ? '—' : pct(r.accuracy, 1)}</td>
              </tr>
              {isOpen && (
                <tr className="border-b border-border bg-surface2">
                  <td colSpan={7} className="px-3 py-2">
                    {r.method && <p className="mb-2 text-xs text-muted">{METHOD_HINT[r.method]}</p>}
                    {r.dests.length === 0 ? (
                      <p className="text-xs text-muted">振り分け先ごとの枚数なし</p>
                    ) : (
                      <ul className="space-y-1">
                        {r.dests.map((d) => (
                          <li key={d.path} className="flex items-center gap-2 text-xs" data-testid={`dest-${d.path}`}>
                            <span className="w-48 truncate" title={d.path}>{d.path}</span>
                            <span className="h-2 flex-1 rounded bg-border">
                              <span className={`block h-2 rounded ${d.few ? 'bg-warn' : 'bg-accent'}`} style={{ width: `${(d.count / max) * 100}%` }} />
                            </span>
                            <span className="w-12 text-right">{d.count.toLocaleString()}</span>
                            {d.few && <Badge tone="warn" title={`${minSize} 枚未満。この振り分け先があるため k 近傍法になっている`}>{minSize} 枚未満</Badge>}
                          </li>
                        ))}
                      </ul>
                    )}
                  </td>
                </tr>
              )}
            </Fragment>
          );
        })}
      </tbody>
    </table>
  );
}
