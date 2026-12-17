import { useState } from 'react';
import type { TrainMetrics } from '../../api/types';
import { CvResultsPanel } from './CvResults';

/** 混同行列のヒートマップ。行＝正解、列＝予測。行ごとに正規化して濃さを決める。 */
export function ConfusionMatrix({ confusion, version }: { confusion: TrainMetrics['stage1']['confusion']; version?: number }) {
  const { labels, matrix } = confusion;
  const [cell, setCell] = useState<{ i: number; j: number } | null>(null);
  const selectable = version !== undefined;
  const cur = cell && cell.i < labels.length && cell.j < labels.length ? cell : null;
  return (
    <>
    <div className="overflow-auto">
      <table className="border-separate border-spacing-0.5 text-xs tnum" aria-label="混同行列（行：正解、列：予測）">
        <thead>
          <tr>
            <th className="p-1 text-left text-muted">正解＼予測</th>
            {labels.map((l) => (
              <th key={l} className="max-w-20 truncate p-1 text-muted" title={l}>
                {l}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {matrix.map((row, i) => {
            const sum = row.reduce((a, b) => a + b, 0) || 1;
            return (
              <tr key={labels[i]}>
                <th className="max-w-28 truncate p-1 text-left font-medium" title={labels[i]}>
                  {labels[i]}
                </th>
                {row.map((v, j) => {
                  const r = v / sum;
                  const diag = i === j;
                  const strong = diag ? r >= 0.6 : r >= 0.25;
                  const bg = v === 0 ? 'var(--surface-2)' : diag ? `color-mix(in srgb, var(--accent) ${Math.round(Math.max(r, 0.08) * 100)}%, var(--surface))` : `color-mix(in srgb, var(--danger) ${Math.round(Math.min(1, r * 3) * 100)}%, var(--surface))`;
                  return (
                    <td
                      key={j}
                      title={`正解 ${labels[i]} → 予測 ${labels[j]}：${v} 件（${(r * 100).toFixed(0)}%）`}
                      className="h-8 min-w-10 rounded text-center"
                      style={{ background: bg, color: strong ? (diag ? 'var(--accent-fg)' : 'var(--bg)') : 'var(--fg)' }}
                    >
                      {selectable && v > 0 ? (
                        <button
                          type="button"
                          aria-label={`正解 ${labels[i]}・予測 ${labels[j]} の画像を見る（${v} 件）`}
                          aria-pressed={cur?.i === i && cur?.j === j}
                          onClick={() => setCell(cur?.i === i && cur?.j === j ? null : { i, j })}
                          className={`h-full w-full rounded ${cur?.i === i && cur?.j === j ? 'outline outline-2 outline-offset-1 outline-[var(--fg)]' : 'hover:outline hover:outline-1 hover:outline-[var(--fg)]'}`}
                        >
                          {v}
                        </button>
                      ) : (
                        v
                      )}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
    {selectable && cur && <CvResultsPanel version={version} truth={labels[cur.i] as string} predicted={labels[cur.j] as string} onClose={() => setCell(null)} />}
    </>
  );
}
