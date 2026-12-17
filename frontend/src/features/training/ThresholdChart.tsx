import { useMemo } from 'react';
import { histogram } from './histogram';

const W = 320;
const H = 90;
const PAD_B = 14; // 目盛り用
const PLOT_H = H - PAD_B;

/**
 * スコア分布のヒストグラム（SVG）。しきい値より左（保留になる側）を警告色で塗り、縦線で現在値を示す。
 * 自動値の位置には破線の目印を出す。色はテーマのトークンのみ。
 */
export function ThresholdChart({ label, values, threshold, auto }: { label: string; values: readonly number[]; threshold: number; auto?: number | null }) {
  const h = useMemo(() => histogram(values, threshold), [values, threshold]);
  const max = Math.max(1, ...h.bins.map((b) => b.held + b.kept));
  const x = (v: number) => Math.min(1, Math.max(0, v)) * W;
  const pct = h.total === 0 ? 0 : (h.heldCount / h.total) * 100;
  const alt = h.total === 0 ? `${label} の分布: データなし` : `${label} の分布: しきい値 ${threshold.toFixed(2)} 未満で保留になるのは ${h.total} 件中 ${h.heldCount} 件（${pct.toFixed(1)}%）`;
  const bw = W / h.bins.length;
  return (
    <figure className="m-0">
      <svg role="img" aria-label={alt} viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" data-testid="threshold-chart">
        <title>{alt}</title>
        <rect x={0} y={0} width={W} height={PLOT_H} fill="var(--surface)" stroke="var(--border)" />
        {h.bins.map((b, i) => {
          const hh = (b.held / max) * (PLOT_H - 2);
          const kh = (b.kept / max) * (PLOT_H - 2);
          return (
            <g key={i}>
              {b.kept > 0 && <rect x={i * bw + 0.5} y={PLOT_H - kh} width={bw - 1} height={kh} fill="var(--accent)" opacity={0.7} />}
              {b.held > 0 && <rect x={i * bw + 0.5} y={PLOT_H - kh - hh} width={bw - 1} height={hh} fill="var(--warn)" />}
            </g>
          );
        })}
        {auto != null && (
          <g>
            <line x1={x(auto)} x2={x(auto)} y1={0} y2={PLOT_H} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="3 3" />
            <path d={`M${x(auto) - 4},${PLOT_H + 1} L${x(auto) + 4},${PLOT_H + 1} L${x(auto)},${PLOT_H + 7} Z`} fill="var(--muted)" data-testid="auto-marker" />
          </g>
        )}
        <line x1={x(threshold)} x2={x(threshold)} y1={0} y2={PLOT_H} stroke="var(--fg)" strokeWidth={2} data-testid="threshold-line" />
        {[0, 0.5, 1].map((t) => (
          <text key={t} x={x(t)} y={H - 1} fontSize={9} fill="var(--muted)" textAnchor={t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}>
            {t}
          </text>
        ))}
      </svg>
      <figcaption className="mt-0.5 text-[11px] text-muted tnum" data-testid="chart-caption">
        {h.total === 0 ? 'データなし' : `保留 ${h.heldCount} / ${h.total} 件（${pct.toFixed(1)}%）`}
        <span className="ml-2">
          <span style={{ color: 'var(--warn)' }}>■</span> 保留側 <span style={{ color: 'var(--accent)' }}>■</span> 通過 ┆ 破線 = 自動値
        </span>
      </figcaption>
    </figure>
  );
}
