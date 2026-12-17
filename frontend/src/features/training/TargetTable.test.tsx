import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import type { ModelDetail } from '../../api/types';
import { TargetTable } from './TargetTable';
import { buildTargetRows, sortRows } from './targetRows';

const metrics = {
  stage1: {
    per_target: [
      { target: 'A', precision: 0.9, recall: 0.8, support: 100 },
      { target: 'B', precision: 0.9, recall: 0.95, support: 30 },
      { target: 'C', precision: 0.9, recall: 0.7, support: 50 },
    ],
    confusion: { labels: [], matrix: [] },
  },
  stage2: [
    { target: 'A', method: 'logreg', n_classes: 2, accuracy: 0.9 },
    { target: 'B', method: 'knn', n_classes: 2, accuracy: 0.6 },
    { target: 'C', method: 'none', n_classes: 1, accuracy: null },
  ],
  class_counts: [
    { path: 'A/x', target: 'A', count: 60 },
    { path: 'A/y', target: 'A', count: 40 },
    { path: 'B/x', target: 'B', count: 27 },
    { path: 'B/y', target: 'B', count: 3 },
    { path: 'C/x', target: 'C', count: 50 },
  ],
} as unknown as ModelDetail['metrics'];

const order = () => screen.getAllByRole('row').map((r) => r.textContent?.[1]).filter((c) => c && 'ABC'.includes(c));

describe('第2段の表示', () => {
  it('方式・振り分け先数・正解率（null は —）を表示する', () => {
    render(<TargetTable metrics={metrics} minSize={5} />);
    const rowOf = (t: string) => within(screen.getByTestId(`s2acc-${t}`).closest('tr') as HTMLElement);
    expect(rowOf('A').getByText('ロジスティック回帰')).toBeInTheDocument();
    expect(rowOf('B').getByText('k 近傍法')).toHaveAttribute('title', expect.stringContaining('似ている学習画像5枚'));
    expect(rowOf('C').getByText('なし')).toBeInTheDocument();
    expect(screen.getByTestId('s2acc-A')).toHaveTextContent('90.0%');
    expect(screen.getByTestId('s2acc-C')).toHaveTextContent('—');
  });

  it('行を開くと枚数を表示し、min_class_size 未満に印を付ける', async () => {
    render(<TargetTable metrics={metrics} minSize={5} />);
    await userEvent.click(screen.getByRole('button', { name: 'B の振り分け先を開く' }));
    expect(within(screen.getByTestId('dest-B/y')).getByText('5 枚未満')).toBeInTheDocument();
    expect(within(screen.getByTestId('dest-B/x')).queryByText('5 枚未満')).toBeNull();
  });

  it('再現率で並び替えられ、null の正解率は末尾', async () => {
    render(<TargetTable metrics={metrics} minSize={5} />);
    await userEvent.click(screen.getByRole('button', { name: '再現率で並び替え' }));
    expect(order()).toEqual(['B', 'A', 'C']);
    await userEvent.click(screen.getByRole('button', { name: '第2段の正解率で並び替え' }));
    expect(order()).toEqual(['A', 'B', 'C']);
    await userEvent.click(screen.getByRole('button', { name: '第2段の正解率で並び替え' }));
    expect(order()).toEqual(['B', 'A', 'C']);
  });

  it('古い版（stage2・class_counts なし）でも表を作れる', () => {
    const old = { stage1: metrics.stage1 } as unknown as ModelDetail['metrics'];
    const rows = sortRows(buildTargetRows(old, 5), 'accuracy', true);
    expect(rows).toHaveLength(3);
    expect(rows[0]?.method).toBeNull();
    render(<TargetTable metrics={old} minSize={5} />);
    expect(screen.getByTestId('s2acc-A')).toHaveTextContent('—');
  });
});
