import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { holdRate } from './holdRate';
import { ThresholdChart } from './ThresholdChart';

describe('ThresholdChart', () => {
  const v = [0.1, 0.2, 0.4, 0.6, 0.8, 0.9];
  it('代替テキストと縦線位置が保留率と一致し、しきい値で追従する', () => {
    const { rerender } = render(<ThresholdChart label="τ1" values={v} threshold={0.5} auto={0.15} />);
    expect(screen.getByRole('img').getAttribute('aria-label')).toContain('6 件中 3 件（50.0%）');
    expect(screen.getByTestId('threshold-line').getAttribute('x1')).toBe('160');
    expect(screen.getByTestId('auto-marker')).toBeTruthy();
    rerender(<ThresholdChart label="τ1" values={v} threshold={0.25} />);
    expect(screen.getByTestId('chart-caption').textContent).toContain('保留 2 / 6 件');
    expect(holdRate(v, v.map(() => 1), 0.25, 0)).toBeCloseTo(2 / 6);
    expect(screen.queryByTestId('auto-marker')).toBeNull();
  });
});
