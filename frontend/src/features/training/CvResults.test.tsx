import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ConfusionMatrix } from './Confusion';

const confusion = { labels: ['A', 'B'], matrix: [[8, 2], [0, 10]] };
const page = (over: object) => ({ version: 3, available: true, total: 1, page: 1, page_size: 50, items: [], ...over });
const item = { sha256: 'a'.repeat(64), path: 'A/x.jpg', truth_target: 'A', truth_dest: 'A', predicted_target: 'B', candidates: [{ path: 'B', target: 'B', score: 0.9 }], max_prob: 0.9, max_sim: 0.8 };

function mockFetch(body: object) {
  const f = vi.fn(async () => new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }));
  vi.stubGlobal('fetch', f);
  return f;
}
const renderIt = () =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <ConfusionMatrix confusion={confusion} version={3} />
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe('混同行列のセル選択', () => {
  it('セルを選ぶと該当画像（パスと候補）を出し、閉じられる', async () => {
    const f = mockFetch(page({ items: [item] }));
    renderIt();
    fireEvent.click(screen.getByRole('button', { name: /正解 A・予測 B/ }));
    expect(await screen.findByText('A/x.jpg')).toBeTruthy();
    const url = String((f.mock.calls[0] as unknown[])[0]);
    expect(url).toContain('/api/models/3/cv-results');
    expect(url).toContain('truth=A');
    expect(url).toContain('predicted=B');
    fireEvent.click(screen.getByRole('button', { name: '閉じる' }));
    await waitFor(() => expect(screen.queryByText('A/x.jpg')).toBeNull());
  });

  it('古い版（結果なし）では案内を出す', async () => {
    mockFetch(page({ available: false, total: 0 }));
    renderIt();
    fireEvent.click(screen.getByRole('button', { name: /正解 A・予測 A/ }));
    expect(await screen.findByText(/この版には画像ごとの結果がない/)).toBeTruthy();
  });

  it('画像が読めなければ「見つからない」を出す', async () => {
    mockFetch(page({ items: [item] }));
    renderIt();
    fireEvent.click(screen.getByRole('button', { name: /正解 A・予測 B/ }));
    fireEvent.error(await screen.findByRole('img'));
    expect(await screen.findByText('見つからない')).toBeTruthy();
  });

  it('0 件のセルは選べない', () => {
    renderIt();
    expect(screen.queryByRole('button', { name: /正解 B・予測 A/ })).toBeNull();
  });
});
