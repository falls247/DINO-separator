import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { TileDescription, tileLabel, TileToggle } from './TileToggle';

const settings = (tiles: boolean) => ({
  settings: { classifier: { top_k: 3, head: 'mlp', train_with_tiles: tiles }, training: { excluded: [] } },
  config_path: 'config.toml',
  warnings: [],
  requires_reextract: false,
});

/** GET は現在の設定、PUT は送られた本文をそのまま返す。 */
function mockFetch(tiles: boolean) {
  const f = vi.fn(async (_url: unknown, init?: RequestInit) => {
    const body = init?.method === 'PUT' ? { ...settings(tiles), settings: JSON.parse(String(init.body)) as object } : settings(tiles);
    return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
  });
  vi.stubGlobal('fetch', f);
  return f;
}
const renderIt = (disabled: boolean) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <TileToggle disabled={disabled} />
      <TileDescription />
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe('タイルも学習に使う', () => {
  it('設定の値を表示し、変えると classifier.train_with_tiles を保存する', async () => {
    const f = mockFetch(false);
    renderIt(false);
    const box = screen.getByRole('checkbox', { name: 'タイルも学習に使う' }) as HTMLInputElement;
    await waitFor(() => expect(box.disabled).toBe(false));
    expect(box.checked).toBe(false);
    expect(screen.getByText(/学習の行数が約7倍になり、学習時間が延びる/)).toBeTruthy(); // 説明は常に出す
    fireEvent.click(box);
    await waitFor(() => expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === 'PUT')).toBe(true));
    const put = f.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === 'PUT');
    const sent = JSON.parse(String((put?.[1] as RequestInit).body)) as { classifier: Record<string, unknown> };
    expect(sent.classifier).toEqual({ top_k: 3, head: 'mlp', train_with_tiles: true }); // 他の設定値は保ったまま送る
    await waitFor(() => expect(box.checked).toBe(true));
  });

  it('学習中は変えられない', async () => {
    const f = mockFetch(true);
    renderIt(true);
    const box = screen.getByRole('checkbox', { name: 'タイルも学習に使う' }) as HTMLInputElement;
    await waitFor(() => expect(f).toHaveBeenCalled());
    await waitFor(() => expect(box.checked).toBe(true));
    expect(box.disabled).toBe(true);
  });

  it('版の表示はあり・なしを分け、記録のない古い版は出さない', () => {
    expect(tileLabel(true)).toBe('タイル：あり');
    expect(tileLabel(false)).toBe('タイル：なし');
    expect(tileLabel(null)).toBeNull();
    expect(tileLabel(undefined)).toBeNull();
  });
});
