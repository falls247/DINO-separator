import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HeadDescription, headLabel, HeadSelect } from './HeadSelect';

const settings = (head: string) => ({
  settings: { classifier: { top_k: 3, head }, training: { excluded: [] } },
  config_path: 'config.toml',
  warnings: [],
  requires_reextract: false,
});

/** GET は現在の設定、PUT は送られた本文をそのまま返す。 */
function mockFetch(head: string) {
  const f = vi.fn(async (_url: unknown, init?: RequestInit) => {
    const body = init?.method === 'PUT' ? { ...settings(head), settings: JSON.parse(String(init.body)) as object } : settings(head);
    return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
  });
  vi.stubGlobal('fetch', f);
  return f;
}
const renderIt = (disabled: boolean) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <HeadSelect disabled={disabled} />
      <HeadDescription />
    </QueryClientProvider>,
  );

afterEach(() => vi.unstubAllGlobals());

describe('学習方法の選択欄', () => {
  it('設定の値を表示し、選ぶと classifier.head を保存する', async () => {
    const f = mockFetch('mlp');
    renderIt(false);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(select.disabled).toBe(false));
    expect(select.value).toBe('mlp');
    // 選択肢は方式の中身で呼び、どちらを選んでいても両方の説明を出す（選び直さずに違いを読める）
    expect(Array.from(select.options).map((o) => o.text)).toEqual(['一括判定（ニューラルネット）', '2段階判定（ロジスティック回帰）']);
    expect(screen.getByText(/1つのニューラルネットで一度に見分ける/)).toBeTruthy();
    expect(screen.getByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeTruthy();
    expect(screen.getByText('一括判定（ニューラルネット）（選択中）')).toBeTruthy();
    fireEvent.change(select, { target: { value: 'logreg' } });
    await waitFor(() => expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === 'PUT')).toBe(true));
    const put = f.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === 'PUT');
    const sent = JSON.parse(String((put?.[1] as RequestInit).body)) as { classifier: { head: string; top_k: number } };
    expect(sent.classifier).toEqual({ top_k: 3, head: 'logreg' }); // 他の設定値は保ったまま送る
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(screen.getByText('2段階判定（ロジスティック回帰）（選択中）')).toBeTruthy();
    expect(screen.getByText(/1つのニューラルネットで一度に見分ける/)).toBeTruthy();
  });

  it('学習中は変えられない', async () => {
    const f = mockFetch('logreg');
    renderIt(true);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(f).toHaveBeenCalled());
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(select.disabled).toBe(true);
  });

  it('学習方法を記録していない古い版は2段階判定と表示する', () => {
    expect(headLabel(null)).toBe('2段階判定（ロジスティック回帰）');
    expect(headLabel(undefined)).toBe('2段階判定（ロジスティック回帰）');
    expect(headLabel('mlp')).toBe('一括判定（ニューラルネット）');
    expect(headLabel('view_attn')).toBe('比較実験：全体とタイルを重み付けして判定');
    expect(headLabel('patch_xattn')).toBe('比較実験：画像の細部（小区画）から注目する所を選んで判定');
  });
});
