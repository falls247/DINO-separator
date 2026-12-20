import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ALL_HEADS, HEAD_LABEL, HeadDescription, headLabel, HeadSelect, patchLabel } from './HeadSelect';

const settings = (classifier: Record<string, unknown>) => ({
  settings: { classifier: { top_k: 3, patch_grid: 16, ...classifier }, training: { excluded: [] } },
  config_path: 'config.toml',
  warnings: [],
  requires_reextract: false,
});

const heads = (unavailable: Record<string, string> = {}) => ({
  heads: ALL_HEADS.map((head) => ({ head, available: !(head in unavailable), reason: unavailable[head] ?? null })),
  torch_available: true,
  gpu_available: false,
  patch_channels: 1024,
  free_bytes: 50 * 1024 ** 3,
});

/** URL ごとに応答する。設定の GET は現在の値、PUT は送られた本文をそのまま返す。 */
function mockFetch(classifier: Record<string, unknown>, unavailable: Record<string, string> = {}) {
  const f = vi.fn(async (url: unknown, init?: RequestInit) => {
    const u = String(url);
    let body: unknown;
    if (u.endsWith('/api/train/heads')) body = heads(unavailable);
    else if (u.endsWith('/api/train/summary')) body = { n_targets: 2, n_destinations: 2, n_images: 10000, n_new_since_last: 0, n_uncached: 0, warnings: [] };
    else body = init?.method === 'PUT' ? { ...settings(classifier), settings: JSON.parse(String(init.body)) as object } : settings(classifier);
    return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
  });
  vi.stubGlobal('fetch', f);
  return f;
}
const renderIt = (disabled: boolean) =>
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <HeadSelect disabled={disabled} />
      <HeadDescription disabled={disabled} />
    </QueryClientProvider>,
  );
const sentClassifier = (f: ReturnType<typeof mockFetch>) => {
  const put = f.mock.calls.filter((c) => (c[1] as RequestInit | undefined)?.method === 'PUT').at(-1);
  return (JSON.parse(String((put?.[1] as RequestInit).body)) as { classifier: Record<string, unknown> }).classifier;
};

afterEach(() => vi.unstubAllGlobals());

describe('学習方法の選択欄', () => {
  it('設定の値を表示し、選ぶと classifier.head を保存する。すべての方法の説明を常に出す', async () => {
    const f = mockFetch({ head: 'mlp' });
    renderIt(false);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(select.disabled).toBe(false));
    expect(select.value).toBe('mlp');
    // 選択肢は方式の中身で呼ぶ（「比較実験」などの仮の名前や、説明のない略称を使わない）
    const texts = Array.from(select.options).map((o) => o.text);
    expect(texts).toEqual(ALL_HEADS.map((h) => HEAD_LABEL[h]));
    expect(texts.some((t) => /比較実験|MLP|Transformer|Attention/.test(t))).toBe(false);
    expect(Array.from(select.querySelectorAll('optgroup')).map((g) => g.label)).toHaveLength(3);
    expect(screen.getByText(/1つのニューラルネットで一度に見分ける/)).toBeTruthy();
    expect(screen.getByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeTruthy();
    expect(screen.getByText(/8 個の「注目」で選び出して判定する/)).toBeTruthy();
    expect(screen.getByText('一括判定（ニューラルネット）（選択中）')).toBeTruthy();
    expect(screen.getByText(/この環境では GPU を使えない/)).toBeTruthy();
    fireEvent.change(select, { target: { value: 'logreg' } });
    await waitFor(() => expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === 'PUT')).toBe(true));
    expect(sentClassifier(f)).toEqual({ top_k: 3, patch_grid: 16, head: 'logreg' }); // 他の設定値は保ったまま送る
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(screen.getByText('2段階判定（ロジスティック回帰）（選択中）')).toBeTruthy();
  });

  it('パッチを使う方法では、パッチ格子の選択欄と容量の目安を出し、選ぶと classifier.patch_grid を保存する', async () => {
    const f = mockFetch({ head: 'patch_xattn' });
    renderIt(false);
    const grid = (await screen.findByRole('combobox', { name: 'パッチ格子' })) as HTMLSelectElement;
    await waitFor(() => expect(grid.disabled).toBe(false));
    expect(Array.from(grid.options).map((o) => o.text)).toEqual(['8×8（1 枚あたり最大 約 128 KiB）', '16×16（1 枚あたり最大 約 512 KiB）']);
    // 16×16×1024×2 バイト × 1 万枚。空き容量も並べて出す
    await waitFor(() => expect(screen.getByText(/この正解フォルダでは約 4\.9 GiB 必要（データフォルダの空き：50\.0 GiB）/)).toBeTruthy());
    expect(screen.getAllByText(/学習と分類に torch が必要/).length).toBeGreaterThan(0);
    fireEvent.change(grid, { target: { value: '8' } });
    await waitFor(() => expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === 'PUT')).toBe(true));
    expect(sentClassifier(f)).toEqual({ top_k: 3, patch_grid: 8, head: 'patch_xattn' });
  });

  it('既定の方法ではパッチ格子の欄を出さない', async () => {
    mockFetch({ head: 'mlp' });
    renderIt(false);
    await screen.findByText('一括判定（ニューラルネット）（選択中）');
    expect(screen.queryByRole('combobox', { name: 'パッチ格子' })).toBeNull();
  });

  it('選択中の方法を学習できない理由を出す', async () => {
    mockFetch({ head: 'view_mean', train_with_tiles: false }, { view_mean: 'タイルが必要' });
    renderIt(false);
    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText(/選択中の学習方法では学習を始められない：タイルが必要/)).toBeTruthy();
  });

  it('学習中は変えられない', async () => {
    const f = mockFetch({ head: 'logreg' });
    renderIt(true);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(f).toHaveBeenCalled());
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(select.disabled).toBe(true);
  });

  it('版の学習方法の表示名。学習方法を記録していない古い版は2段階判定と表示する', () => {
    expect(headLabel(null)).toBe('2段階判定（ロジスティック回帰）');
    expect(headLabel(undefined)).toBe('2段階判定（ロジスティック回帰）');
    expect(headLabel('mlp')).toBe('一括判定（ニューラルネット）');
    expect(headLabel('view_attn')).toBe('全体とタイルに重みを付けて判定');
    expect(headLabel('patch_xattn')).toBe('画像の細部（パッチ）から注目する所を選んで判定');
    expect(patchLabel(16)).toBe('パッチ格子：16×16');
    expect(patchLabel(null)).toBeNull();
  });
});
