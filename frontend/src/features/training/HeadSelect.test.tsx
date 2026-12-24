import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { ALL_HEADS, HEAD_GROUPS, HeadDescription, headLabel, headOptionLabel, HeadSelect, patchLabel } from './HeadSelect';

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
  it('設定の値を表示し、選ぶと classifier.head を保存する。説明は既定で選択中の方法だけ出し、選び直すと切り替わる', async () => {
    const f = mockFetch({ head: 'mlp' });
    renderIt(false);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(select.disabled).toBe(false));
    expect(select.value).toBe('mlp');
    // 選択肢はモデルの方式名を先頭に出す（「比較実験」などの仮の名前を使わない）。分類にも torch が要る方法はそのことを付ける
    const texts = Array.from(select.options).map((o) => o.text);
    expect(texts).toEqual(ALL_HEADS.map(headOptionLabel));
    expect(texts.some((t) => /比較実験/.test(t))).toBe(false);
    expect(texts).toEqual([
      'MLP（既定）',
      'ロジスティック回帰（2段階）',
      '平均プーリング＋線形',
      'Attention MIL（ゲート付き）',
      'Transformer（Multi-View、2層）・分類にも torch',
      'Transformer（Multi-View＋タイル座標、2層）・分類にも torch',
      'パッチ平均＋線形・分類にも torch',
      'Cross-Attention Transformer（1層）・分類にも torch',
      'Cross-Attention Transformer（2層）・分類にも torch',
      '階層型 Transformer（実験・4トークン）・分類にも torch',
      '階層型 Transformer（実験・1トークン）・分類にも torch',
      '階層型 Attention 平均（実験）・分類にも torch',
    ]);
    // まとまりの見出しは入力の単位で分ける
    expect(Array.from(select.querySelectorAll('optgroup')).map((g) => g.label)).toEqual(HEAD_GROUPS.map((g) => g.label));
    expect(HEAD_GROUPS.map((g) => g.label.split('（')[0])).toEqual(['入力：全体画像の特徴', '入力：全体画像＋タイル', '入力：パッチ', '入力：全体画像＋タイルのパッチ']);
    // 方式名だけで分からないので、選択中の方法の要約と説明を名前の下に出す。ほかの方法の説明は既定では出さない
    expect(screen.getByText(/すべての振り分け先を一度に判定。.*1つのニューラルネット（MLP：多層パーセプトロン/)).toBeTruthy();
    expect(screen.getByText('MLP（既定）（選択中）')).toBeTruthy();
    expect(screen.queryByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeNull();
    expect(screen.queryByText(/全体とタイルを見比べて判定。/)).toBeNull();
    expect((screen.getByRole('checkbox', { name: /説明文表示/ }) as HTMLInputElement).checked).toBe(false);
    expect(screen.getByText(/この環境では GPU を使えない/)).toBeTruthy();
    fireEvent.change(select, { target: { value: 'logreg' } });
    await waitFor(() => expect(f.mock.calls.some((c) => (c[1] as RequestInit | undefined)?.method === 'PUT')).toBe(true));
    expect(sentClassifier(f)).toEqual({ top_k: 3, patch_grid: 16, head: 'logreg' }); // 他の設定値は保ったまま送る
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(screen.getByText('ロジスティック回帰（2段階）（選択中）')).toBeTruthy();
    expect(screen.getByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeTruthy();
    expect(screen.queryByText(/1つのニューラルネット（MLP：多層パーセプトロン/)).toBeNull();
  });

  it('「説明文表示」をオンにすると、すべての方法の説明と、選択中でない方法を使えない理由を方法ごとに出す', async () => {
    mockFetch({ head: 'mlp' }, { view_mean: 'タイルが必要', view_attn: 'タイルが必要' });
    renderIt(false);
    await screen.findByText('MLP（既定）（選択中）');
    fireEvent.click(screen.getByRole('checkbox', { name: /説明文表示/ }));
    expect(screen.getByText(/すべての振り分け先を一度に判定。/)).toBeTruthy();
    expect(screen.getByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeTruthy();
    expect(screen.getByText(/全体とタイルを見比べて判定。/)).toBeTruthy();
    expect(screen.getByText(/8 個の「注目」で選び出して判定する/)).toBeTruthy();
    expect(screen.getAllByText(/（今は使えない：タイルが必要）/)).toHaveLength(2);
    expect(screen.queryByRole('list', { name: '今は使えない学習方法' })).toBeNull(); // 方法ごとに出すので、まとめの行は出さない
    expect(screen.getByText(/この環境では GPU を使えない/)).toBeTruthy();
    fireEvent.click(screen.getByRole('checkbox', { name: /説明文表示/ }));
    expect(screen.queryByText(/まず分類対象（最上位のフォルダ）を見分け/)).toBeNull();
  });

  it('既定の表示でも、選択中でない方法を今は使えない理由を、理由ごとにまとめて出す', async () => {
    mockFetch({ head: 'mlp' }, { view_mean: 'タイルが必要', view_attn: 'タイルが必要', patch_mean: 'パッチが必要' });
    renderIt(false);
    const list = await screen.findByRole('list', { name: '今は使えない学習方法' });
    expect(Array.from(list.querySelectorAll('li')).map((li) => li.textContent)).toEqual([
      '今は使えない：平均プーリング＋線形、Attention MIL（ゲート付き）（タイルが必要）',
      '今は使えない：パッチ平均＋線形（パッチが必要）',
    ]);
    expect(screen.getByText(/この環境では GPU を使えない/)).toBeTruthy();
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

  it('階層型ヘッドでは 9 ビュー分の容量目安を出し、タイルが必須であることを示す', async () => {
    mockFetch({ head: 'hierarchical', train_with_tiles: true });
    renderIt(false);
    const grid = (await screen.findByRole('combobox', { name: 'パッチ格子' })) as HTMLSelectElement;
    await waitFor(() => expect(grid.disabled).toBe(false));
    expect(Array.from(grid.options).map((o) => o.text)).toEqual([
      '8×8（1 枚あたり最大 約 1.1 MiB）',
      '16×16（1 枚あたり最大 約 4.5 MiB）',
    ]);
    await waitFor(() => expect(screen.getByText(/この正解フォルダでは約 43\.9 GiB 必要（データフォルダの空き：50\.0 GiB）/)).toBeTruthy());
    expect(screen.getByText(/「タイルも学習に使う」をオンにする/)).toBeTruthy();
    expect(screen.queryByText(/「タイルも学習に使う」をオフにする/)).toBeNull();
    expect(headLabel('hierarchical')).toBe('階層型 Transformer（実験・4トークン）');
  });

  it('既定の方法ではパッチ格子の欄を出さない', async () => {
    mockFetch({ head: 'mlp' });
    renderIt(false);
    await screen.findByText('MLP（既定）（選択中）');
    expect(screen.queryByRole('combobox', { name: 'パッチ格子' })).toBeNull();
  });

  it('選択中の方法を学習できない理由を出す', async () => {
    mockFetch({ head: 'view_mean', train_with_tiles: false }, { view_mean: 'タイルが必要' });
    renderIt(false);
    const alert = await screen.findByRole('alert');
    expect(within(alert).getByText(/選択中の学習方法では学習を始められない：タイルが必要/)).toBeTruthy();
    // 選択中の方法の理由は警告に出すので、まとめの行には重ねて出さない
    expect(screen.queryByRole('list', { name: '今は使えない学習方法' })).toBeNull();
  });

  it('学習中は変えられない', async () => {
    const f = mockFetch({ head: 'logreg' });
    renderIt(true);
    const select = screen.getByRole('combobox', { name: '学習方法' }) as HTMLSelectElement;
    await waitFor(() => expect(f).toHaveBeenCalled());
    await waitFor(() => expect(select.value).toBe('logreg'));
    expect(select.disabled).toBe(true);
  });

  it('版の学習方法の表示名。学習方法を記録していない古い版はロジスティック回帰と表示する。torch の注記は付けない', () => {
    expect(headLabel(null)).toBe('ロジスティック回帰（2段階）');
    expect(headLabel(undefined)).toBe('ロジスティック回帰（2段階）');
    expect(headLabel('mlp')).toBe('MLP（既定）');
    expect(headLabel('view_attn')).toBe('Attention MIL（ゲート付き）');
    expect(headLabel('patch_xattn')).toBe('Cross-Attention Transformer（1層）');
    expect(patchLabel(16)).toBe('パッチ格子：16×16');
    expect(patchLabel(null)).toBeNull();
  });
});
