import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { HistoryPruneToggle } from './HistoryPruneToggle';

const response = { settings: { training: { excluded: ['a'] } }, config_path: 'config.toml', warnings: [], requires_reextract: false };

afterEach(() => vi.unstubAllGlobals());

describe('履歴の自動削除', () => {
  it('既定はオフで、オンにすると training.auto_prune_history を保存する', async () => {
    const f = vi.fn(async (_url: unknown, init?: RequestInit) => {
      const body = init?.method === 'PUT' ? { ...response, settings: JSON.parse(String(init.body)) as object } : response;
      return new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } });
    });
    vi.stubGlobal('fetch', f);
    render(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <HistoryPruneToggle />
      </QueryClientProvider>,
    );
    const box = screen.getByRole('checkbox', { name: '履歴の自動削除' }) as HTMLInputElement;
    await waitFor(() => expect(box.disabled).toBe(false));
    expect(box.checked).toBe(false);
    fireEvent.click(box);
    await waitFor(() => expect(box.checked).toBe(true));
    const put = f.mock.calls.find((c) => (c[1] as RequestInit | undefined)?.method === 'PUT');
    const sent = JSON.parse(String((put?.[1] as RequestInit).body)) as { training: unknown };
    expect(sent.training).toEqual({ excluded: ['a'], auto_prune_history: true });
  });
});
