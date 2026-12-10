import { expect, test } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

const scratch = process.env.E2E_SCRATCH as string;
const api = process.env.E2E_API as string;

test('バックエンド再起動後も設定が保たれ、dist を「/」で配信する', async ({ page, request }) => {
  const s = (await (await request.get(`${api}/api/settings`)).json()).settings;
  expect(s.ui.theme).toBe('dark');
  expect(s.training.excluded).toEqual(['乗り物/貨物']);
  expect(s.paths.unknown_dest).toBe(join(scratch, 'unknown'));
  const toml = readFileSync(join(scratch, 'config.toml'), 'utf-8');
  expect(toml).toContain('dark');
  expect(toml).toContain('乗り物/貨物');

  await page.goto('/'); // バックエンドが dist を配信
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(page.getByRole('checkbox', { name: '乗り物/貨物 を学習に使う' })).not.toBeChecked();
  await expect(page.getByRole('checkbox', { name: '動物 を学習に使う' })).toBeChecked();
  await page.getByRole('link', { name: '設定' }).click();
  await expect(page.getByLabel('該当なし保存先', { exact: true })).toHaveValue(join(scratch, 'unknown'));
  await page.getByRole('link', { name: '受信箱・選別' }).click();
  await expect(page.getByRole('tablist', { name: '状態' })).toBeVisible();
});
