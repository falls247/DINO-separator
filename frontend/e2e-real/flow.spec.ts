import { expect, test, type Page } from '@playwright/test';
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';

const scratch = process.env.E2E_SCRATCH as string;
const api = process.env.E2E_API as string;
const nav = (page: Page) => page.getByRole('navigation', { name: 'メイン' });

async function tabCount(page: Page, label: string): Promise<number> {
  const t = await page.getByRole('tab', { name: new RegExp(`^${label}`) }).innerText();
  return Number(t.replace(/\D/g, ''));
}

/** 3 つのタブから、ファイル名を含む項目を探して開く。 */
async function findItem(page: Page, name: string) {
  for (let round = 0; round < 10; round++) {
    for (const tab of ['要確認', '保留', '未分類']) {
      await page.getByRole('tab', { name: new RegExp(`^${tab}`) }).click();
      await page.waitForTimeout(400);
      const el = page.locator('[data-item-id]', { hasText: name });
      if ((await el.count()) > 0) return { el, tab };
    }
    await page.waitForTimeout(500);
  }
  throw new Error(`見つからない: ${name}`);
}

test('実バックエンド：除外設定 → 学習 → アップロード → 分類 → 保存 → 取り消し（該当なし・配色を含む）', async ({ page, request }) => {
  // 設定：正解ルート・temp・該当なし保存先をバックエンドへ設定する
  const cur = await (await request.get(`${api}/api/settings`)).json();
  const body = cur.settings;
  body.paths.library_root = join(scratch, 'library');
  body.paths.temp_dir = join(scratch, 'temp');
  body.paths.unknown_dest = join(scratch, 'unknown');
  const put = await request.put(`${api}/api/settings`, { data: body });
  expect(put.ok()).toBeTruthy();

  // 1. 除外設定（サブフォルダ単位）
  await page.goto('/library');
  const sub = page.getByRole('checkbox', { name: '乗り物/貨物 を学習に使う' });
  await expect(sub).toBeChecked();
  await sub.uncheck();
  await expect(page.getByRole('checkbox', { name: '乗り物 を学習に使う' })).toHaveJSProperty('indeterminate', true);
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await expect(page.getByText('除外設定を保存した')).toBeVisible();
  await expect(page.getByText('未保存の変更あり')).toBeHidden();

  // 2. 学習
  await nav(page).getByRole('link', { name: '学習' }).click();
  await page.getByRole('button', { name: '学習を開始' }).click();
  await expect(page.getByText(/完了：版 \d+ を使用中にした/)).toBeVisible();
  await expect(page.getByText(/評価結果（版 \d+）/)).toBeVisible();

  // 3. アップロードと temp の再読み込み
  await nav(page).getByRole('link', { name: '受信箱・選別' }).click();
  await page.getByRole('button', { name: 'temp フォルダを再読み込み' }).click();
  const files = ['up_red', 'up_green', 'up_purple'].map((n) => join(scratch, 'upload', `${n}.png`));
  await page.getByTestId('upload-input').setInputFiles(files);
  await expect(page.getByText('3 件をアップロードした')).toBeVisible();
  await findItem(page, 'up_red.png');
  await findItem(page, 'pre_red.png');

  // 4. 分類
  await page.getByRole('button', { name: /^分類を実行/ }).click();
  await expect(page.getByText(/件を分類した/)).toBeVisible();
  await expect.poll(() => tabCount(page, '未分類')).toBe(0);

  // 5. 保存（Enter）→ 取り消し（Ctrl+Z）
  const { el, tab } = await findItem(page, 'up_red.png');
  const before = await tabCount(page, tab);
  await el.first().click();
  await expect(page.getByRole('listbox', { name: '画像の一覧' })).toBeVisible();
  await page.keyboard.press('Enter');
  await expect(page.getByText(/を保存した/).first()).toBeVisible();
  await expect.poll(() => tabCount(page, tab)).toBe(before - 1);
  expect(existsSync(join(scratch, 'temp', 'up_red.png'))).toBeFalsy();
  const savedIn = ['動物', '風景', '乗り物/旅客'].some((d) => existsSync(join(scratch, 'library', d, 'up_red.png')));
  expect(savedIn).toBeTruthy();
  await page.keyboard.press('Control+z');
  await expect(page.getByText('1 件の保存を取り消した')).toBeVisible();
  await expect.poll(() => tabCount(page, tab)).toBe(before);
  expect(existsSync(join(scratch, 'temp', 'up_red.png'))).toBeTruthy();

  // 6. 該当なしフォルダへ保存 → 取り消し
  const purple = await findItem(page, 'up_purple.png');
  await purple.el.first().click();
  await page.keyboard.press('u');
  await expect(page.getByText(/該当なしフォルダへ保存した/)).toBeVisible();
  await expect.poll(() => readdirSync(join(scratch, 'unknown'))).toContain('up_purple.png');
  await page.keyboard.press('Control+z');
  await expect(page.getByText('1 件の保存を取り消した')).toBeVisible();
  await expect.poll(() => readdirSync(join(scratch, 'unknown'))).not.toContain('up_purple.png');

  // 7. 履歴
  await nav(page).getByRole('link', { name: '履歴' }).click();
  await expect(page.getByText('取り消し済み').first()).toBeVisible();

  // 8. 配色（再起動後の確認は persist.spec.ts）
  await page.getByRole('radio', { name: 'ダーク' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect.poll(async () => (await (await request.get(`${api}/api/settings`)).json()).settings.ui.theme).toBe('dark');
});
