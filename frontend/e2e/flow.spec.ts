import { expect, test, type Page } from '@playwright/test';

// 1x1 の PNG（アップロード用）
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==', 'base64');

async function tabCount(page: Page, label: string): Promise<number> {
  const t = await page.getByRole('tab', { name: new RegExp(`^${label}`) }).innerText();
  return Number(t.replace(/\D/g, ''));
}

// モックの状態はページを読み込み直すと初期化されるため、画面遷移はナビのリンクで行う。
const nav = (page: Page) => page.getByRole('navigation', { name: 'メイン' });

test('除外設定 → 学習 → アップロード → 分類 → 保存 → 取り消し', async ({ page }) => {
  await page.goto('/?mock_speed=6&mock_inbox=30');

  // 1. 除外設定：サブフォルダ単位で外し、親が中間状態になる
  await nav(page).getByRole('link', { name: 'ライブラリ' }).click();
  const sub = page.getByRole('checkbox', { name: '分類対象A/サブZ を学習に使う' });
  await expect(sub).toBeChecked();
  const parent = page.getByRole('checkbox', { name: '分類対象A を学習に使う' });
  await sub.uncheck();
  await expect(parent).toHaveJSProperty('indeterminate', true);
  await expect(page.getByText('未保存の変更あり')).toBeVisible();
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await expect(page.getByText('除外設定を保存した')).toBeVisible();
  await expect(page.getByText('未保存の変更あり')).toBeHidden();
  await expect(sub).not.toBeChecked();

  // 2. 学習：SSE で進捗が進み、完了する
  await nav(page).getByRole('link', { name: '学習' }).click();
  await page.getByRole('button', { name: '学習を開始' }).click();
  await expect(page.getByRole('progressbar').first()).toBeVisible();
  await expect(page.getByText(/完了：版 4 を使用中にした/)).toBeVisible();
  await expect(page.getByText('評価結果（版 4）')).toBeVisible();

  // 3. アップロード（学習で既存の分類結果は古くなり、未分類へ戻っている）
  await nav(page).getByRole('link', { name: '受信箱・選別' }).click();
  await expect(page.getByRole('tab', { name: /^未分類/ })).toBeVisible();
  await expect.poll(() => tabCount(page, '未分類')).toBeGreaterThan(5);
  const before = await tabCount(page, '未分類');
  await page.getByTestId('upload-input').setInputFiles([
    { name: 'e2e_a.png', mimeType: 'image/png', buffer: PNG },
    { name: 'e2e_b.png', mimeType: 'image/png', buffer: PNG },
  ]);
  await expect(page.getByText('2 件をアップロードした')).toBeVisible();
  await expect.poll(() => tabCount(page, '未分類')).toBe(before + 2);
  await expect(page.locator('[data-item-id]', { hasText: 'e2e_a.png' })).toBeVisible();

  // 4. 分類
  await page.getByRole('button', { name: /^分類を実行/ }).click();
  await expect(page.getByText(/件を分類した/)).toBeVisible();
  await expect.poll(() => tabCount(page, '未分類')).toBe(0);
  await expect(page.getByRole('tab', { name: /^要確認/ })).toHaveAttribute('aria-selected', 'true');

  // 5. 保存（キーボード）→ 取り消し（Ctrl+Z）
  const predictedBefore = await tabCount(page, '要確認');
  expect(predictedBefore).toBeGreaterThan(2);
  await page.locator('[data-item-id]').first().click();
  await page.keyboard.press('Enter');
  await expect(page.getByText(/を保存した/).first()).toBeVisible();
  await expect.poll(() => tabCount(page, '要確認')).toBe(predictedBefore - 1);

  await page.keyboard.press('Control+z');
  await expect(page.getByText('1 件の保存を取り消した')).toBeVisible();
  await expect.poll(() => tabCount(page, '要確認')).toBe(predictedBefore);

  // 履歴にも取り消し済みで残る
  await nav(page).getByRole('link', { name: '履歴' }).click();
  await expect(page.getByText('取り消し済み').first()).toBeVisible();

  // 6. 学習後に版を切り替えると、学習の結果欄は現在使用中の版を表示する
  await nav(page).getByRole('link', { name: '学習' }).click();
  await page.getByRole('button', { name: '使用する', disabled: false }).first().click();
  await expect(page.getByTestId('last-job-train')).toContainText(/版 4 を作成した.*現在は版 \d+ を使用中/);
});

test('設定：モデルのフォルダを保存でき、不正なパスは入力欄の近くに出る', async ({ page }) => {
  await page.goto('/settings');
  const field = page.getByLabel('モデルのフォルダ');
  await field.fill('missing/model');
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByRole('button', { name: '保存する' }).click();
  await expect(page.getByTestId('settings-error')).toContainText('見つからない');
  await field.fill('models/dinov3');
  await page.getByRole('button', { name: '保存', exact: true }).click();
  await page.getByRole('button', { name: '保存する' }).click();
  await expect(page.getByText('設定を保存した')).toBeVisible();
  await expect(page.getByTestId('settings-error')).toBeHidden();
  await field.fill('');
  await expect(page.getByText('未保存の変更あり')).toBeVisible();
});

test('再読み込みのあいだに終わったジョブ：完了トーストは1回、結果と失敗一覧が画面に残る', async ({ page }) => {
  await page.goto('/training?mock_finished=1');

  // 未表示の終了ジョブは起動時にトーストで知らせ、サーバー側で表示済みになる
  await expect(page.getByText(/学習が終わっていた/)).toBeVisible();
  await expect(page.getByText(/分類が終わっていた/)).toBeVisible();
  await expect
    .poll(() => page.evaluate(async () => ((await (await fetch('/api/jobs/latest?kind=train')).json()) as { seen: boolean }).seen))
    .toBe(true);

  // 学習画面：結果と失敗した画像の一覧
  const train = page.getByTestId('last-job-train');
  await expect(train).toContainText('完了：版 4 を使用中にした');
  await train.getByText(/読み込みに失敗した画像/).click();
  await expect(train.getByText(/broken_001\.png/)).toBeVisible();

  // 受信箱：サーバーの再起動で中断された分類も同じ形で出る
  await nav(page).getByRole('link', { name: '受信箱・選別' }).click();
  await expect(page.getByTestId('last-job-classify')).toContainText('サーバーの再起動で中断された');
});

test('学習方法：パッチを使う方法を選ぶとパッチ格子を出し、タイルとの組み合わせが合わなければ開始できない', async ({ page }) => {
  await page.goto('/?mock_speed=6');
  await nav(page).getByRole('link', { name: '学習' }).click();
  const head = page.getByRole('combobox', { name: '学習方法' });
  await expect(head).toHaveValue('mlp');
  await expect(page.getByRole('combobox', { name: 'パッチ格子' })).toHaveCount(0);

  await head.selectOption({ label: 'Cross-Attention Transformer（1層）・分類にも torch' });
  await expect(head).toHaveValue('patch_xattn');
  const grid = page.getByRole('combobox', { name: 'パッチ格子' });
  await expect(grid).toHaveValue('16');
  await expect(page.getByText(/この正解フォルダでは約 .* 必要（データフォルダの空き/)).toBeVisible();
  await grid.selectOption('8');
  await expect(grid).toHaveValue('8');

  // タイルをオンにすると、理由を出して開始ボタンを押せなくする
  const tiles = page.getByRole('checkbox', { name: 'タイルも学習に使う' });
  await tiles.click(); // 保存してから状態が変わる（check() は即時の変化を求める）
  await expect(tiles).toBeChecked();
  await expect(page.getByRole('alert').filter({ hasText: '選択中の学習方法では学習を始められない' })).toBeVisible();
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeDisabled();
  await tiles.click();
  await expect(tiles).not.toBeChecked();
  await expect(page.getByRole('button', { name: '学習を開始' })).toBeEnabled();

  // 学習すると、版の記録に学習方法とパッチ格子が出る
  await page.getByRole('button', { name: '学習を開始' }).click();
  await expect(page.getByText(/完了：版 \d+ を使用中にした/)).toBeVisible();
  await expect(page.getByText(/学習方法：Cross-Attention Transformer（1層）・タイル：なし・パッチ格子：8×8/).first()).toBeVisible();
});
