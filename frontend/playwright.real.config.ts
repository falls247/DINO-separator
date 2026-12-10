import { defineConfig, devices } from '@playwright/test';

// 実バックエンド用。scripts/e2e-real.mjs が起動・停止とテストデータの用意をする。
export default defineConfig({
  testDir: './e2e-real',
  timeout: 120_000,
  expect: { timeout: 20_000 },
  workers: 1,
  reporter: [['list']],
  use: { baseURL: process.env.E2E_BASE_URL, trace: 'retain-on-failure' },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1440, height: 900 } } }],
});
