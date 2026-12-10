// 実バックエンドでの E2E。GPU は使わず DINO_SEPARATOR_FAKE_FEATURES=1 で動かす。
// 使い方: npm run test:e2e:real   （事前に backend の uv sync と frontend の npm run build が必要）
import { spawn, spawnSync } from 'node:child_process';
import { mkdtempSync, existsSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const root = resolve(import.meta.dirname, '..');
const scratch = mkdtempSync(join(process.env.E2E_SCRATCH_BASE ?? tmpdir(), 'dino-e2e-'));
const freePort = () => new Promise((res) => { const s = createServer(); s.listen(0, '127.0.0.1', () => { const p = s.address().port; s.close(() => res(p)); }); });
const children = [];
const stopAll = () => children.forEach((c) => { try { process.kill(-c.pid, 'SIGTERM'); } catch { /* 終了済み */ } });
process.on('exit', stopAll);
for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, () => { stopAll(); process.exit(130); });

const run = (cmd, args, opts) => spawnSync(cmd, args, { stdio: 'inherit', ...opts });
const waitUrl = async (url, ms = 60000) => {
  const t = Date.now();
  while (Date.now() - t < ms) { try { if ((await fetch(url)).ok) return; } catch { /* 起動待ち */ } await new Promise((r) => setTimeout(r, 300)); }
  throw new Error(`起動しない: ${url}`);
};

run('node', [join(root, 'scripts/make-test-data.mjs'), scratch], { cwd: root });
const apiPort = await freePort();
const env = { ...process.env, DINO_SEPARATOR_FAKE_FEATURES: '1', DINO_SEPARATOR_DEV: '1', DINO_SEPARATOR_CONFIG: join(scratch, 'config.toml'), DINO_SEPARATOR_PORT: String(apiPort) };
const startBackend = async () => {
  const c = spawn('uv', ['run', 'dino-separator'], { cwd: resolve(root, '../backend'), env, stdio: 'ignore', detached: true });
  children.push(c);
  await waitUrl(`http://127.0.0.1:${apiPort}/api/settings`);
  return c;
};
const stop = (c) => new Promise((res) => { c.once('exit', res); try { process.kill(-c.pid, 'SIGTERM'); } catch { res(); } setTimeout(res, 5000); });

let code = 1;
try {
  if (!existsSync(join(root, 'dist/index.html'))) run('npm', ['run', 'build'], { cwd: root });
  let be = await startBackend();
  const vitePort = 5173;
  const vite = spawn('npx', ['vite', '--host', '127.0.0.1', '--port', String(vitePort)], { cwd: root, env: { ...process.env, VITE_API_TARGET: `http://127.0.0.1:${apiPort}` }, stdio: 'ignore', detached: true });
  children.push(vite);
  await waitUrl(`http://127.0.0.1:${vitePort}/`);
  const pw = (phase, base) => run('npx', ['playwright', 'test', '-c', 'playwright.real.config.ts', phase], { cwd: root, env: { ...process.env, E2E_SCRATCH: scratch, E2E_API: `http://127.0.0.1:${apiPort}`, E2E_BASE_URL: base } });
  const r1 = pw('flow', `http://127.0.0.1:${vitePort}`);
  // 再起動後も設定が保たれ、ビルド成果物をバックエンドが「/」で配信する
  await stop(be);
  be = await startBackend();
  const r2 = pw('persist', `http://127.0.0.1:${apiPort}`);
  code = r1.status === 0 && r2.status === 0 ? 0 : 1;
  writeFileSync(join(scratch, 'result.txt'), String(code));
} finally {
  stopAll();
}
process.exit(code);
