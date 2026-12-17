# DINO-separator フロントエンド

画像を分類フォルダへ振り分けるローカル Web アプリの画面。React、Vite、TypeScript、React Router、TanStack Query / Virtual、Zustand、Tailwind CSS で構成する。API 契約は `../backend/openapi.json`。

## 手順

Node.js 22 と npm を使う。

```bash
cd frontend
npm install
npm run gen:api       # ../backend/openapi.json から src/api/schema.d.ts を生成（生成物はコミット対象）
npm run dev:mock      # モックのみで起動（バックエンド不要）。http://127.0.0.1:5173
npm run dev           # 実バックエンド向け。/api を http://127.0.0.1:8765 へ転送
npm run build         # tsc --noEmit のあと dist/ へ出力（バックエンドが静的配信する）
npm run lint
npm run typecheck
npm test              # Vitest（単体テスト）
npm run test:e2e      # Playwright（モック使用）
```

- `openapi.json` が変わったら `npm run gen:api` を再実行し、`npm run typecheck` で型のずれを確認する
- E2E の初回のみ `npx playwright install chromium` が必要（`--with-deps` は使わない）。ブラウザが起動できない環境ではE2Eを実行できない
- 開発サーバーは 5173 番固定（ポートが埋まっていると起動に失敗する）

## モック

`VITE_USE_MOCK=1` のときだけ MSW（Mock Service Worker）が `/api` に応答する。通常のビルド（`npm run build`）にはモックを含めない。`npm run build:mock` で、モック入りのビルドを作れる。

- 状態はメモリ上にあり、**ページを再読み込みすると初期化される**。画面の移動はナビのリンクで行う（URL の直接入力は再読み込みになる）
- 設定（除外設定・配色を含む）だけは、`config.toml` の代わりにブラウザの localStorage（キー `mock:config.toml`）へ写す。実バックエンドでは使わない
- ジョブ（学習・分類）は数秒かけて進む。進捗は SSE とポーリングの両方に対応する
- サンプル画像は SVG をその場で生成する（縦長・横長・正方形。外部取得なし）

起動時の URL パラメータ（環境変数 `VITE_MOCK_*` でも指定できる）。

| パラメータ | 既定 | 内容 |
|---|---|---|
| `mock_inbox` | 48 | 受信箱の初期件数。`3000` で仮想化の確認 |
| `mock_models` | 3 | 学習済みの版の数。`0` で未学習の案内を確認 |
| `mock_sse` | 1 | `0` で SSE を失敗させ、ポーリングへの切り替えを確認 |
| `mock_finished` | 0 | `1` で、再読み込みのあいだに終わった未表示のジョブ（学習の成功と失敗画像、分類の再起動による中断）を持つ状態で起動 |
| `mock_speed` | 1 | ジョブの進行速度（`6` で6倍速） |

例：`http://127.0.0.1:5173/inbox?mock_inbox=3000`

モックの動作の目印：

- ファイル名に `_locked` を含む画像（97件ごと）は保存に失敗する（一部失敗の表示を確認できる）
- 履歴の古い3件目は取り消せない（取り消せない理由の表示を確認できる）
- 設定画面で該当なし保存先を `D:/dino-separator/library/_該当なし` のように正解ルート配下へ指定すると、ライブラリに印つきで現れる

## 実バックエンドでの開発・E2E

前提：`backend/` で `uv sync`（GPU なしなら `uv sync --no-group ml`）済み。手順の詳細は `backend/docs/setup.md`。

```bash
# 開発：バックエンドを起動し、Vite のプロキシ先を合わせる（既定は 127.0.0.1:8765）
cd backend && DINO_SEPARATOR_FAKE_FEATURES=1 DINO_SEPARATOR_DEV=1 DINO_SEPARATOR_CONFIG=/path/config.toml DINO_SEPARATOR_PORT=8765 uv run dino-separator
cd frontend && npm run dev                                   # 別ポートなら VITE_API_TARGET=http://127.0.0.1:<port> npm run dev

# 実バックエンドの E2E（通常の npm run test:e2e には含まれない）
npm run build && npm run test:e2e:real
```

- `DINO_SEPARATOR_FAKE_FEATURES=1` で特徴抽出を軽い偽実装にする（GPU・DINOv3 不要）
- `test:e2e:real`（`scripts/e2e-real.mjs`）は、一時フォルダにテストデータ（`scripts/make-test-data.mjs`。分類対象3つ・サブフォルダあり・縦長/横長/正方形の PNG）を作り、空きポートでバックエンドと Vite を起動し、`e2e-real/flow.spec.ts`（除外設定 → 学習 → アップロード → 分類 → 保存 → 取り消し、該当なし保存と取り消し、配色）を実行する。続けてバックエンドを再起動し、`e2e-real/persist.spec.ts`（設定が config.toml に残る、`dist` が `/` で配信される）を実行する。終了時にプロセスを止める
- 一時フォルダの置き場は環境変数 `E2E_SCRATCH_BASE`（既定は OS の一時フォルダ）
- 設定は `playwright.real.config.ts`

## キーボード操作（受信箱・選別）

画面内のヘルプは `?` キーまたは左下の「キーボード操作」から開く。

| キー | 動作 |
|---|---|
| ← → ↑ ↓ | 画像の移動 |
| Shift + 方向キー | 移動しながら範囲選択 |
| Enter | 第1候補で保存 |
| 1 / 2 / 3 | その番号の候補で保存（候補の表示件数まで） |
| H | 保留（保留中の画像では保留解除） |
| U | 該当なしフォルダへ保存（保存先が未設定なら設定画面へ案内） |
| F | フォルダ選択を開く（候補にない保存先。新規フォルダも作れる） |
| Ctrl + Z | 直前の操作を取り消す（保存・保留。ブラウザを開いている間のみ。過去の保存は履歴画面） |
| Space | 拡大表示の切り替え |
| X | 選択の切り替え |
| Ctrl + A | 全選択 |
| Esc | 選択解除・拡大表示を閉じる |
| ? | キーボード操作の一覧 |

- 複数選択（Ctrl / Shift クリック、全選択）しているとき、Enter・数字・H・U・F は選択中の画像すべてに適用する。2件以上の保存は件数を確認してから実行する
- 選択がなければ、枠で示した1件が対象。保存・保留のあとは次の画像へ進む
- ボタンにフォーカスがあるときの Enter・Space は、そのボタンが優先される。ボタンをクリックすると自動でフォーカスが外れる
- 入力欄・ダイアログの操作中は、ホットキーは働かない

## 構成

```
src/
  api/        schema.d.ts（生成）、types.ts（型の別名）、client.ts（fetch と patchSettings）、queries.ts
  mocks/      state.ts（モックの状態とロジック）、handlers.ts（MSW の薄い層）、images.ts、browser.ts
  features/   library/ training/ inbox/ history/ settings/
  components/ 共通部品（Dialog、FolderPicker、Toasts、ui.tsx）
  hooks/      useJob（SSE → ポーリング）、useModalGuard など
  theme/      ThemeSync、ThemeToggle
  stores.ts   Zustand（通知、モーダル数、配色、実行中ジョブ）
e2e/          Playwright（モック使用）
```

設計上の注意：

- 設定 API は全置換。配色・しきい値・設定画面の保存は、常に `GET /api/settings` で最新を取り直してから変更を重ねて `PUT` する（`patchSettings`）。除外設定は別画面で更新されるため、古い値で上書きしない
- 配色は設定 API（`config.toml`）にだけ保存する。ブラウザには保存しない
- 受信箱は全ページを先に読み込み、描画だけを仮想化する（全選択・一括保存のため）。保存・保留は一覧のキャッシュを先に更新し、失敗したときだけ取り直して元へ戻す
- 受信箱のホットキーは、入力欄・モーダル（`useModalGuard`）・ボタンへのフォーカス中は止める
