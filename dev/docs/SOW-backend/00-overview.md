# SOW（バックエンド）00：全体概要と分担

- SOW = Statement of Work（作業範囲記述書）
- アプリ名：DINO-separator
- 作成日：2026-12-10
- 前提文書：`../ADR.md`（設計判断と外部 API 契約は ADR を正とする）
- 対になる文書：`../SOW-frontend.md`

---

## 1. 目的

正解フォルダの画像から DINOv3 特徴量を抽出して分類器を学習し、temp フォルダの画像に保存先候補を付け、ユーザーの選別結果に従ってファイルを移動する API サーバーを提供する。

## 2. 分割の方針

バックエンドを **1つの先行トラック（T0）と、並列に進められる5つのトラック（TA〜TE）** に分ける。

- 各トラックは、担当するファイルと DB テーブルを**排他的に所有**する（同じファイルを複数トラックが編集しない）
- トラック間のやり取りは、T0 が定める**内部インターフェース**だけを通す
- T0 が各インターフェースの**フェイク実装**を提供する。各トラックは、他トラックの完成を待たずにフェイクで開発・テストする

| トラック | 文書 | 内容 | 並列性 |
|---|---|---|---|
| T0 | `T0-contracts.md` | 共通契約（型、インターフェース、フェイク、DB 基盤、OpenAPI 骨格） | **先行**。他の全トラックの開始条件 |
| TA | `TA-platform.md` | 設定、パス検証、ジョブ・進捗配信、エラー処理、起動 | T0 後に並列 |
| TB | `TB-features.md` | 前処理、DINOv3 特徴抽出、特徴キャッシュ | T0 後に並列 |
| TC | `TC-classifier.md` | 2段階分類器の学習・評価、候補生成、該当なし・混在判定 | T0 後に並列 |
| TD | `TD-files.md` | ライブラリ走査、除外設定、受信箱、移動・取り消し、画像配信 | T0 後に並列 |
| TE | `TE-integration.md` | 学習・分類ジョブの組み立て、結合テスト、計測、手順書 | フェイクで先行着手し、TA〜TD の完成後に仕上げ |

## 3. 依存関係

```
T0（共通契約）
 ├─→ TA（プラットフォーム）──┐
 ├─→ TB（特徴抽出）─────────┤
 ├─→ TC（分類器）───────────┼─→ TE（統合の仕上げ）
 ├─→ TD（ファイル管理）─────┘
 └─→ TE（フェイクで先行着手）
```

- TA〜TD は互いに依存しない。相手が必要な箇所はフェイクを使う
- TE は TA〜TD の実物を差し込む段階でのみ、他トラックの完成を待つ
- フロントエンドは T0 完了時点の `openapi.json` で開発を始められる

## 4. 技術スタック（全トラック共通）

| 区分 | 採用 |
|---|---|
| 言語 | Python 3.11 以上 |
| Web | FastAPI、Uvicorn |
| 推論 | PyTorch（CUDA）、Hugging Face Transformers 4.56.0 以上 |
| モデル | `facebook/dinov3-vitl16-pretrain-lvd1689m`（設定で変更可） |
| 分類器 | scikit-learn |
| 保存 | SQLite、NumPy 形式（特徴）、joblib（分類器） |
| 画像 | Pillow |
| 検証 | pytest、ruff、mypy |
| パッケージ管理 | uv |

## 5. ファイルと DB テーブルの所有

```
backend/
  app/
    contracts/         # T0  型、インターフェース、エラーコード
    fakes/             # T0  各インターフェースのフェイク実装
    store/db.py        # T0  接続、マイグレーションの仕組み
    main.py            # TA  起動、ルーター登録、静的配信
    core/              # TA  config, paths, jobs, errors
    api/settings.py    # TA
    api/jobs.py        # TA
    ml/preprocess.py   # TB
    ml/extractor.py    # TB
    ml/features.py     # TB
    ml/trainer.py      # TC
    ml/predictor.py    # TC
    ml/model_store.py  # TC
    api/models.py      # TC
    store/library.py   # TD
    store/inbox.py     # TD
    store/operations.py# TD
    api/library.py     # TD
    api/inbox.py       # TD
    api/items.py       # TD
    api/images.py      # TD
    pipeline/          # TE  学習ジョブ、分類ジョブの組み立て
    api/train.py       # TE
    api/classify.py    # TE
  migrations/          # 各トラックが自分のテーブルぶんだけ追加（ファイル名にトラック名を付ける）
  tests/
    unit/<track>/      # 各トラック
    integration/       # TE
```

| DB テーブル | 所有 |
|---|---|
| `jobs` | TA |
| `features`（キャッシュの索引） | TB |
| `models` | TC |
| `folders`、`images`、`inbox_items`、`operations` | TD |
| `predictions` | TE |

他トラックのテーブルを直接読み書きしない。必要な場合は、所有トラックのインターフェースを通す。

設定と学習対象外フォルダの一覧は、DB ではなく `config.toml` に保存する（ADR-009）。`config.toml` を読み書きするのは TA だけで、他トラックは `Settings` インターフェースを通す。

## 6. 外部 API の担当

ADR-008 の API を、次のように割り振る。

| API | 担当 |
|---|---|
| `GET/PUT /api/settings` | TA |
| `GET /api/jobs`、`GET /api/jobs/{id}`、`POST /api/jobs/{id}/cancel`、`GET /api/jobs/{id}/events` | TA |
| `GET /api/models`、`GET /api/models/{version}`、`POST /api/models/{version}/activate` | TC |
| `GET /api/library/tree`、`PUT /api/library/exclusions`、`POST /api/library/folders` | TD |
| `GET /api/inbox`、`POST /api/inbox/upload`、`POST /api/inbox/rescan` | TD |
| `POST /api/items/actions`、`GET /api/operations`、`POST /api/operations/{id}/undo` | TD |
| `GET /api/images/{id}/thumb`、`GET /api/images/{id}/full` | TD |
| `POST /api/train`、`POST /api/classify` | TE |

`GET /api/inbox` が返す候補とフラグは TE の `predictions` に由来する。TD は T0 の `PredictionReader` インターフェースを通して取得する。

## 7. 共通ルール

- 型ヒントを必須とし、mypy を通す
- 各トラックは、自分の単体テストを GPU なし・他トラックなしで実行できる状態に保つ
- インターフェースを変えたい場合は、T0 担当に変更を依頼する（勝手に変えない）
- 外部 API の変更は、フロント担当との合意を必要とする
- パスは、正解ルートからの相対パス（区切りは `/`）を内部表現とする
- 乱数はすべて固定する

## 8. 非機能要件（全体）

| 項目 | 目標 | 主担当 |
|---|---|---|
| 特徴抽出 | 全体ビュー＋タイルで1画像 1 秒以内（ViT-L、VRAM 12〜16GB、推定） | TB |
| 再学習 | 特徴キャッシュ済み 3,000 枚で 60 秒以内（推定） | TC |
| 一覧 API | 1,000 件の受信箱で 300 ミリ秒以内 | TD |
| 安全性 | 正解ルート・temp・該当なし保存先の外への読み書きをしない。上書きと削除をしない | TA、TD |
| 再現性 | 同じ画像・同じ設定なら同じ学習結果になる | TC |

数値は実機での計測結果（TE）をもとに見直す。

## 9. マイルストーン

| 段階 | 内容 | 完了条件 |
|---|---|---|
| M0 | T0 | インターフェース、フェイク、`openapi.json` が揃う。フェイクだけでサーバーが起動し、全 API がサンプル応答を返す |
| M1 | TA〜TD を並列で実施。TE はフェイクで組み立てに着手 | 各トラックの受け入れ基準を、単独で満たす |
| M2 | TE が実物を差し込んで結合 | 学習 → 分類 → 保存 → 再学習が、実データで通る |
| M3 | 検証事項 V1〜V5 の計測、調整、手順書 | 全体の受け入れ基準を満たす |

## 10. 全体の受け入れ基準（TE が最終確認）

- [ ] ADR-008 の全 API が OpenAPI 定義どおりに応答する
- [ ] 縦長・横長・正方形の画像が、クロップで欠けることなく特徴抽出される
- [ ] 除外したフォルダの画像が学習に使われない
- [ ] サブフォルダが独立した候補として返る
- [ ] 2回目以降の学習で、キャッシュ済み画像の特徴抽出が走らない
- [ ] 保存した画像が、次回の学習データに含まれる
- [ ] 未学習の分類対象の画像に `unknown` が付く（検出率は V4 で定めた目標値）
- [ ] 同名ファイルがあっても上書きされない
- [ ] 取り消しで、ファイルが元の場所に戻る
- [ ] 正解ルート外を指すパスが、すべて拒否される
- [ ] 学習の評価結果（正解率、混同行列）が API で取得できる
- [ ] UI から変更した設定と除外フォルダが `config.toml` に書かれ、再起動後も保たれる
- [ ] 該当なしの画像を、指定した保存先へ移動でき、取り消せる
- [ ] 該当なし保存先の画像が、学習にも候補にも使われない

## 11. リスク

| リスク | 対策 | 主担当 |
|---|---|---|
| インターフェースの設計漏れで、並列作業が止まる | T0 で全トラック担当がレビューする。変更は T0 担当に集約する | T0 |
| 結合時に不整合が見つかる | TE がフェイクで早期に組み立て、実物を1つずつ差し替える | TE |
| 画風の差が大きく、精度が出ない | V2・V3・V5 で特徴の取り方を比較する | TB、TC |
| 未学習の分類対象を既知の分類対象と誤判定する | しきい値を調整可能にし、保留率を出す | TC |
| サブフォルダが見た目と無関係（仮定 A1 が外れる） | 第2段を無効化できる設定を用意する | TC |
| VRAM 不足 | バッチ自動縮小、長辺上限の引き下げ、ViT-B への切り替え | TB |
| 移動の誤操作 | 上書き禁止、操作ログ、取り消し | TD |
