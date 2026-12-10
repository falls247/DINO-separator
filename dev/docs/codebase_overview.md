# DINO-separator コードベース概要

| 節 | 見出し | 内容 |
|---|---|---|
| 0 | 文書一覧 | dev/docs 内の文書と読むとき |
| 1 | 位置づけ | このアプリが何をするか |
| 2 | 全体像 | 層、トラック、依存の向き |
| 3 | ファイルマップ | どこに何があるか |
| 4 | 処理の流れ | 学習・分類・保存をメンバー名で追う |
| 5 | スレッド規約 | ジョブ、API、DB 接続の扱い |
| 6 | 改修レシピ | やりたいこと別の触る場所 |
| 7 | テスト対応表 | どのテストが何を守るか |
| 8 | 落とし穴 | 間違えやすい点 |
| 9 | 調べ方 | 読み始めの手順とコマンド |
| 10 | 更新ルール | この文書をいつ直すか |

## 0. 文書一覧

| 文書 | 内容 | 読むとき |
|---|---|---|
| `ADR.md` | 設計判断（ADR-001〜010）、外部 API 一覧 | 振る舞いの根拠を知りたいとき |
| `SOW-backend/00-overview.md` | バックエンドのトラック分割と所有 | どのファイルを誰が持つか知りたいとき |
| `SOW-backend/T0a-contract-decisions.md` | 契約の補足決定（型、インターフェース、API の JSON 形、状態遷移） | インターフェースや API を変えるとき。他の SOW より優先 |
| `SOW-backend/T*.md` | トラック別の作業範囲と受け入れ基準 | そのトラックを改修するとき |
| `SOW-frontend.md` | 画面と操作の要件 | フロントを改修するとき |

## 1. 位置づけ

正解フォルダの画像から DINOv3 特徴量を抽出して2段階の分類器を学習し、temp フォルダの画像に保存先の候補を出し、ユーザーの選別に従ってファイルを移動するローカル Web アプリ。バックエンド（FastAPI、`backend/`）とフロントエンド（React、`frontend/`）の2層で、`127.0.0.1` だけで動く。

## 2. 全体像

- バックエンドはトラック単位でファイルと DB テーブルを排他的に所有する（`SOW-backend/00-overview.md` 5節）。トラック間は `app/contracts/interfaces.py` の Protocol だけでつながる
- 依存の向き：`api/*` → `deps.py`（Container）→ `contracts` ←（実装）`core`・`ml`・`store`・`pipeline`。実装モジュール同士は直接 import しない
- 実装の差し替え点は `app/main.py` の `build_container()` だけ。T0 時点はすべて `app/fakes/` のフェイク

## 3. ファイルマップ

| 場所 | 役割 | 所有 |
|---|---|---|
| `backend/app/contracts/` | 共通型（types）、Protocol（interfaces）、エラーコード（errors）、API の入出力モデル（api_models） | T0 |
| `backend/app/deps.py` | `Container` と FastAPI 用の取得関数 | T0 |
| `backend/app/fakes/` | 全インターフェースのフェイク | T0 |
| `backend/app/store/db.py` | SQLite 接続、トランザクション、マイグレーション | T0 |
| `backend/app/main.py` | `create_app()`、`build_container()`、エラーハンドラー、lifespan（マイグレーション）、開発時 CORS、`frontend/dist` の静的配信、`run()` | TA（配線は TE） |
| `backend/app/core/config.py` | `ConfigSettings`（Settings と SettingsAdmin を兼ねる）、`resolve_config_path()` | TA |
| `backend/app/core/paths.py` | `LocalPathGuard` | TA |
| `backend/app/core/jobs.py` | `SqliteJobRunner`（jobs テーブル、ワーカースレッド1本） | TA |
| `backend/app/core/logging.py`、`errors.py` | ログ設定（`data_dir/logs`）、`ConfigError` | TA |
| `backend/app/ml/preprocess.py` | 画像の読み込み（EXIF 回転、透過→白、GIF 先頭）、`target_size`、`tile_boxes`、`build_views`。PIL と numpy のみ | TB |
| `backend/app/ml/extractor.py` | 抽出器 Protocol `Extractor`、`DinoExtractor`（HF `AutoModel`）、`ExtractorOOM`、`ModelLoadError` | TB |
| `backend/app/ml/features.py` | `CachedFeatureStore`、`PREPROCESS_VERSION`、`prune` コマンド | TB |
| `backend/scripts/bench_features.py` | 1画像あたりの時間と VRAM の計測（V1・V5 用） | TB |
| `backend/app/ml/trainer.py` | `SklearnTrainer`、成果物 `ClassifierArtifact`・`Stage2Model`、候補生成 `rank_destinations`・`combine_rows`（予測と共有） | TC |
| `backend/app/ml/predictor.py` | `SklearnPredictor`（成果物を版ごとに LRU 3 件でキャッシュ） | TC |
| `backend/app/ml/model_store.py` | `SqliteModelStore`（`data_dir/models/v{n}/{model.joblib, meta.json}`、models テーブル） | TC |
| `backend/tests/unit/tc/bench_train.py` | 3,000 枚の学習時間の計測（pytest では実行しない） | TC |
| `backend/app/store/fsops.py` | ファイル操作の土台。名前の予約（O_EXCL）、`move_without_overwrite`、唯一の削除関数 `remove_file_safely` | TD |
| `backend/app/store/library.py` | `LibraryStore`（LibraryIndex 実装）。走査、ツリー、除外、フォルダ作成 | TD |
| `backend/app/store/inbox.py` | `InboxStore`（InboxIndex 実装）。temp の同期、アップロード、一覧 | TD |
| `backend/app/store/operations.py` | 保存・該当なし保存・保留・取り消し、操作ログ | TD |
| `backend/app/store/thumbs.py` | サムネイル（`data_dir/thumbs/<sha[:2]>/<sha>.v1.webp`） | TD |
| `backend/app/api/*.py` | ルーター。ファイルの所有は `00-overview.md` 6節 | 各トラック |
| `backend/app/export_openapi.py` | `openapi.json` と `docs/samples/` の生成 | T0 |
| `backend/migrations/` | `NNN_<トラック>_<名前>.sql`。番号帯は T0a 8節 | 各トラック |
| `backend/openapi.json` | フロントの型生成の元 | T0（生成物） |

## 4. 処理の流れ

（TA〜TE の実装後に記載する）

## 5. スレッド規約

- API の関数は同期 `def`（FastAPI のスレッドプールで動く）
- DB 接続は操作ごとに開く（`Database` が `check_same_thread=False`、WAL、`foreign_keys=ON` で開く）。接続をスレッド間で共有しない
- `Database.transaction()` は `BEGIN IMMEDIATE`
- ジョブは kind を問わず `SqliteJobRunner` のワーカースレッド1本で直列に実行する（GPU を同時に使わないため）。`submit` は同じ kind が queued・running なら既存 ID を返す。進捗はメモリが正で、DB へは 1 秒に 1 回だけ書く。生成時に queued・running の行を failed（JOB_FAILED）にする
- ジョブ関数は `ProgressFn` を呼ぶだけでよい。`AppError` はそのコード、他の例外は JOB_FAILED としてジョブに記録される
- SSE（`GET /api/jobs/{id}/events`）だけは `async def`。`runner.get` をスレッド経由で 200ms 間隔に読み、終了状態を送って閉じる。SSE のルートで同期 DB を直接呼ばない

## 6. 改修レシピ

| やりたいこと | 触る場所（順に） | 注意・テスト |
|---|---|---|
| 外部 API の形を変える | `contracts/api_models.py` → 該当 `api/*.py` → `uv run python -m app.export_openapi` → フロントの型再生成 | フロント担当と合意が必要。`tests/unit/t0` がサンプルの存在を確認する |
| インターフェースを変える | `contracts/interfaces.py` → `fakes/` → 実装トラック → T0a 4節 | フェイクと実装を同じコミットで直す |
| テーブルを足す | 自トラックの番号帯で `migrations/NNN_<トラック>_*.sql` を追加 | 適用済みのファイルは書き換えない |

## 7. テスト対応表

| テスト | 守るもの |
|---|---|
| `tests/unit/t0/test_contracts_smoke.py` | フェイク構成で全 API が応答する、エラー形式 `{code, message}`、マイグレーションの順序と冪等性 |
| `tests/unit/ta/test_config.py` | config.toml のコメント保持、手編集の反映、不正時の起動停止、.bak、PUT の検証 |
| `tests/unit/ta/test_paths.py` | `..`・絶対パス・Windows 形式・シンボリックリンクによる脱出の拒否、フォルダ名の検証 |
| `tests/unit/ta/test_jobs.py` | 直列実行、失敗の記録、再起動時の後始末、重複投入 |
| `tests/unit/tb/test_preprocess.py` | 縦長・横長・正方形・極端な比率・小画像・透過・白黒・EXIF で、16 の倍数と比率の維持、タイルの被覆 |
| `tests/unit/tb/test_features.py` | 2回目に計算しない、署名やパラメータ変更で再計算、移動・改名で再計算しない、OOM と壊れた画像で止まらない |
| `tests/unit/tb/test_dino_gpu.py`（gpu） | 実モデルの出力が L2 正規化され、同じ画像で同じ結果になる |
| `tests/unit/td/test_files_safety.py` | 上書きしない・連番、範囲外の保存先の拒否、別ドライブ移動、取り消しの正常系と失敗系、削除箇所が1つだけであること |
| `tests/unit/td/test_library.py` | 走査（多階層・壊れた画像・隠しファイル・日本語名）、除外の継承、該当なし保存先の除外、保存した画像が次の学習用サンプルに入る |
| `tests/unit/td/test_inbox_images.py` | アップロード（連番・形式不一致・上限超過）、一覧の絞り込み、サムネイル |
| `tests/unit/tc/test_tc.py` | 合成データでの正解率、サブフォルダが独立した候補になる、少数クラスの k 近傍法、unknown・mixed、再現性、版管理 |
| `tests/unit/ta/test_app.py` | SSE の途中接続と終了、エラー形式、静的配信 |

## 8. 落とし穴

- `ModelStore.list` は組み込みの `list` と名前が衝突するため、型注釈は `builtins.list` を使う
- ルーターは `APIRouter(prefix="/api", generate_unique_id_function=unique_id)` で作る。operationId が関数名になり、フロントの生成型名に使われるため、関数名を変えるとフロントが壊れる
- torch と transformers は依存グループ `ml`。関数の中で遅延 import し、GPU のない CI（`uv sync --no-group ml`）でも単体テストが通るようにする
- `docs/samples/` は手書きではなく `collect_samples()` が実際の応答から作る。API を変えたら再生成する
- `FakePredictionStore` は Reader と Writer を兼ねる。同じ実体を Container の両方に入れる
- `PUT /api/settings` の本文は `SettingsBody`（`settings` で包まない）。応答は `{settings, config_path, warnings, requires_reextract}`

- `config.toml` を読み書きするのは `ConfigSettings` だけ。他トラックは `Settings` のプロパティを都度参照し、値を保持しない（手での編集の反映が遅れるため）
- 稼働中の不正な手編集は直前の有効値を使い続け、`GET /api/settings` の warnings に出す。起動時の不正は `ConfigError` で止める。ただし正解ルート・temp の不在は止めずに warnings に出す（初回起動で UI から設定できるようにするため）
- 設定 API の `paths` は config.toml の文字列そのまま（`./data` など）。`Settings` のプロパティは config.toml のあるフォルダ基準の絶対パス
- テストで `ConfigSettings` を使うときは `check_interval=0` にする（既定は stat を 1 秒間隔に間引くため、直後の手編集が見えない）
- `LocalPathGuard` は Linux 上でも Windows 形式（`C:\`、`\\server`、バックスラッシュ）と `..` を含む成分を拒否し、resolve 後に root 配下かを確かめる。`FakePathGuard` はフォルダ名を strip して返すが、実物は前後の空白を INVALID_NAME で拒否する
- 静的配信は `frontend/dist/index.html` があるときだけ有効。`/api/*` の未知のパスは JSON の NOT_FOUND を返す

- 前処理の実装を変えたら `features.PREPROCESS_VERSION` を上げる。上げないと古いキャッシュが使われる
- 特徴キャッシュの鍵は sha256＋model_id＋前処理版＋前処理パラメータ（長辺・重なり・短辺下限）。パスは鍵に含めない（移動・改名で再計算しない）。実体は `<data_dir>/features/<鍵ハッシュ>/<sha256>.npz`
- torch・transformers をモジュールの先頭で import しない（`uv sync --no-group ml` の環境で単体テストが壊れる）。テストは numpy のダミー抽出器を注入する
- DINOv3 の出力は [CLS, レジスター（`config.num_register_tokens` 個）, パッチ…]。パッチ平均はレジスターを除いて取る
- VRAM 不足は `ExtractorOOM` に変換し、バッチを半分にして再試行する。バッチ 1 でも失敗した画像は `FeatureResult.failures` に入る。一方、重みが取得できない `ModelLoadError` は `get_or_compute` から送出する（全画像が失敗扱いになって原因が見えなくなるのを避けるため）。ジョブでは JOB_FAILED になる
- DINOv3 の重みは gated。Hugging Face で利用申請が承認されていないと 403 になる

- ユーザーのファイルを消すのは `fsops.remove_file_safely` だけ（自分で予約したファイルの片付けと、別ドライブ移動で元と複製の sha256 が一致した場合の元ファイル）。移動は `move_without_overwrite` に集約。削除を足すと `test_only_one_function_deletes_files`（ast による静的検査）が落ちる
- 保存先の名前は O_EXCL で予約してから使う。「存在確認してから作る」書き方に変えない（競合で上書きが起きる）
- 移動済みの受信箱の行（`moved=1`）は消さず、取り消しで同じ `item_id` に戻す。`path` の一意性は `moved=0` の行だけ（部分一意インデックス）
- temp の同期は一覧・`pending`・移動・取り消しの開始時に行う。temp が存在しないときは同期しない（ドライブ未接続で受信箱を消さないため）
- 同期・移動・取り消し・アップロードはプロセス内の `FILE_LOCK`（RLock）で直列化する。複数プロセスでの起動は想定しない
- TD のルーターは `Container.inbox_index` を使わず、要求ごとに `InboxStore` を組み立てる。配線では同じ DB を共有する `InboxStore` を `inbox_index` に入れる（別の実体を入れると状態がずれる）
- 正解ルート内の該当なし保存先は、ツリーで配下すべてに `is_unknown_dest` を付け、学習・候補・合計から常に除く。正解ルート外なら `images` に登録しない
- 走査はシンボリックリンクを辿らず、隠しファイル・隠しフォルダを除く。フォルダ作成は親が無ければ NOT_FOUND（上位を作らない）

- Trainer と Predictor は `ClassifierArtifact`・`rank_destinations` を共有する。交差検証の評価と本番の予測を同じ関数で計算するため、片方だけ変えない。joblib は `app.ml.trainer.ClassifierArtifact` を pickle しているので、クラスを改名・移動すると既存の版が読めなくなる
- 学習の `fit` 内で BLAS スレッドを 4 に制限している（多すぎると lbfgs が数倍遅くなる）。L2 正規化特徴では C が小さいと過小適合するため、C の候補は 10 以上
- 第1段・第2段の「クラス」は振り分け先（`dest_path`）。画像1枚だけの振り分け先は学習から外す。同じ sha256 は最初の1件だけ使う
- `Settings.second_stage` は学習時にも効く。無効で学習した版は、あとで有効にしても第2段を使えない（再学習が必要）
- τ1・τ2 の自動値は交差検証の下位 5% 点なので、学習済みの分類対象の画像も数 % は unknown になる（仕様どおり）
- `ModelStore.current()` は使用不可になった版も返す。使う側は `is_usable` で確かめる。版番号は再利用しない。古い版は直近 5 件を残し、使用中の版は消さない
- `fit` の一時フォルダ（`data_dir/models/_tmp/`）は save しなければ残る（掃除は未実装）

## 9. 調べ方

- 節の位置：`rg -n "^##" dev/docs/codebase_overview.md`
- バックエンドの検査：`cd backend && uv run ruff check . && uv run mypy app && uv run pytest`
- 起動（フェイク構成）：`cd backend && uv run uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8765`

## 10. 更新ルール

- ファイル・クラスの追加・削除・改名、処理の流れ・スレッド規約・永続化の変更、改修レシピの手順、テストの追加をしたら、同じコミットでこの文書を直す
- 見出しを変えたら冒頭の目次も直す。行番号は書かない
- 実装と食い違ったら実装を正とし、この文書を直す
