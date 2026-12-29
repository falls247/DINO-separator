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
| `ADR.md` | 設計判断（ADR-001〜013）、外部 API 一覧 | 振る舞いの根拠を知りたいとき |
| `SOW-backend/00-overview.md` | バックエンドのトラック分割と所有 | どのファイルを誰が持つか知りたいとき |
| `SOW-backend/T0a-contract-decisions.md` | 契約の補足決定（型、インターフェース、API の JSON 形、状態遷移） | インターフェースや API を変えるとき。他の SOW より優先 |
| `SOW-backend/T*.md` | トラック別の作業範囲と受け入れ基準 | そのトラックを改修するとき |
| `SOW-frontend.md` | 画面と操作の要件 | フロントを改修するとき |
| `measurements.md` | 非機能要件の計測値、検証事項 V1〜V5 の状況、学習方法の比較（実データ） | 既定値や性能目標、学習方法の定数を見直すとき |
| [階層型 Transformer の高速化](hierarchical_performance.md) | 12月の失敗記録、負荷の見積もり、改修案と検証手順 | 階層型の学習・分類時間や保存失敗を調べるとき |

## 1. 位置づけ

正解フォルダの画像から DINOv3 特徴量を抽出して分類器（既定は振り分け先を直接分類する MLP。学習画面で2段階ロジスティック回帰、全体とタイルをまとめるヘッド、パッチ格子を使うヘッドも選べる）を学習し、temp フォルダの画像に保存先の候補を出し、ユーザーの選別に従ってファイルを移動するローカル Web アプリ。バックエンド（FastAPI、`backend/`）とフロントエンド（React、`frontend/`）の2層で、`127.0.0.1` だけで動く。

## 2. 全体像

- バックエンドはトラック単位でファイルと DB テーブルを排他的に所有する（`SOW-backend/00-overview.md` 5節）。トラック間は `app/contracts/interfaces.py` の Protocol だけでつながる
- 依存の向き：`api/*` → `deps.py`（Container）→ `contracts` ←（実装）`core`・`ml`・`store`・`pipeline`。実装モジュール同士は直接 import しない
- 実装の差し替え点は `app/main.py` だけ。`build_container(config_path)` が実物、`build_fake_container(base)` がテスト・サンプル生成用のフェイク構成

## 3. ファイルマップ

| 場所 | 役割 | 所有 |
|---|---|---|
| `backend/app/contracts/` | 共通型（types）、Protocol（interfaces）、エラーコード（errors）、API の入出力モデル（api_models） | T0 |
| `backend/app/deps.py` | `Container` と FastAPI 用の取得関数 | T0 |
| `backend/app/fakes/` | 全インターフェースのフェイク | T0 |
| `backend/app/store/db.py` | SQLite 接続、トランザクション、マイグレーション | T0 |
| `backend/app/main.py` | `create_app()`、`build_container()`（実物）、`build_fake_container()`（フェイク）、エラーハンドラー、lifespan（マイグレーション）、開発時 CORS、Host/Origin 検証の組み込み、`frontend/dist` の静的配信、`run()` | TA（配線は TE） |
| `backend/app/security.py` | `HostOriginGuardMiddleware`（Host を全要求、Origin を POST/PUT/PATCH/DELETE で検証。許可は `127.0.0.1`/`localhost`/`[::1]` の `:DINO_SEPARATOR_PORT`、開発時は DEV_ORIGINS も） | TA |
| `backend/app/core/config.py` | `ConfigSettings`（Settings と SettingsAdmin を兼ねる）、`resolve_config_path()` | TA |
| `backend/app/core/paths.py` | `LocalPathGuard` | TA |
| `backend/app/core/jobs.py` | `SqliteJobRunner`（jobs テーブル、ワーカースレッド1本） | TA |
| `backend/app/core/logging.py`、`errors.py` | ログ設定（`data_dir/logs`）、`ConfigError` | TA |
| `backend/app/ml/preprocess.py` | 画像の読み込み（EXIF 回転、透過→白、GIF 先頭）、`target_size`、`tile_boxes`、`build_views`、タイルの正規化座標 `normalized_boxes`、EXIF 回転後の大きさ `oriented_size`。PIL と numpy のみ | TB |
| `backend/app/ml/extractor.py` | 抽出器 Protocol `Extractor`、パッチ格子も返す `TokenExtractor`（`embed_tokens`）、`DinoExtractor`（HF `AutoModel`）、`ExtractorOOM`、`ModelLoadError` | TB |
| `backend/app/ml/features.py` | `CachedFeatureStore`（`patch_grid` を渡すとパッチつきの構成。`need`（`FeatureNeed`）でパッチ格子を指定された呼び出しは、その格子の兄弟の構成 `_for` に回す。抽出器・ロックは `_Shared` で共有）、画像の大きさ（npz の `image_size`）からタイルの座標を付ける `_boxes`・古いキャッシュに補う `_add_boxes`、容量の見積もり用の `patch_channels`、パッチ格子の縮小 `pool_grid`、`PREPROCESS_VERSION`、`prune` コマンド | TB |
| `backend/app/maintenance.py` | data_dir の掃除コマンド（`python -m app.maintenance prune`）と、起動時の `models/_tmp` の掃除（`clean_model_tmp`）。data_dir 内の削除は `_delete_in` に集約 | 横断 |
| `backend/scripts/bench_features.py` | 1画像あたりの時間と VRAM の計測（V1・V5 用） | TB |
| `backend/scripts/bench_hierarchical.py` | 実験用の全ビューのパッチ抽出時間・VRAM・特徴サイズを、指定画像だけ読み取って計測 | TB |
| `backend/scripts/eval_configs.py`（例：`eval_configs.example.json`、タイル統合ヘッドの比較：`eval_configs.tile_heads.json`、パッチ特徴のヘッドの比較：`eval_configs.patch_heads.json`、階層型ヘッドの比較：`eval_configs.hierarchical.json`） | 設定の組み合わせを実データで比べる評価（V1〜V5）。実行ごとに画像集合・分割・シード・設定・結果の記録（`eval_runs/`）を残す。交差検証の正解率・unknown_detection・保留率・抽出時間・VRAM、学習時間・更新回数・学習の VRAM・推論時間・保存容量・通過した誤り・タイル枚数別の正解率と、`--kind` の種類別正解率を表にする。設定の `patch_grid` でパッチつきの特徴（階層型ヘッドは全ビューのパッチ＋座標）にし、特徴の容量・読み込み時間・パッチ数・最大常駐メモリも出す。設定の `seed` で分割と学習の乱数を変えられる。作業 `data_dir` はリポジトリの外。`--fake` で軽い抽出器（CI のテストは `tests/unit/tb/test_eval_configs.py`） | TB |
| `backend/scripts/e2e_gpu.py` | GPU での手動の通し確認（`model_path` のモデルで抽出 → 学習 → 分類 → 保存）。作業フォルダはリポジトリの外に置く | TB・TE |
| `backend/scripts/make_tiny_dinov3.py` | 乱数初期化の小さな DINOv3（HF 形式）をフォルダに作る。実重みなしでパス指定と抽出の経路を確かめる | TB |
| `backend/app/ml/heads.py` | 分類ヘッドの共通インターフェース。`HeadInput`（全体・タイル、任意で座標・パッチ・有効位置マスク）→ `ClassifierHead.predict_images` → `HeadOutput`（`image_proba`、タイル別 `view_proba` は無ければ None）。`MlpImageHead`、`combine_rows`・`mix_rows`、混在判定 `detect_mixed`。学習の評価（`_fit_flat` の `image_proba`）と推論（`SklearnPredictor`）が同じ計算を呼ぶ | TC |
| `backend/app/ml/view_heads.py` | タイル統合ヘッド（Issue #20。種別 `VIEW_KINDS`：`view_mean` 単純平均、`view_attn` ゲート付き Attention MIL、`view_mvt` Multi-View Transformer、`view_mvt_xy` タイル座標の埋め込みつき）。画像1枚を1サンプルとして学習する `fit_view_head`（torch）、成果物に入る numpy の重みと順伝播 `ViewHeadWeights`、`ViewImageHead`（`view_proba` は None。mean・attn は numpy、mvt は重みから組み直した torch のモジュール `from_weights`・`_TorchForward` で推論）、可変長を揃える `pad_views`、画像ファイルから正規化座標を作る `normalized_tile_boxes`（特徴に座標がないときの代わり）。学習画面で選べる（ADR-013）。`eval_configs.py` の `head` でも使う | TC |
| `backend/app/ml/patch_heads.py` | パッチ特徴のヘッド（Issue #21。種別 `PATCH_KINDS`：`patch_xattn` 8 個の Query の Cross-Attention 1 層、`patch_xattn2` 2 層、`patch_mean` パッチ列の単純平均の対照条件）。全体画像の CLS とパッチ格子を使い、タイルは使わない。学習 `fit_patch_head` も推論 `PatchImageHead` も torch（同じ `_net`）。成果物は state_dict を numpy にした `PatchHeadWeights`。バッチごとにパッチを読んで揃える `pad_patches`。学習画面で選べる（ADR-013）。`eval_configs.py` の `head` でも使う | TC |
| `backend/app/ml/hierarchical.py` | Issue #22 の階層型分類ヘッド（種別 `HIERARCHICAL_KINDS`：`hierarchical` 4トークン、`hierarchical_1` 1トークン、`hierarchical_mean` 局所特徴平均）。全ビューのパッチと座標の検証・別署名キャッシュ、ビュー別抽出、マスクつきバッチ、局所 Cross-Attention と全体 Transformer、画像単位の学習 `fit_hierarchical_head`（OneCycleLR・CUDA OOM 時 CPU フォールバック）、`HeadInput`・`HeadOutput` に対応する推論アダプター `HierarchicalImageHead` と重み復元。`CachedFeatureStore`・`SklearnTrainer`・`SklearnPredictor`・`eval_configs.py`・学習画面に接続済み | TC |
| `backend/app/ml/trainer.py` | `SklearnTrainer`（開始時の設定 `plan()`（`TrainPlan`）を `fit(plan=)` で受け、`_PlanSettings` で途中の設定変更から切り離す。環境の検査 `head_unavailable`（torch）、表示用の `gpu_available`。`Settings.head` で `_fit_flat`（MLP とタイル統合ヘッド。学習と画像単位の確率だけが種別で変わる）／`_fit_logreg` に分かれ、指標と保存は `_finish` で共通）、成果物 `ClassifierArtifact`・`Stage2Model`、推論用の特徴 1 枚分のヘッドの入力 `head_input`（パッチ・座標がなければ `MODEL_NOT_READY`。学習側は `_head_inputs` が同じ形を作る。形を変えたら両方を直す）、推論にも torch を使う種別 `TORCH_INFERENCE_HEADS`、候補生成 `rank_flat`（MLP）・`rank_destinations`（2段階判定）・`combine_rows`・`to_targets`（予測と共有） | TC |
| `backend/app/ml/mlp_head.py` | MLP ヘッド。`fit_mlp`（torch で学習。CUDA があれば GPU）、`MlpHead`（numpy の重みと `proba`）、`torch_available`、学習の定数 | TC |
| `backend/app/ml/predictor.py` | `SklearnPredictor`（成果物と画像単位のヘッド（torch のヘッドを画像ごとに組み直さない）を版ごとに LRU 3 件でキャッシュ） | TC |
| `backend/app/ml/trainer.py` の `_write_cv_results` | 交差検証の画像ごとの結果を `cv_results.json`（版のフォルダ。sha256・正解ルートからの相対パス・正解・第1段の予測・上位3候補・最大確率・最大類似度）に書く。`api/models.py` の `GET /api/models/{v}/cv-results` が読む（ファイルなしの古い版は `available=false`）。`api/images.py` の `GET /api/library-images/{sha256}/thumb` は `LibraryStore.locate_training_image`（images テーブルから現在地を引く。ルート外・直下・隠し・除外・該当なし保存先・消えた画像は 404）で解決する | TC・TD |
| `backend/app/ml/model_store.py` | `SqliteModelStore`（`data_dir/models/v{n}/{model.joblib, meta.json}`、models テーブル。`is_usable` は版の要る特徴（`bundle_need`）の署名と比べ、推論に torch が要る版は torch も確かめる） | TC |
| `backend/tests/unit/tc/bench_train.py` | 3,000 枚の学習時間の計測（pytest では実行しない） | TC |
| `backend/app/store/fsops.py` | ファイル操作の土台。名前の予約（O_EXCL）、`move_without_overwrite`、唯一の削除関数 `remove_file_safely` | TD |
| `backend/app/store/library.py` | `LibraryStore`（LibraryIndex 実装）。走査、ツリー、除外、フォルダ作成 | TD |
| `backend/app/store/inbox.py` | `InboxStore`（InboxIndex 実装）。temp の同期、アップロード、一覧 | TD |
| `backend/app/store/operations.py` | 保存・該当なし保存・保留・取り消し、操作ログ | TD |
| `backend/app/store/thumbs.py` | サムネイル（`data_dir/thumbs/<sha[:2]>/<sha>.v1.webp`） | TD |
| `backend/app/pipeline/jobs.py` | `make_train_job`、`make_classify_job`、`usable_model`、`build_train_summary`、学習の投入前の検査 `check_train`（`train_problem`：環境とタイルとの組み合わせ、`storage_problem`：パッチの容量）、`build_train_heads`（`GET /api/train/heads`） | TE |
| `backend/app/pipeline/predictions.py` | `SqlitePredictionStore`（PredictionReader と PredictionWriter を兼ねる。predictions テーブル） | TE |
| `backend/app/pipeline/fake_extractor.py` | `ColorExtractor`（GPU なし確認用の numpy 抽出器、model_id `fake:color`）、`FakeModelIdSettings` | TE |
| `backend/tests/integration/` | GPU なしの通しテスト | TE |
| `backend/docs/setup.md`、`README.md` | セットアップ手順書、リポジトリの概要 | TE |
| `backend/app/api/*.py` | ルーター。ファイルの所有は `00-overview.md` 6節 | 各トラック |
| `backend/app/export_openapi.py` | `openapi.json` と `docs/samples/` の生成 | T0 |
| `backend/migrations/` | `NNN_<トラック>_<名前>.sql`。番号帯は T0a 8節 | 各トラック |
| `backend/openapi.json` | フロントの型生成の元 | T0（生成物） |
| `frontend/src/api/` | `client.ts`（fetch、`ApiError`、`patchSettings`）、`queries.ts`（TanStack Query）、`schema.d.ts`（`npm run gen:api` の生成物） | frontend |
| `frontend/src/features/` | 画面（library、training、inbox、history、settings）。ツリーの連動は `library/treeLogic.ts`、受信箱の操作は `inbox/useInboxActions.ts`、設定画面の対象外フォルダ欄は `settings/ExclusionsField.tsx` | frontend |
| `frontend/src/hooks/useJob.ts` | ジョブ進捗の購読（SSE、切断時はポーリング） | frontend |
| `frontend/src/components/jobProgress.ts`、`ProgressFacts.tsx` | 進捗の内訳（件数・バイト数・速度・残り時間）の表示文と表示。学習画面と受信箱の分類で共用 | frontend |
| `frontend/src/components/FolderPicker.tsx`、`folderTree.ts` | 保存先のフォルダ選択（受信箱の F）。折りたたみのツリーで、最初は最上位と第1候補の祖先だけを開く。検索中は該当するフォルダを平らに出す。表示順の計算は `folderTree.ts` | frontend |
| `frontend/src/features/training/HeadSelect.tsx` | 学習方法の選択欄（学習画面の「学習を開始」の横。入力の単位で分けた 4 つのまとまり `HEAD_GROUPS` の 12 種類：全体画像・タイル統合・パッチ・階層型実験。表示名 `HEAD_LABEL` は方式名が先頭、分類にも torch が要る方法は選択肢 `headOptionLabel` にそのことを付ける。選ぶとその場で `classifier.head` を保存）、説明 `HeadDescription`（名前・要約 `HEAD_SUMMARY`・説明・必要なもの `headNeeds` を選択欄の下に出す。既定は選択中の方法だけで、チェックボックス「説明文表示」をオンにすると全種類を並べる（選び直すとその場で保存されるので、選ぶ前に読めるようにする）。「説明文表示」は画面内の状態で保存しない。選択中でない方法を今は使えない理由は、既定の表示では理由ごとに 1 行へまとめ、全表示では方法ごとに出す。パッチを使う方法ではパッチ格子の選択欄 `PatchGridSelect`（`classifier.patch_grid`。階層型は 9 ビュー分で容量見積もり）と容量の目安、学習できない理由（`GET /api/train/heads`）も出す）、学習できない理由 `useHeadProblem`（学習画面の開始ボタンを押せなくする）、版の表示名 `headLabel`・`patchLabel` | frontend |
| `frontend/src/features/training/HistoryPruneToggle.tsx` | 学習履歴の「履歴の自動削除」のチェックボックスと説明（`training.auto_prune_history` をその場で保存。既定はオフ） | frontend |
| `frontend/src/features/training/TileToggle.tsx` | 「タイルも学習に使う」のチェックボックス（学習画面で `HeadSelect` の隣。変えるとその場で `classifier.train_with_tiles` を保存。設定画面の「詳細」の同名項目と同じ値）、常に出す説明 `TileDescription`、版の記録の表示 `tileLabel`（「タイル：あり／なし」。記録のない古い版は出さない） | frontend |
| `frontend/src/components/CancelJobButton.tsx` | ジョブの中止ボタン（学習画面・受信箱の分類）と、中止で終わったかの判定 `isCancelled` | frontend |
| `frontend/src/hooks/useResumeJobs.ts` | 起動時に `GET /api/jobs` で実行中のジョブ ID を取り直し、`GET /api/jobs/latest` の未表示の終了ジョブを完了トーストで1回知らせて `POST /api/jobs/{id}/seen` で表示済みにする（`Shell` で呼ぶ） | frontend |
| `frontend/src/components/LastJobResult.tsx` | 終わったジョブの結果欄（終了時刻、成功／失敗／中止／再起動で中断、失敗画像の一覧）。学習画面と受信箱が使う。学習画面は使用中の版を渡し、結果の版と違えば「版 N を作成した…現在は版 M を使用中」と出す | frontend |
| `frontend/src/mocks/` | `state.ts`（モックの状態とロジック。MSW に依存しない）、`handlers.ts`（MSW の薄い層） | frontend |
| `frontend/e2e/` | Playwright（モック使用）の通しテスト | frontend |
| `frontend/e2e-real/`、`playwright.real.config.ts`、`scripts/e2e-real.mjs`、`scripts/make-test-data.mjs` | 実バックエンドでの E2E（テストデータ生成、バックエンドと Vite の起動・停止、再起動後の永続化と静的配信の確認） | frontend |

## 4. 処理の流れ

**学習**
1. `POST /api/train`（`api.train.start_train`）が `check_train` で開始時の設定 `Trainer.plan()`（`TrainPlan`：学習方法・タイル・パッチ格子）を読み、学習できなければジョブを作らずに 400 `INVALID_SETTINGS`（理由は `train_problem`・`storage_problem`。画面は同じ理由を `GET /api/train/heads` で先に出す）。通れば `pipeline.jobs.make_train_job(plan)` のジョブを `JobRunner.submit("train")` に渡す
2. ジョブ：`LibraryIndex.training_samples(on_progress)`（毎回再走査。未計算の画像のハッシュを計算する。phase=scan。内訳の stage は listing（stat して一覧作成。total=0）→ hashing（total はハッシュが必要な枚数。計算済みは cached）。最後は必ず done == total）→ `FeatureStore.get_or_compute(refs, on_progress, plan.need)`（phase=extract。パッチ特徴の方法ならパッチつきの構成、`view_mvt_xy` ならタイルの座標つき。署名も `signature(plan.need)`。先にキャッシュ済みを数えて内訳の `todo` を確定し、その後に計算した枚数・失敗を数える）→ 特徴を取れた画像だけで `Trainer.fit(..., plan)`（fit・evaluate。学習方法・タイル・パッチ格子は投入時の `plan`。版の `metrics`（`head`・`train_with_tiles`・`patch_grid`）に記録し、`ModelSummary` にも出す。`patch_grid` は特徴ストアの署名が持つ、実際に使った格子。項目のない古い版は `None`）
3. `ModelStore.save` → `activate(新しい版)` → `PredictionWriter.invalidate_all()`。この順序は固定
4. result は `{model_version, n_images, n_failed, failures[≤100]}`。failures の path は正解ルートからの相対パス
5. 中止（`POST /api/jobs/{id}/cancel`）すると、次に進捗を報告したときに止まる（failed、`JOB_CANCELLED`）。計算したハッシュと特徴は残るので、次の学習は続きから計算する。版は作らない。fit・evaluate は最初からやり直す。中止で止まったジョブは `_release_on_cancel` が `FeatureStore.release()` を呼び、モデルを GPU から外す（次の計算で読み直す。分類ジョブも同じ）
- 学習前の要約は `GET /api/train/summary`（`build_train_summary`）。`LibraryIndex.summary()` だけを使い、ハッシュを計算しない。未計算の画像は `n_uncached` に数える（選択中の学習方法が要る特徴で数える。パッチ特徴の方法ならパッチつき）。`n_new_since_last` は前回の枚数との差による近似

**分類**
1. `POST /api/classify`（`start_classify`）は `usable_model()` で使用中の版を確かめ、ない・`is_usable` が偽なら 409 `MODEL_NOT_READY`（ジョブを投入しない）
2. ジョブ：版の取り直し → 版の要る特徴 `bundle_need(bundle.metrics)`（設定ではなく版の記録で決める。パッチ格子も版の値）→ `PredictionWriter.prune(InboxIndex.active_item_ids())` → `InboxIndex.pending(item_ids)` → 64 枚ごとに `get_or_compute(refs, ..., need)` → `Predictor.predict` → `PredictionWriter.put` → `InboxIndex.mark_predicted`（phase は extract・predict。内訳は塊ごとの値を `_add_detail` で足して報告する）。途中で失敗しても済んだぶんは残る
3. result は `{n_classified, n_failed, failures}`

**保存と取り消し**
1. `POST /api/items/actions`（TD）が `move_without_overwrite` で移動し、`operations` に記録する。受信箱の行は moved になる
2. `POST /api/operations/{id}/undo` が temp へ戻し、同じ `item_id` を復元する。`PredictionReader.get_many` に結果があれば元の状態、なければ unclassified
3. 保存した画像は、次の学習の `training_samples()` に入る

**分類結果の無効化**
- 学習後と版の切り替え（`POST /api/models/{v}/activate` で使用中が変わったとき）に `invalidate_all()` が走る。受信箱にない項目の結果を消し、残りを `stale=1` にし、`InboxIndex.reset_predictions()` で predicted・held(auto) を unclassified に戻す

**配線**
- `build_container(config_path)`：`ConfigSettings` → `Database`＋migrate → `LocalPathGuard` → `SqliteJobRunner` → `CachedFeatureStore`（既定の構成。パッチつきの構成は need で指定されたときに作る）→ `SklearnTrainer`・`SqliteModelStore(feature_store.signature)`・`SklearnPredictor` → `LibraryStore`・`InboxStore` → `SqlitePredictionStore`
- `DINO_SEPARATOR_FAKE_FEATURES=1` のときは、`FakeModelIdSettings` で包んだ設定と `ColorExtractor` を `CachedFeatureStore` に注入する（GPU なしで分類が意味を持つ）

## 5. スレッド規約

- API の関数は同期 `def`（FastAPI のスレッドプールで動く）
- DB 接続は操作ごとに開く（`Database` が `check_same_thread=False`、WAL、`foreign_keys=ON` で開く）。接続をスレッド間で共有しない
- `Database.transaction()` は `BEGIN IMMEDIATE`
- 書き込みトランザクションの中で重い処理（ハッシュ・画像ヘッダー読み込み）をしない。`InboxStore.sync` は計算を外で済ませ、短いトランザクションで反映する。接続の busy timeout は 30 秒（`Database(busy_timeout=)`）。`SqliteJobRunner` は実行中の進捗・状態保存の失敗でジョブを落とさず（`_save_quietly`）、`submit` は保存に失敗したら `_active` から外して例外を返す
- フロントの受信箱は全ページを先に読み込み、描画だけを仮想化する（`@tanstack/react-virtual`）。選択とカーソルは DOM のフォーカスではなく ID で Zustand に持つ（仮想化で DOM が消えるため）
- ジョブは kind を問わず `SqliteJobRunner` のワーカースレッド1本で直列に実行する（GPU を同時に使わないため）。`submit` は同じ kind が queued・running なら既存 ID を返す。進捗はメモリが正で、DB へは 1 秒に 1 回だけ書く。生成時に queued・running の行を failed（JOB_FAILED）にする
- 特徴抽出（`CachedFeatureStore._run`）だけは、画像の読み込みと前処理（`_prepare`）を内部の `ThreadPoolExecutor`（`default_workers()`＝最大4本、名前は `preprocess`）で並べ、次のチャンクを投入してから今のチャンクを推論する（CPU の前処理と GPU の推論を重ねる）。先読みは1チャンクまで（ビューは1枚で数十 MB の float32）。結果は投入順に受け取り、推論・`_save`・件数・`report()` はジョブスレッドに残す。`_prepare` は DB・Settings に触れない（パラメータは呼び出し前に読んで渡す）。抜けるときは中止でも `shutdown(wait=True, cancel_futures=True)` で待ちを捨てる
- パッチ特徴のヘッドの学習（`patch_heads._load_ahead`）は、次のバッチの読み込み（`pad_patches`）だけを `ThreadPoolExecutor` 1本（名前は `patch-load`）で先に行う。先読みは1バッチ。GPU への転送と学習はジョブスレッドに残す
- 階層型ヘッドの学習と推論では公開入口で各ビューの特徴を検証し、複数バッチがあれば `hierarchical._load_ahead` が次の1バッチのメモリマップ読み込みとパディングを先に行う。有効ビューの添字も CPU で決める。CUDA への転送にはピン留めメモリを使い、CUDA がネイティブで対応する場合は演算に bfloat16 の自動混合精度を使う。計算と CUDA への転送は呼び出し元スレッドで行う
- 中止は協調的に行う。`SqliteJobRunner.cancel` は queued ならその場で failed にし（ワーカーは取り出したときに飛ばす）、running なら `cancel_requested` を立て、`on_progress` の中で `AppError(JOB_CANCELLED)` を送出する。ジョブ関数に中止の確認を書かない。止まるまでの遅れは進捗の報告の間隔（scan は `REPORT_SECONDS`、extract は1バッチ、fit は1ステップ）
- ジョブ関数は `ProgressFn` を呼ぶだけでよい。内訳（`ProgressDetail`）は任意で、速度・残り時間は `SqliteJobRunner` の `_RateMeter` が直近 `RATE_WINDOW_SEC` 秒から出す（量が増え始めてから測るので、モデルの読み込みは入らない。基準（bytes・todo・work・done）が変わるか量が減ると測り直す。速度は計算した量だけで測り、キャッシュ済みは入れない。todo のない分類は残りの全枚数で見積もるので、キャッシュ済みが残っていれば長めに出る）。内訳はメモリだけに持ち、DB に書かない。`AppError` はそのコード、他の例外は JOB_FAILED としてジョブに記録される
- SSE（`GET /api/jobs/{id}/events`）だけは `async def`。`runner.get` をスレッド経由で 200ms 間隔に読み、終了状態を送って閉じる。SSE のルートで同期 DB を直接呼ばない

## 6. 改修レシピ

| やりたいこと | 触る場所（順に） | 注意・テスト |
|---|---|---|
| 外部 API の形を変える | `contracts/api_models.py` → 該当 `api/*.py` → `uv run python -m app.export_openapi` → フロントの型再生成 | フロント担当と合意が必要。`tests/unit/t0` がサンプルの存在を確認する |
| インターフェースを変える | `contracts/interfaces.py` → `fakes/` → 実装トラック → T0a 4節 | フェイクと実装を同じコミットで直す |
| 前処理パラメータなど、特徴の署名に関わる設定を足す | `contracts/types.py` の `FeatureSignature` → `ml/features.py` の `signature()`・キャッシュ鍵 → `ml/model_store.py` の保存と `is_usable` | `tests/integration` の「設定変更で使用不可」を確認。抽出器の出力（`DinoExtractor(output=)`）は `CachedFeatureStore(output_mode=)` 経由で署名に入る。既定（concat）は文字列を変えず、既存のキャッシュ・モデルを無効にしない。まだ設定（config.toml）・API には出していない（V2 の結果次第） |
| 実装を差し替える | `main.build_container()`（実物）と、必要なら `build_fake_container()` | ルーターが要求ごとに組み立てるサービス（TD）と、Container の実体が同じ DB を見ること |
| API の変更をフロントに反映する | `cd frontend && npm run gen:api` → `npm run typecheck` → `src/mocks/state.ts` のモック応答 | モックと実 API の両方で確かめる |
| 学習方法を足す・MLP の構造や学習の定数を変える | `ml/mlp_head.py`（定数・`_build`・`MlpHead.proba`）→ `ml/trainer.py` の `HEADS`・`_fit_*` → `contracts/api_models.py` の `HeadName` → 特別な特徴が要るなら `contracts/types.py` の `VIEW_HEADS`・`BOX_HEADS`・`PATCH_HEADS` → フロントの `HeadSelect.tsx`（`HEAD_LABEL`・`HEAD_DESCRIPTION`・`HEAD_GROUPS`・`headNeeds`）と `mocks/state.ts` の `HEAD_NAMES` | 構造を変えたら numpy の `proba` と torch の順伝播を揃える（`test_numpy_proba_matches_torch`）。`MlpHead` の項目を変えると既存の版が読めなくなる。定数を変えたら実データで正解率・該当なし検出率・保留率を測り直す（`measurements.md` 3 節） |
| 分類ヘッドの種別を足す（アーキテクチャ比較） | `ml/heads.py` に `ClassifierHead` 実装 → `ClassifierArtifact` の `head`・`head_config`・`feature_format` に記録 → `ClassifierArtifact.image_head()` と `trainer.HEADS`・`_fit_*` → `SklearnPredictor.predict` の分岐 → `HeadName`（`contracts/api_models.py`） | 画像単位の確率は `predict_images` 経由にして学習の評価と推論で共有する。`view_proba` を出さないヘッドは混在の疑いを判定しない。新しい特徴を使うなら `feature_format` を宣言し、`FeatureNeed` に項目を足して特徴ストアが渡せるようにし（`PROVIDED_FEATURES`）、`TrainPlan.need`・`bundle_need`・`head_input` も直す。成果物の項目は追加のみ・既定値つき（旧版が読めること）。`HeadKind` は `HeadName` と同じ（設定で選べる種類と版に記録する種類を一致させる）。`contracts/types.py` の集合と `trainer.HEADS` の一致は `test_head_selection.py`。推論に torch を使うなら `TORCH_INFERENCE_HEADS` に足す。`tests/unit/tc/test_heads.py`、`test_view_heads.py` |
| パッチ特徴のヘッドの構造を変える | `ml/patch_heads.py` の `_net`（学習と推論で共用）→ 定数・`patch_config` | 推論も torch（eval モード・inference_mode、CUDA があれば GPU）。`_net` の引数・層の名前を変えると、既存の成果物の state_dict が読めなくなる。埋め草はマスクで外す（`test_padding_and_batching_do_not_change_prediction`）。定数を変えたら `eval_configs.patch_heads.json` で全体画像だけの MLP とタイルありの MLP と同じ画像・分割で測り直す |
| パッチ格子の保存・縮小の規則を変える | `ml/features.py` の `pool_grid`・`patch_params`（署名に入る文字列）・`_save`・`_load`、容量の見積もり（`pipeline/jobs.py` の `patch_bytes_per_image`、フロントの `patchBytes`） | 規則を変えたら `patch_params` の文字列も変えて古いキャッシュと分ける。既定の構成（`patch_grid=None`）の署名は変えない（`test_patch_cache_is_separate_memory_mapped_and_whole_image_only`） |
| タイル統合ヘッドの構造を変える | `ml/view_heads.py` の torch（`_net`）と numpy（`ViewHeadWeights.image_proba`）の両方 → `to_weights` と逆向きの `from_weights` | 両方の式を揃える（`test_numpy_forward_matches_torch_with_padding`、mvt の推論は `test_mvt_inference_uses_torch_and_matches_numpy`）。`_net` のパラメータを足したら `from_weights` にも足す（`load_state_dict(strict=True)` が過不足を例外にする）。`ViewHeadWeights` の項目は追加のみ・既定値つき（旧版が読めること）。埋め草はマスクで標準化の統計・統合・キーから外す（`test_padding_and_batching_do_not_change_prediction`）。定数を変えたら `eval_configs.py` で現行 MLP と同じ画像・分割で測り直す |
| 設定の比較実験を記録する | `scripts/eval_configs.py`（実行ごとに `work-dir/eval_runs/<時刻>.json`） | 画像集合の識別子・分割（層化 K 分割、シード）・設定・結果を残す。記録は新規作成のみ（上書きしない）。作業 `data_dir` は本番と別 |
| テーブルを足す | 自トラックの番号帯で `migrations/NNN_<トラック>_*.sql` を追加 | 適用済みのファイルは書き換えない |

## 7. テスト対応表

| テスト | 守るもの |
|---|---|
| `tests/unit/t0/test_contracts_smoke.py` | フェイク構成で全 API が応答する、エラー形式 `{code, message}`、マイグレーションの順序と冪等性 |
| `tests/unit/td/test_maintenance.py` | 掃除の対象と残すもの（受信箱・直近の操作のサムネイル、新しいジョブ、images の既定）、`--dry-run`、data_dir 外・リンクを消さない |
| `tests/unit/ta/test_config.py` | config.toml のコメント保持、手編集の反映、不正時の起動停止、.bak、PUT の検証、設定 API からの除外の変更と拒否（隠しフォルダ・temp） |
| `tests/unit/ta/test_paths.py` | `..`・絶対パス・Windows 形式による脱出の拒否、正解ルートの外を指すリンクを通す（temp・上位を指すリンクと temp 側のリンクは拒否）、フォルダ名の検証 |
| `tests/unit/ta/test_jobs.py` | 直列実行、失敗の記録、再起動時の後始末、重複投入、速度・残り時間（立ち上がりとキャッシュ済みを除く）、中止（実行中・待機中・終了後） |
| `tests/unit/tb/test_preprocess.py` | 縦長・横長・正方形・極端な比率・小画像・透過・白黒・EXIF で、16 の倍数と比率の維持、タイルの被覆 |
| `tests/unit/tb/test_features.py` | 2回目に計算しない、署名やパラメータ変更で再計算、移動・改名で再計算しない、OOM と壊れた画像で止まらない、進捗の内訳（キャッシュ済み・計算・失敗、todo が計算の前に出る）、前処理のスレッド数を変えても特徴・失敗・進捗の列が同じ、中止で前処理のスレッドが残らない |
| `tests/unit/tb/test_local_model.py` | パス指定の読み込み（小さな DINOv3 を CPU で）、次元と L2 正規化、close 後に読み直す、前処理設定なしの既定値、フォルダ・config・重みがない場合のエラー、識別子とキャッシュ、`embed_tokens` の非正方形の格子（レジスター除外、格子の平均がパッチ平均と一致、CLS が cls 出力と一致） |
| `tests/unit/tb/test_dino_gpu.py`（gpu） | 実モデルの出力が L2 正規化され、同じ画像で同じ結果になる |
| `tests/unit/td/test_files_safety.py` | 上書きしない・連番、範囲外の保存先の拒否、別ドライブ移動、取り消しの正常系と失敗系、削除箇所が1つだけであること、リンク先のフォルダへの保存と取り消し（学習にリンク名で1回だけ出て再ハッシュしない）、temp を指すリンクへの保存の拒否 |
| `tests/unit/td/test_library.py` | 走査（多階層・壊れた画像・隠しファイル・日本語名）、除外の継承、該当なし保存先の除外、保存した画像が次の学習用サンプルに入る、中断した走査のハッシュが残る、同時の走査で二重に計算しない、ツリー・要約がファイルを開かずロックで待たない、phase=scan の進捗、正解ルートを切り替えて戻してもハッシュを再計算しない、除外フォルダの中身を学習の走査で読まない（ツリーには出る）、走査の進捗（一覧作成 → ハッシュ計算、最後に done == total、計算済み・失敗・バイト数）、正解ルートの外を指すリンクを辿る（同じ先・上位・temp・中を指すリンクは辿らない） |
| `tests/unit/td/test_inbox_images.py` | アップロード（連番・形式不一致・上限超過）、一覧の絞り込み、サムネイル |
| `tests/unit/td/test_library_thumb.py` | 正解ルートのサムネイル API：学習対象だけ返す、ルート外・直下・隠し・除外・消えた画像は 404、移動後は新しい場所で返す |
| `tests/unit/tc/test_mlp_head.py`（torch がなければ飛ばす。CI では走らない） | MLP の学習と予測（内訳 score = score1 × score2、予測時に第2段を切ると分類対象単位）、numpy の `proba` と torch の一致、タイルなしで学習した版は推論でタイルを混ぜない、torch なしでは `JOB_FAILED`、学習方法の項目がない古い成果物を2段階判定（`logreg`）として読む |
| `tests/unit/tc/test_view_heads.py`（torch がなければ飛ばす） | タイル統合ヘッドの numpy と torch の順伝播の一致（埋め草つき、タイル 0〜8 枚）、mvt の推論が torch で numpy と一致し、組み直したモジュールを pickle に入れない（GPU 版は `gpu` マーカー）、torch を import できなければ mvt は `MODEL_NOT_READY`（mean・attn は動く）、埋め草の中身・同時に予測する相手で結果が変わらない、`with_tiles` が偽なら全体だけ、座標つきは座標なしの入力を `MODEL_NOT_READY`、座標が `tile_boxes` の格子と一致、座標つきの学習（横長・縦長・タイルなしの実ファイル、格子と特徴のタイル枚数の不一致で `JOB_FAILED`）、学習 → 成果物 → 予測の往復（混在の疑いを出さない、更新回数の記録）、`HeadKind` と `trainer.HEADS` の一致、特徴ストアが付けた座標（`tile_boxes`）での `SklearnPredictor` の分類 |
| `tests/unit/tb/test_patch_features.py` | パッチ格子の縮小（拡大しない・行優先の並び・torch の adaptive_avg_pool2d と一致・従来のループと float16 変換後まで一致）、パッチつきの構成のキャッシュが既定と分かれる・全体の特徴は既定と同じ・タイルを作らない・メモリマップで読む・2回目は計算しない・格子のファイルが消えたら計算し直す、掃除が格子のファイルも扱う、既定の構成の署名が変わらずパッチを書かない・need のパッチ格子で抽出器を共有した別の構成になる・画像の大きさから座標を付ける・大きさのない古いキャッシュに座標が要るときだけヘッダーから補う（再抽出しない。読めない画像は失敗） |
| `tests/unit/tc/test_patch_heads.py`（torch がなければ飛ばす） | パッチ特徴のヘッドの推論（成果物から組み立て直したモデルが元のモデルと一致、eval モード、CUDA がなければ CPU）、埋め草の中身・同時に予測する相手で結果が変わらない、パッチを float16 のまま送っても float32 と学習結果が一致、先読みがバッチの順を保ち読み込みの例外を送出する、パッチのない入力は `MODEL_NOT_READY`、学習 → 成果物（種別・設定・更新回数）、`metrics.patch_grid` に署名の格子が入る、`SklearnPredictor` はパッチつきの特徴で分類し、パッチのない特徴では `MODEL_NOT_READY`、タイルあり・パッチなしの学習は `JOB_FAILED` |
| `tests/unit/tc/test_hierarchical.py`（torch がなければ飛ばす） | 実験用の全ビュー特徴のキャッシュ分離・復元、局所トークン数とビュー統合のマスク、各ビューの抽出と学習、先読みの順序と終了処理、入口での検証、CUDA メモリ不足から CPU への切り替え、CUDA での bfloat16・float32 計算 |
| `tests/unit/tc/test_heads.py` | ヘッドの画像単位確率が移行前の計算（行ごとの proba → 混ぜる）と一致（タイルあり・なし）、混在判定の定義（ビュー別なし・タイル1枚・確信なし）、新項目のない版が同じ結果で読める、特徴形式の不一致・未知のヘッド種別が `MODEL_NOT_READY` |
| `tests/unit/tc/test_tc.py` | 合成データでの正解率、版ごとのタイル学習の記録（`metrics`・`ModelSummary` の `train_with_tiles`、項目のない古い版は `None`）、cv_results.json の保存と `cv-results` API（絞り込み・並び順・ページング・古い版）、サブフォルダが独立した候補になる、少数クラスの k 近傍法、unknown・mixed、再現性、版管理（既定では版を消さない。自動削除がオンのときだけ古い版を消す） |
| `tests/unit/tc/test_head_selection.py` | `HeadName` と契約の集合（`VIEW_HEADS`・`BOX_HEADS`・`PATCH_HEADS`）と ml の種別の一致、`TrainPlan.need`・`bundle_need`、`train_problem`（torch・タイルとの組み合わせ）、`is_usable` が版の要る特徴の署名と比べ設定に左右されない・格子の記録がない版と未知の種別は使えない・torch がなければ推論に torch を使う版だけ使えない |
| `tests/integration/test_head_selection_e2e.py`（torch がなければ飛ばす） | 本番の経路（HTTP → 特徴ストア → 学習 → 版 → 分類）で `patch_xattn`（選んだときだけパッチを保存、`n_uncached` がパッチつきで数える、受信箱もパッチつきで抽出、設定の格子・学習方法を変えても版の格子で分類、版の切り替え）と `view_mvt_xy`（座標つきで分類）が動く、学習できない組み合わせはジョブを作らずに 400 |
| `tests/integration/test_pipeline_e2e.py` | 除外 → 学習 → アップロード → 分類 → 保存 → 再学習、キャッシュの再利用、stale と再分類、版の切り替え、取り消し後の再分類、設定変更で使用不可、MODEL_NOT_READY、応答の型、学習ジョブの進捗が scan → extract の順で内訳が合う、実行中のジョブの一覧 API、ハッシュ計算中の中止で計算済みのハッシュが残り版を作らず、モデルを外す |
| `frontend/src/**/*.test.ts(x)` | 学習方法の選択欄（9 種類の名前は方式名が先頭で仮の名前を使わない、分類にも torch が要る方法の注記、まとまりの見出しが入力の単位、説明は既定で選択中の方法だけ・選び直すと切り替わる・「説明文表示」で全方法、使えない理由を既定では理由ごとにまとめる、選ぶと `classifier.head` を保存、パッチを使う方法ではパッチ格子の欄と容量の目安・選ぶと `classifier.patch_grid` を保存、学習できない理由、学習中は無効、古い版の表示名）、「タイルも学習に使う」（変えると `classifier.train_with_tiles` を保存、学習中は無効、記録のない古い版は表示しない）、学習結果の文（版を切り替えた後は現在使用中の版を出す）、「履歴の自動削除」（既定はオフ、変えると `training.auto_prune_history` を保存）、混同行列のセル選択（画像一覧・古い版の案内・見つからない・0 件のセル）、設定画面の対象外フォルダ欄の追加・削除、進捗の内訳の表示文、ツリーのチェック連動、ライブラリ読込み中の不定進捗と経過秒、選択状態、キー割り当て、グリッド移動、保留率の目安、設定エラーの分解、画像の URL が中身のハッシュで変わる、保存先選択のツリーの開閉（▶ で保存しない、→ ← の開閉と親への移動、第1候補の祖先を開く、検索で閉じたフォルダも出る）、学習警告の集約 |
| `frontend/e2e/flow.spec.ts` | 除外設定 → 学習 → アップロード → 分類 → 保存 → 取り消し、パッチを使う学習方法の選択（パッチ格子、タイルと合わなければ開始できない、版の記録の表示）（モック） |
| `frontend/e2e-real/flow.spec.ts` | 実バックエンドで、上の流れに加えて該当なし保存と取り消し、ファイルが実際に移動・復元されること |
| `frontend/e2e-real/persist.spec.ts` | バックエンドの再起動後も配色・除外・該当なし保存先が config.toml に残り、`/` の静的配信で画面に反映される |
| `tests/unit/ta/test_app.py` | SSE の途中接続と終了、エラー形式、開発時 CORS と静的配信、Host/Origin 検証 |

## 8. 落とし穴

- Host/Origin 検証（`app/security.py`）は最外殻ミドルウェア。Vite プロキシは `changeOrigin: false` で Host を `localhost:5173` のまま転送するため、開発時は DEV_ORIGINS の host:port も許可する。Origin 無しの要求（curl・TestClient）は通す。TestClient 既定の `testserver` は常に許可
- `ModelStore.list` は組み込みの `list` と名前が衝突するため、型注釈は `builtins.list` を使う
- ルーターは `APIRouter(prefix="/api", generate_unique_id_function=unique_id)` で作る。operationId が関数名になり、フロントの生成型名に使われるため、関数名を変えるとフロントが壊れる
- torch と transformers は依存グループ `ml`。関数の中で遅延 import し、GPU のない CI（`uv sync --no-group ml`）でも単体テストが通るようにする
- `docs/samples/` は手書きではなく `collect_samples()` が実際の応答から作る。API を変えたら再生成する
- 分類結果の内訳（`Candidate.score1/score2/stage2_method`、`Prediction.detail`）は `rank_destinations` と `SklearnPredictor.predict` が返し、`predictions.detail` 列（510 番）と候補 JSON に保存する。追加項目は既定 None で、古い行・古い `model.joblib` を読める。`ClassifierArtifact.ref_sha/ref_dest`（ref の行→画像・振り分け先）がない古い版では「似ている学習画像」が空になる。学習画像のサムネイルは `GET /api/library-images/{sha256}/thumb`（`LibraryStore.locate_training_image` が images テーブルから、除外・隠し・未知フォルダ以外の現在地を引く。分類の「似ている学習画像」と CV 結果で共用）
- `FakePredictionStore` は Reader と Writer を兼ねる。同じ実体を Container の両方に入れる
- `PUT /api/settings` の本文は `SettingsBody`（`settings` で包まない）。応答は `{settings, config_path, warnings, requires_reextract}`

- `config.toml` を読み書きするのは `ConfigSettings` だけ。他トラックは `Settings` のプロパティを都度参照し、値を保持しない（手での編集の反映が遅れるため）
- 稼働中の不正な手編集は直前の有効値を使い続け、`GET /api/settings` の warnings に出す。起動時の不正は `ConfigError` で止める。ただし正解ルート・temp の不在は止めずに warnings に出す（初回起動で UI から設定できるようにするため）
- 設定 API の `paths` は config.toml の文字列そのまま（`./data` など）。`Settings` のプロパティは config.toml のあるフォルダ基準の絶対パス
- config.toml のパスは Windows 形式（`D:\x`、`D:/x`）でも書ける。Windows 以外では `config.translate_windows_path` が `/mnt/<ドライブ>/x` に読み替える（基点は `DINO_SEPARATOR_WSL_MOUNT_ROOT`、既定 `/mnt`）。`D:`・`D:x`・UNC は不正として warnings／INVALID_SETTINGS。API の応答と config.toml には入力した文字列が残る
- PUT で存在しないフォルダを拒否するのは、値が変わった項目だけ（`_path_warnings(body, only=changed)`）。変わっていない項目の不在は warnings で返す（初回起動で既定の正解ルート・temp がなくても、他の項目を保存できるように）
- INVALID_SETTINGS の message と warnings は、要素ごとに `[section.key]` を先頭に付け、`; ` で区切る。フロントの `features/settings/issues.ts` の `parseIssues` がこれを分解し、該当する欄の下に出す。形式を変えると欄の下に出なくなる
- 学習の警告（`TrainWarning`）は画面で種類・フォルダごとに集約する（`features/training/WarningSummary.tsx`）。学習器（`ml/trainer.py` の `_prepare`）の英語メッセージは `describe` の正規表現で日本語に置き換えるため、文言を変えたら両方を直す（合わないと英語のまま出る）。`FEW_IMAGES` の後半は学習方法で変わる（2段階判定：`stage2 uses kNN`、MLP：`accuracy may be low`）
- 画面の文言は、開発の経緯を知らない人が読んで分かる名前にする。「従来の方法」「新方式」のように以前との比較でしか意味が取れない呼び方を選択肢・ラベルに使わない。学習方法の表示名はモデルの方式名（MLP、Transformer など）を先頭に出して判別できるようにし（オーナーの方針）、方式名だけでは分からないので、中身の要約・違い・選ぶ目安を名前の下に出す（既定は選択中の方法だけ、「説明文表示」で全方法。全方法を常に出すと長いのでオーナーの要望で切り替えにした）。略称は説明の中で補う（例：`HeadSelect.tsx` の `HEAD_LABEL`・`HEAD_SUMMARY`・`HEAD_DESCRIPTION`）。表示名の層の数は `ml/view_heads.py` の `LAYERS`・`ml/patch_heads.py` の `PATCH_KINDS` と揃え、変えたら表示名も直す
- 評価結果の分類対象表は `features/training/TargetTable.tsx`。`targetRows.ts` が `stage1.per_target` に `stage2`・`class_counts` を結合する。古い版の `meta.json` には両方無いことがあるので null 前提で扱う。少数印の `min_class_size` は現在の設定値で、学習時の値ではない
- しきい値カード（`TrainingPage.tsx` の `Thresholds`）は `metrics.cv_scores` を `training/histogram.ts`（純粋関数）で集計し `ThresholdChart.tsx`（SVG）に描く。保留判定は `holdRate` と同じ「値 < しきい値」で揃える。`unknown_detection` の検出率は学習時のしきい値で計算済みの値で、スライダーには追従しない（画面に注記）
- テストで `ConfigSettings` を使うときは `check_interval=0` にする（既定は stat を 1 秒間隔に間引くため、直後の手編集が見えない）
- `LocalPathGuard` は Linux 上でも Windows 形式（`C:\`、`\\server`、バックスラッシュ）と `..` を含む成分を拒否し、resolve 後に root 配下かを確かめる。`FakePathGuard` はフォルダ名を strip して返すが、実物は前後の空白を INVALID_NAME で拒否する
- 静的配信は `frontend/dist/index.html` があるときだけ有効。`/api/*` の未知のパスは JSON の NOT_FOUND を返す

- 前処理の実装を変えたら `features.PREPROCESS_VERSION` を上げる。上げないと古いキャッシュが使われる
- `ml/preprocess.py` の関数は前処理のスレッドから並列に呼ばれる。モジュールの状態を持たせない（PIL の画像は呼び出しごとに別）。速くするために `Image.draft`・GPU でのリサイズ・補間の変更を入れると出力が変わり、`PREPROCESS_VERSION` を上げて全件を再計算することになる
- 特徴キャッシュの鍵は sha256＋model_id＋前処理版＋前処理パラメータ（長辺・重なり・短辺下限）。パスは鍵に含めない（移動・改名で再計算しない）。実体は `<data_dir>/features/<鍵ハッシュ>/<sha256>.npz`
- torch・transformers をモジュールの先頭で import しない（`uv sync --no-group ml` の環境で単体テストが壊れる）。テストは numpy のダミー抽出器を注入する
- DINOv3 の出力は [CLS, レジスター（`config.num_register_tokens` 個）, パッチ…]。パッチ平均はレジスターを除いて取る
- VRAM 不足は `ExtractorOOM` に変換し、バッチを半分にして再試行する。バッチ 1 でも失敗した画像は `FeatureResult.failures` に入る。一方、重みが取得できない `ModelLoadError` は `get_or_compute` から送出する（全画像が失敗扱いになって原因が見えなくなるのを避けるため）。ジョブでは JOB_FAILED になる
- DINOv3 の重みは gated。Hugging Face で利用申請が承認されていないと 403 になる
- CUDA の推論は bf16（非対応の GPU では fp32）。fp16 は DINOv3 ViT-L で活性値が溢れ、出力がすべて NaN になる（ADR-002 の改訂）。dtype は `extractor.pick_dtype` で決める
- 特徴に NaN・Inf がある画像は `failures` に入れ、キャッシュに書かない。推論の方法を変えたら `PREPROCESS_VERSION` を上げる（2 で bf16 に変更）
- モデルの識別子は `features.model_identity(settings)` の1か所で決める。`model_path` があれば `local:<絶対パス>`、なければ `model_id`。署名・キャッシュ鍵・抽出器の作り直しの判定はすべてこれを使う。フォルダを移動すると別モデル扱いになる
- `model_path` のフォルダの `preprocessor_config.json` は JSON を直接読む（最小の設定ファイルでは `AutoImageProcessor` が失敗するため）。ファイルがなければ ImageNet の値を使う
- 掃除は `python -m app.maintenance prune` に一本化（thumbs・`models/_tmp`・jobs・images・features）。モデル識別子は config.toml から `model_identity` で読むため手入力は不要。直接 `app.ml.features prune --model-id` を使う場合は識別子を渡す（`model_path` 使用時は `local:<絶対パス>`）。通常の ID を渡すと、パス指定のキャッシュがすべて未使用として消える
- 掃除はサーバー停止中に実行する（実行中の `fit` の一時フォルダやサムネイルを消す恐れがある）。images の行は既定では消さない（正解ルートを戻したときの再ハッシュを避ける）。`--images-outside-root` を付けたときだけ正解ルート外の行を消す

- ユーザーのファイルを消すのは `fsops.remove_file_safely` だけ（自分で予約したファイルの片付けと、別ドライブ移動で元と複製の sha256 が一致した場合の元ファイル）。移動は `move_without_overwrite` に集約。削除を足すと `test_only_one_function_deletes_files`（ast による静的検査）が落ちる
- 保存先の名前は O_EXCL で予約してから使う。「存在確認してから作る」書き方に変えない（競合で上書きが起きる）
- 移動済みの受信箱の行（`moved=1`）は消さず、取り消しで同じ `item_id` に戻す。`path` の一意性は `moved=0` の行だけ（部分一意インデックス）
- temp の同期は一覧・`pending`・移動・取り消しの開始時に行う。temp が存在しないときは同期しない（ドライブ未接続で受信箱を消さないため）
- 画像の API（`/api/images/{id}/thumb`・`full`）は `Cache-Control: max-age=3600` で返す。temp で同じ名前のまま中身が変わると、同期は同じ `item_id` の行を更新するので、URL が同じままだとブラウザは古い画像を出し続ける。フロントは必ず `imageUrl.thumb(item)`・`imageUrl.full(item)` を使い、`InboxItem.sha256` を `?v=` に付ける（項目 ID だけで URL を組み立てない）
- 同期・移動・取り消し・アップロードはプロセス内の `FILE_LOCK`（RLock）で直列化する。複数プロセスでの起動は想定しない
- TD のルーターは `Container.inbox_index` を使わず、要求ごとに `InboxStore` を組み立てる。配線では同じ DB を共有する `InboxStore` を `inbox_index` に入れる（別の実体を入れると状態がずれる）
- 正解ルート内の該当なし保存先は、ツリーで配下すべてに `is_unknown_dest` を付け、学習・候補・合計から常に除く。正解ルート外なら `images` に登録しない
- temp は正解ルートの配下に置いてよい。`LibraryStore.scan` は temp の中に入らないので、temp の画像は学習・ツリー・候補・枚数に出ない（T0a 11節）。temp の中にはフォルダを作れず、temp への保存も拒否する
- 走査は隠しファイル・隠しフォルダを除く。ファイルへのリンクは辿らない。ディレクトリへのリンクは、リンク先が正解ルートの外なら正解ルートの一部として辿る（Windows 側のシンボリックリンク・ジャンクションで別の場所のフォルダを足す使い方。`.lnk` のショートカットは対象外）。判定は `PathGuard.link_target_ok`：正解ルートと重なる先（中なら二重計上、上位ならループ）、temp・該当なし保存先と重なる先は辿らない。`_walk` は実フォルダを列挙し終えてからリンクを相対パスの順に辿り、辿り済みの先と重なるリンク（同じ先への2本目）を飛ばす（並列の順序で結果が変わらないように）
- リンク経由のパスは、走査・保存（`operations.save`）・`images.path`・`operations.dest_abs` のどれでも**リンクを解決しない形**（正解ルート/リンク名/...）で持つ。`resolve()` は安全確認だけに使う。実体パスで書くと走査の `known` に当たらず、再ハッシュ・行の重複・消えない行になる。取り消しと画像の参照は `_recorded_dir_ok` で、記録したフォルダが `resolve_library` を通して同じパスになるかを確かめる
- リンク先へ保存すると、ファイルは正解ルートの外（別ドライブ・同期フォルダ）へ実際に移動する。別ドライブは `move_without_overwrite` の複製＋検証で動く
- フォルダ作成は親が無ければ NOT_FOUND（上位を作らない）
- 走査は2種類。軽い走査（`scan()`。ツリー・`summary`）はフォルダを `WALK_WORKERS` 本で並列に列挙するだけで、ファイルを開かず stat もしない（9P 越しの E: で 9.6 万枚が stat ありで 98 秒、なしで 15 秒、8 並列で 4 秒）。sha256 は images テーブルの値をパスで引く。重い走査（`scan(hash_missing=True)`。`training_samples` だけ）は stat して未計算・変更済みの画像のハッシュを計算する（初回は大きなライブラリで数十分）。重い走査は除外フォルダと正解ルート内の該当なし保存先に入らない（`_walk(skip=...)`。ファイルを読まない）。軽い走査は除外フォルダも列挙する（ツリーで除外を外せるように）。HTTP 要求の中で重い走査を呼ばない
- 特徴抽出の進捗の done は、キャッシュ済みの画像のぶんだけ最初に一気に進む（仕様）。残り時間は内訳の todo（計算が必要な枚数）と直近の速度から出すので、キャッシュ済みは入らない
- フロントのジョブ ID は Zustand（メモリ）にだけ持つ。再読み込み後は `useResumeJobs` が `GET /api/jobs` から取り直す。終わったジョブは `GET /api/jobs/latest?kind=` で取り、表示済みかどうかは `jobs.seen_at`（サーバー側。localStorage には持たない）で判定する。`useJob` が画面で終了を見たときも `seen` を付けるので、同じトーストが再読み込みで二度出ない。サーバー再起動による中断（`interrupted by server restart`）も `failed` の終了ジョブとして同じ場所に出る。モックは `?mock_finished=1` で未表示の終了ジョブを持って起動する
- 中止以外の終わり方（成功・失敗）ではモデルを GPU に残す（次の分類を速くするため）。VRAM を返すのは中止したときと、モデル識別子が変わったときだけ
- 進捗の報告から `AppError(JOB_CANCELLED)` が送出される。`on_progress` の呼び出しを広い `except Exception` で囲まない（中止が握りつぶされる）。後始末が要る場所は送出の前に書き込む（`_hash_scan` は報告で例外が出たら計算済みのハッシュを書いてから送出し直す）
- `ProgressFn` の引数は位置専用の Protocol。ラッパーを書くときは4番目の `detail` を受けて渡す（3引数の関数を渡すと、内訳を送る側で TypeError になる。mypy は app だけを見るので、テストのラムダは `lambda *a:` などにする）
- 軽い走査では、壊れた画像も拡張子で数え（`unreadable` に出るのはフォルダの読み込み失敗だけ）、重複の警告はハッシュ計算済みの画像だけで判定する。壊れた画像は学習時に外れる
- 重い走査は、計算したハッシュを `FLUSH_EVERY` 件か `FLUSH_SECONDS` 秒ごとに images へ書く。中断しても次は続きから計算する。消えた画像の行を消すのは最後まで終えたときだけで、消すのは今の正解ルートの配下の行だけ（`_stale_rows`。配下の判定は `Path.is_relative_to`）。正解ルートの外の行と、入らなかったフォルダ（除外・該当なし保存先）の行は残すので、正解ルートを戻したり除外を外したりしても再計算しない。代わりに images には古い正解ルートの行が溜まり、`_walk` が毎回全行を読む。重い走査だけをモジュールの `_SCAN_LOCK` で直列化する（`LibraryStore` は要求ごとに作られるため）。軽い走査はロックを取らないので、学習中もツリーが開ける

- 学習方法（`Settings.head`、ADR-012）：`"mlp"` は振り分け先を1つの MLP で直接分類し、分類対象の確率は振り分け先の確率の和（`to_targets`）。`"logreg"` は分類対象 → 振り分け先の2段階判定（ADR-004）。成果物が自分の `head` を持つので、予測は設定値ではなく版の `head` で分かれる（MLP の版と2段階判定の版を「使用する」で行き来できる）
- `ClassifierArtifact` の項目は追加だけにし、既定値を持たせる（`head`・`mlp`・`classes`・`class_target`。項目のない古い `model.joblib` は既定値で `"logreg"` として読める）。`mlp_head.MlpHead` も pickle されるので、改名・移動・項目の変更をしない
- MLP の推論は numpy だけ（`MlpHead.proba`）。torch は `fit_mlp` の中だけで import する。`head = "mlp"` で torch がなければ `JOB_FAILED` で止める（黙って2段階判定に切り替えない）。フェイクの構成（`FakeSettings`、`DINO_SEPARATOR_FAKE_FEATURES=1` のときの `FakeModelIdSettings`）は常に `"logreg"`。CI は torch を入れないので、MLP のテストは手元でしか走らない
- MLP の版は、タイルも学習に入れた版（`artifact.train_with_tiles`）だけ、推論でタイルを混ぜる（`mix_rows`。入れていない版で混ぜると正解率が下がる）。2段階判定の版は学習に関係なく `global_weight` で混ぜる（学習画面の「タイルも学習に使う」の説明文は Issue #17 の指定どおり「混ぜるのはこの設定で学習した版だけ」としており、2段階判定には当てはまらない）。学習時の評価（`image_proba`）と予測（`ClassifierArtifact.mlp_image`）で同じ規則を使う
- MLP の分類対象抜き検証（`unknown_detection`）は、分類対象を `LOTO_GROUPS` 組に分け、1組ずつ丸ごと外して残りの全画像で学習する。2段階判定（分類対象ごと最大 25 枚で学習）とは手順が違うので、学習方法をまたいで値を比べない
- MLP の学習は GPU の計算順で結果がわずかに変わる（シードは固定）。ラベル平滑化（0.1）で確率の最大値は 0.9 前後までしか上がらない。`tau1` を手で固定している場合と `mixed_confidence` は、学習方法を変えたら見直す。既定の `mixed_confidence = 0.7` では、MLP の版で「混在の疑い」がほぼ出ない（タイルの確率が届かない。2段階判定の版は実データの 67% に付く。`measurements.md` 3.3 節）
- `fit_mlp` は、学習データにないクラスのクラス重みを 0 にする。重みはラベル平滑化の項にも掛かるので、枚数 1 として重みを付けると、存在しないクラスへ確率が流れる（分類対象抜き検証の検出率が実際より高く出た）
- Trainer と Predictor は `ClassifierArtifact`・`rank_destinations`・`rank_flat` を共有する。交差検証の評価と本番の予測を同じ関数で計算するため、片方だけ変えない。joblib は `app.ml.trainer.ClassifierArtifact` を pickle しているので、クラスを改名・移動すると既存の版が読めなくなる
- 学習の `fit` 内で BLAS スレッドを 4 に制限している（多すぎると lbfgs が数倍遅くなる）。2段階判定では、L2 正規化特徴では C が小さいと過小適合するため、C の候補は 10 以上
- 第1段・第2段の「クラス」は振り分け先（`dest_path`）。画像1枚だけの振り分け先は学習から外す。同じ sha256 は最初の1件だけ使う
- `Settings.second_stage` は学習時にも効く。無効で学習した版は、あとで有効にしても第2段を使えない（再学習が必要）
- τ1・τ2 の自動値は交差検証の下位 5% 点なので、学習済みの分類対象の画像も数 % は unknown になる（仕様どおり）
- `ModelStore.current()` は使用不可になった版も返す。使う側は `is_usable` で確かめる。版番号は再利用しない。版は自動では消さない（既定）。`training.auto_prune_history` が true のときだけ、次の版の保存時に直近 5 件と使用中の版を残して削除する。設定を変えただけでは消えない
- `fit` の一時フォルダ（`data_dir/models/_tmp/`）は save しなければ残る。起動時（`create_app` の lifespan）と `app.maintenance prune` で空にする。data_dir 内の削除は `maintenance._delete_in` の1か所（ユーザーのファイルを消す `remove_file_safely` とは別。data_dir の外・リンクは消さない）

- 特徴キャッシュと分類器の署名は `params`（長辺・重なり・短辺下限）まで含む。長辺上限などを変えると既存の版は使用不可になり、分類は MODEL_NOT_READY になる（再学習が必要）
- `invalidate_all` は「受信箱にない項目の結果を消す → 残りを stale → reset_predictions」の順。保存 → 再学習 → 取り消しのあと再分類の対象に戻すために必要
- `SqlitePredictionStore.get_many` は結果のある項目だけ返す。TD の取り消しは「結果なし＝unclassified に戻す」と解釈するので、全 ID に値を返す実装に変えない
- `DINO_SEPARATOR_FAKE_FEATURES=1` の特徴・分類器は `model_id=fake:color` で区別されるが、同じ `data_dir` を共有する
- このマシンは CUDA が使えるため、`uv run pytest` を `-m "not gpu"` なしで実行すると GPU テストが走る（重みのダウンロードを伴う）
- タイル統合ヘッド（`view_*`）は `view_proba` を出さないため、その版では「混在の疑い」が出ない。`global_weight` も使わない（統合の重みを学習する）。座標つき（`view_mvt_xy`）は特徴ストアが付けた座標（`ImageFeatures.tile_boxes`。npz の `image_size` から作る）を使う。大きさのない古いキャッシュは、座標が要るとき（`FeatureNeed.tile_boxes`）だけ画像のヘッダーを読んで補い npz に書き足すので、その間に画像が消えていればその画像は失敗に数える。特徴に座標がなければ Trainer はヘッダーを読み（評価スクリプトの古いキャッシュ）、`SklearnPredictor` は `MODEL_NOT_READY`
- タイル統合ヘッドのうち Transformer（`view_mvt`・`view_mvt_xy`）だけは推論にも torch を使う。成果物は numpy の重みのままで、読み込み後の最初の推論で `_net` を組み直し、重みのインスタンス（`ViewHeadWeights._torch`）に持つ（`__getstate__` で pickle から外す。外さないと学習の評価で作ったモジュールが `model.joblib` に入る）。CUDA があれば GPU で、VRAM 不足ならそれ以降は CPU。torch を import できない環境では MODEL_NOT_READY（numpy の `_mvt` は一致を確かめる基準で、推論の代わりにしない）。組み直しはロックを取らない（同時に呼ばれても同じものを二度作るだけ）
- MLP はタイルを独立した行として学習し、タイル統合ヘッドは画像1枚を1サンプルとして学習するため、同じエポックでも更新回数が違う。比べるときは成果物の `head_config.train_steps` を見る
- パッチ特徴のヘッド（`patch_*`）は、パッチつきの構成（`CachedFeatureStore(patch_grid=)`）の特徴だけで学習できる。この構成は全体ビューだけを抽出してタイルを作らないので、`train_with_tiles` とは併用できない（学習画面からは投入前の `train_problem` が 400 で、評価スクリプトは設定の読み込みで、Trainer は `JOB_FAILED` で止める。タイル統合ヘッドのタイルなしも投入前に止めるが、評価スクリプトでは動く）。全体の特徴（`global_vec`）は既定の構成と同じ値で、τ2・該当なしの判定・「似ている学習画像」は既定と比べられる。CLS は別に L2 正規化して `cls_vec` に入れる
- パッチ格子は `<sha256>.patches.npy`（float16）に分けて保存し、`mmap_mode="r"` で読む（16×16 で 1 枚 0.5 MiB、全パッチの 768×768 で 4.5 MiB。全件を RAM に載せない）。学習と推論はバッチごとに読んで埋め草で揃える。`pad_patches` は float16 のまま揃え、float32 への変換はデバイスへ送った後に行う（CPU で変換すると GPU が待たされる）。学習は次のバッチを別スレッドで1つ先読みする（`_load_ahead`）。メモリマップは画像ごとにファイル記述子を1つ使う。ページキャッシュに収まらない枚数では、エポックごとにディスクから読み直す
- パッチ格子の縮小（`pool_grid`）は各軸を `patch_grid` 個以下へ面積平均する。短い軸は拡大しない（短辺 224 画素 = 14 パッチなら、16×16 の設定でも 14 のまま）。軸ごとに独立なので非正方形の画像ではセルの縦横比が変わる。格子の形は画像ごとに違い、評価の記録の `patch_grids` に形ごとの枚数が残る
- パッチ特徴のヘッドの推論は torch（Transformer 系のヘッドは推論も torch とする方針）。torch がなければ `is_usable` が偽で、分類は投入前に `MODEL_NOT_READY`
- 分類の特徴は、設定の学習方法ではなく使用中の版の記録（`bundle_need`：`metrics.head`・`train_with_tiles`・`patch_grid`）で決める。設定を一括判定に戻しても、パッチ特徴の版はその版の格子でパッチを抽出して分類する。`is_usable` もその構成の署名と比べる（`SqliteModelStore(current_signature=FeatureStore.signature)` は need を受ける）。格子の記録がないパッチ特徴の版（項目を足す前に評価スクリプトで作った版）は使えない
- 学習ジョブは、学習方法・タイル・パッチ格子を投入時の `TrainPlan` で固定する（抽出・署名・学習が別々の時点の設定を読まない）。フェイクの構成（`DINO_SEPARATOR_FAKE_FEATURES=1`）は `FakeModelIdSettings` のため `plan()` が常に `logreg`（選択欄の値にかかわらない）
- パッチつきの構成は、既定の構成と抽出器・ロックを共有する兄弟のストア（`_Shared.siblings`）。`release()` は共有の抽出器を外す。全体ビューを既定の構成とは別に抽出し直すので、パッチ特徴の方法の最初の学習は全画像の抽出になる。容量は格子 16×16・ViT-L で 1 枚 0.5 MiB。投入前に未計算の枚数分がデータフォルダの空きを超えると止める（`storage_problem`）。設定から全パッチ（0）は選べない（1〜32）
- `GET /api/train/heads` の `gpu_available` は最初の呼び出しで torch を import する（数秒。結果はプロセス内で使い回す）

- フロントの設定 API は全置換なので、常に `patchSettings`（GET → 変更 → PUT）を使う。除外設定は `PUT /api/library/exclusions`（ライブラリ画面）と `settings.training.excluded`（設定画面の対象外フォルダ欄）の両方に現れるため、保存後は settings と tree の両方のキャッシュを無効にする。設定画面は除外を変えていなければ、保存直前の最新値をそのまま送る（ライブラリ画面の変更を上書きしない）。逆にライブラリ画面の保存は、ツリーにない除外（設定画面で足した未作成のフォルダなど）を `withMissingExcluded` で保存直前の値から引き継ぐ（全置換で消さないため）
- 除外の検証は2経路で同じにする。`LibraryStore.set_exclusions`（範囲外・隠しフォルダ）と `config.range_problems`（`..`・絶対パス・隠しフォルダ）、`ConfigSettings._excluded_problems`（temp と同じ場所・その配下）。存在しないフォルダは受け付ける
- 配色は設定 API にだけ保存する（`ThemeSync`、`ThemeToggle`）。ブラウザの localStorage に保存しない（モックだけは `mock:config.toml` に写す）
- ホットキーは入力欄・モーダル・ボタンにフォーカスがあるあいだ止める。Ctrl+Z は実行中の操作の結果（操作 ID）が揃うまで待つ
- モックは `VITE_USE_MOCK=1` のときだけ動的 import され、本番ビルドには入らない（`public/mockServiceWorker.js` だけは dist に入るが、モック無効時は動かない）。モックの状態はページの再読み込みで初期化される
- 正解ルートのフォルダ名（作品名・サブフォルダ名）を、文書・テスト・サンプル・コミットメッセージに書かない（個人の画像の分類名が git に残るため）。計測値は枚数と割合だけで書く。`backend/config.toml` と `data/` は `.gitignore` で除外済み
- ルートの `.gitignore` に `data/` があるため、フロントに `data` という名前のフォルダを作らない
- TypeScript は typescript-eslint の対応に合わせて `~5.9` に固定している
- 実バックエンドの E2E（`npm run test:e2e:real`）は `dist` を自動で再ビルドしない。フロントを直したら先に `npm run build` を実行する（2回目の起動で `/` の静的配信を確かめるため）。バックエンドは `DINO_SEPARATOR_FAKE_FEATURES=1` で起動し、GPU を使わない。一時データは scratch に作り、削除しない（置き場所は `E2E_SCRATCH_BASE`）
- Vite のプロキシ先は `VITE_API_TARGET`（既定 `http://127.0.0.1:8765`）

## 9. 調べ方

- 節の位置：`rg -n "^##" dev/docs/codebase_overview.md`
- バックエンドの検査：`cd backend && uv run ruff check . && uv run mypy app && uv run pytest -m "not gpu"`
- 起動：`cd backend && uv run dino-separator`（config.toml は `DINO_SEPARATOR_CONFIG` か起動フォルダ直下）。GPU なしの確認は `DINO_SEPARATOR_FAKE_FEATURES=1` を付ける
- フロントの検査：`cd frontend && npm run lint && npm run typecheck && npm test && npm run build`、E2E は `npm run test:e2e`（モック）と `npm run test:e2e:real`（実バックエンド）
- `openapi.json` とサンプルの再生成：`cd backend && uv run python -m app.export_openapi`（一時フォルダ内で完結する）
- CI（`.github/workflows/`）：`backend.yml` は ruff・mypy・pytest の後に `export_openapi` を実行し、`git diff --exit-code -- openapi.json docs/samples` で再生成漏れを検出する。`frontend.yml`（`frontend/**` と `backend/openapi.json` の変更で起動）は lint・typecheck・test・build、`gen:api` 後の `schema.d.ts` 差分検査、モック E2E（`test:e2e`）を実行する。`contracts/api_models.py` を変えたら `export_openapi` → `npm run gen:api` を実行して生成物を同じコミットに含める。サンプルの ID は連番、小数秒つき時刻は固定値に置換して出力が実行ごとに変わらないようにしている（`_stabilize`）

## 10. 更新ルール

- ファイル・クラスの追加・削除・改名、処理の流れ・スレッド規約・永続化の変更、改修レシピの手順、テストの追加をしたら、同じコミットでこの文書を直す
- 見出しを変えたら冒頭の目次も直す。行番号は書かない
- 実装と食い違ったら実装を正とし、この文書を直す
