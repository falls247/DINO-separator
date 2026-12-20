# SOW（バックエンド）T0a：契約の補足決定

- 位置づけ：`T0-contracts.md` と `../ADR.md` の未定義・矛盾箇所を、実装開始前に確定させたもの。T0〜TE と frontend の全担当が読む
- 作成日：2026-12-10
- 優先順位：本書 ＞ `T0-contracts.md` ＞ 各トラック SOW。ADR の決定内容は変えない（API の追加・項目の追加のみ）

---

## 1. 配置

| 物 | 場所 | 備考 |
|---|---|---|
| バックエンド | `backend/`（uv プロジェクト、パッケージ名 `app`） | `00-overview.md` 5節の構成を `backend/` 配下に置く |
| フロントエンド | `frontend/` | |
| `openapi.json` | `backend/openapi.json` | `cd backend && uv run python -m app.export_openapi` で再生成 |
| サンプル応答 | `backend/docs/samples/*.json` | T0-7 の `docs/samples/`。リポジトリ直下の `docs/` は利用者向けのため使わない |
| 手順書（TE-7 など） | `backend/docs/`、`frontend/README.md` | |
| 開発者向け文書 | `dev/docs/` | `codebase_overview.md` は親（プライマリ）が更新する |

## 2. 依存パッケージ（T0 が全トラックぶんを宣言する）

- 本体：fastapi、uvicorn[standard]、pydantic（v2）、python-multipart、sse-starlette、tomlkit、numpy、pillow、scikit-learn、joblib
- 依存グループ `dev`：pytest、httpx、ruff、mypy
- 依存グループ `ml`：torch（CUDA 12.8 版の配布元を `[tool.uv.sources]` で指定）、transformers（4.56.0 以上）
- `[tool.uv] default-groups = ["dev", "ml"]`。GPU のない CI では `uv sync --no-group ml` で動くこと。torch と transformers は使う関数の中で遅延 import する
- 各トラックは `pyproject.toml` を編集しない。追加が必要なら親へ報告する

## 3. 共通データ型の追加・変更（`app/contracts/types.py`）

```python
@dataclass(frozen=True)
class FeatureSignature:
    model_id: str
    preprocess_version: int
    params: str = ""                     # 前処理パラメータ（長辺・重なり・短辺下限）。TE で追加。変わると既存の分類器は使用不可

@dataclass(frozen=True)
class FeatureResult:
    features: dict[str, ImageFeatures]   # キーは sha256。成功したものだけ
    failures: dict[str, str]             # sha256 -> 失敗理由。読めない画像、VRAM 不足など

@dataclass(frozen=True)
class Prediction:
    candidates: list[Candidate]          # スコア降順
    flags: frozenset[str]                # "unknown"、"mixed"
    model_version: int
    stale: bool = False                  # 分類器の版が変わり、再分類が必要

@dataclass(frozen=True)
class ModelBundle:
    version: int                         # 0 は未保存（Trainer.fit の直後）
    artifact_dir: Path
    metrics: dict[str, Any]              # 構造は 6節の TrainMetrics に従う
    thresholds: dict[str, float]         # {"tau1": ..., "tau2": ...}（自動決定値）
    signature: FeatureSignature
    feature_dim: int
    n_images: int
    created_at: datetime                 # UTC

@dataclass(frozen=True)
class ProgressDetail:                    # 進捗の内訳（任意）。extract は done = computed + cached + failed。scan の done・total はハッシュが必要な画像だけで cached を含まない
    stage: Literal["listing", "hashing"] | None = None   # scan だけ。listing のあいだ total は 0（未確定）
    todo: int | None = None              # 計算が必要な件数（キャッシュ済みを除く）。未確定なら None
    computed: int = 0
    cached: int = 0                      # scan：ハッシュ計算済み、extract：特徴キャッシュ済み
    failed: int = 0
    bytes_done: int = 0                  # scan：ハッシュが必要な画像のバイト数
    bytes_total: int = 0
    rate: float | None = None            # 以下3つは JobRunner が直近の区間から埋める。呼ぶ側は埋めない。速度は計算した量（bytes、computed + failed）だけで測る
    rate_unit: Literal["bytes", "items"] | None = None
    eta_s: float | None = None

class ProgressFn(Protocol):              # 引数は位置専用。3引数で呼んでもよい
    def __call__(self, done: int, total: int, phase: str, detail: ProgressDetail | None = None, /) -> None: ...

JobFn = Callable[[ProgressFn], dict[str, Any] | None]   # 戻り値はジョブの result に入る
```
- `FeatureStore.get_or_compute` の進捗は refs の枚数で数え、先にキャッシュ済みを数えて `todo` を確定してから計算する（同じ sha256 の重複は元の画像と一緒に数える）。分類ジョブは塊ごとの内訳を足して報告する（`todo` は持たない）
- 中止は協調的に行う。ジョブ関数に中止の確認は要らず、区切りごとに `ProgressFn` を呼べばよい（`SqliteJobRunner` がその中で送出する）。それまでに書いた結果（ハッシュ・特徴・分類結果）は残り、学習は版を作らない。学習・分類のジョブは中止で止まったら `FeatureStore.release()` でモデルを GPU から外す（`pipeline.jobs._release_on_cancel`）。最後の進捗のあとで中止しても、ジョブは succeeded で終わる。`JobInfo.cancel_requested` はメモリだけに持つ
- 学習方法ごとの特徴（ADR-013）：`FeatureNeed(patch_grid, tile_boxes)`、投入時の設定 `TrainPlan(head, train_with_tiles, patch_grid)`（`need` を持つ）、版の要る特徴 `bundle_need(metrics)`、学習方法の集合 `VIEW_HEADS`・`BOX_HEADS`・`PATCH_HEADS`。`ImageFeatures.tile_boxes`（タイルの正規化座標）、`FeatureSignature.patch_grid`（比較に使わない。DB に保存しない）を足した
- `JobInfo.detail`（`ProgressDetail | None`）はメモリだけに持つ。DB には書かず、終了後の取得では null

## 4. インターフェースの確定版（`app/contracts/interfaces.py`、すべて `typing.Protocol`）

| インターフェース | メソッド・属性 | 補足 |
|---|---|---|
| `Settings`（TA） | 読み取り専用プロパティ：`library_root: Path`、`temp_dir: Path`、`unknown_dest: Path \| None`、`data_dir: Path`、`model_id: str`、`long_side: int`、`tile_overlap: float`、`min_short_side: int`、`batch_size: int`、`top_k: int`、`tau1: float \| None`、`tau2: float \| None`、`min_class_size: int`、`second_stage: bool`、`train_with_tiles: bool`、`global_weight: float`、`mixed_confidence: float`、`head: str`（学習方法。`api_models.HeadName` の 9 種類。既定は `"mlp"`。ADR-012、ADR-013）、`patch_grid: int`（パッチ特徴の学習方法のパッチ格子。ADR-013）、`upload_max_bytes: int`、`page_size: int`、`theme: str`。メソッド：`excluded_paths() -> list[str]`、`set_excluded_paths(paths: list[str]) -> None` | 値は呼ぶたびに最新（手での編集の読み直しを反映）。パスは絶対パスに解決済み |
| `SettingsAdmin`（TA） | `snapshot() -> SettingsResponse`、`update(body: SettingsBody) -> SettingsResponse` | 設定 API 専用。`Settings` と同じ実体でよい。不正なら `AppError(INVALID_SETTINGS)` |
| `PathGuard`（TA） | `resolve_library(rel: str) -> Path`、`resolve_temp(rel: str) -> Path`、`resolve_unknown_dest() -> Path \| None`、`link_target_ok(target: Path) -> bool`、`to_library_rel(abs_path: Path) -> str`、`validate_folder_name(name: str) -> str` | 範囲外は `AppError(PATH_OUT_OF_ROOT)`、名前不正は `AppError(INVALID_NAME)`。`resolve_library("")` は正解ルート自身。正解ルートの中のディレクトリへのリンクは、先が `link_target_ok`（正解ルート・temp・該当なし保存先と重ならない）なら通し、リンクを解決しないパスを返す（ADR-011） |
| `JobRunner`（TA） | `submit(kind: str, fn: JobFn) -> str`、`get(job_id: str) -> JobInfo \| None`、`active() -> list[JobInfo]`（queued・running を作成順に）、`cancel(job_id: str) -> JobInfo \| None`（下記） | 同じ kind が queued・running なら既存 ID を返す。`train`・`classify` はどちらも GPU ジョブとして直列に実行する。`fn` が `AppError` を投げたらそのコード、それ以外は `JOB_FAILED` |
| `FeatureStore`（TB） | `get_or_compute(refs: Sequence[ImageRef], on_progress: ProgressFn \| None = None, need: FeatureNeed \| None = None) -> FeatureResult`、`has(sha256: str, need: FeatureNeed \| None = None) -> bool`、`signature(need: FeatureNeed \| None = None) -> FeatureSignature`、`patch_channels() -> int`（容量の見積もり用）、`release() -> None`（モデルを GPU から外す。次の計算で読み直す。ジョブの中止で呼ぶ） | `need` は学習方法が要る特徴（学習は `TrainPlan.need`、分類は版の `bundle_need`。None はストアの既定の構成）。パッチ格子つきは既定と別の構成で、署名・キャッシュも別（ADR-013）。 画像ごとの失敗は例外にせず `failures` に入れる。重みが取得できない場合（`ModelLoadError`）だけは送出する（全画像が失敗扱いになり原因が見えなくなるのを避けるため） |
| `Trainer`（TC） | `plan() -> TrainPlan`（投入時に1回読む学習方法・タイル・パッチ格子）、`head_unavailable(head: str) -> str \| None`（環境の理由。torch がないなど）、`gpu_available() -> bool`、`fit(samples: Sequence[TrainingSample], features: Mapping[str, ImageFeatures], signature: FeatureSignature, on_progress: ProgressFn \| None = None, plan: TrainPlan \| None = None) -> ModelBundle` | 返す bundle は `version=0`、成果物は data_dir 配下の一時フォルダ。データ不足は `AppError(NOT_ENOUGH_DATA)`。`plan` が None なら fit の中で設定を読む |
| `ModelStore`（TC） | `save(bundle) -> ModelBundle`（版番号を振って返す。使用中にはしない）、`activate(version: int) -> bool`（使用中が変わったら True）、`current() -> ModelBundle \| None`、`list() -> list[ModelBundle]`、`get(version: int) -> ModelBundle \| None`、`is_usable(bundle) -> tuple[bool, str \| None]` | 使用不可の版を `activate` すると `AppError(MODEL_NOT_READY)`。`is_usable` は版の要る特徴（`bundle_need`）の署名と比べ、推論に torch が要る版では torch も確かめる |
| `Predictor`（TC） | `predict(features: ImageFeatures, bundle: ModelBundle, top_k: int) -> Prediction` | τ1・τ2 は `Settings` の値、None なら `bundle.thresholds` |
| `LibraryIndex`（TD） | `training_samples(on_progress: ProgressFn \| None = None) -> list[TrainingSample]`、`summary() -> LibrarySummary` | 呼ぶたびに再走査。`training_samples` は未計算の画像のハッシュを計算する（進捗は phase=scan）。`summary` はファイルを開かず、未計算の画像は `n_unhashed` に数え、計算済みの sha256 を `sha256s` で返す。`LibrarySummary` は分類対象数・振り分け先数・画像数・警告（TD が型を定義して contracts に置く。T0 が雛形を用意） |
| `InboxIndex`（TD） | `pending(item_ids: Sequence[str] \| None) -> list[tuple[str, ImageRef]]`、`mark_predicted(item_id: str, flags: frozenset[str]) -> None`、`reset_predictions() -> None`、`active_item_ids() -> set[str]` | 下記 5節 |
| `PredictionReader`（TE） | `get_many(item_ids: Sequence[str]) -> dict[str, Prediction]` | 古い版の結果も `stale=True` で返す |
| `PredictionWriter`（TE） | `put(item_id: str, prediction: Prediction) -> None`、`invalidate_all() -> None`、`prune(keep_item_ids: set[str]) -> None` | `invalidate_all()` は、受信箱にない項目の結果を消し、残りを stale にし、`InboxIndex.reset_predictions()` を呼ぶ（この順序。取り消しで戻った項目を再分類の対象にするため）。`get_many` は結果のある項目だけを返す |

## 5. 状態遷移と責任の分界

**受信箱の状態（TD が所有）**
- `status`：`unclassified`、`predicted`、`held`。`held` には `hold_reason`（`auto`：フラグによる自動保留、`user`：ユーザー操作）を持たせる
- `pending(None)`：`unclassified` のすべて。`pending(ids)`：指定 ID のうち受信箱に残っているもの（状態は問わない。再分類用）
- `mark_predicted(id, flags)`：flags が空なら `predicted`、空でなければ `held`（auto）。ただし `held`（user）の項目は状態を変えない
- `reset_predictions()`：`predicted` と `held`（auto）を `unclassified` に戻す。`held`（user）は変えない
- 保存・該当なし保存で受信箱から外れた項目は、行を消さず「移動済み」とする。`item_id` は取り消しで同じ ID のまま復元する
- 取り消し時、移動前の状態が `predicted` か `held`（auto）で、`PredictionReader` に結果がなければ `unclassified` に戻す

**分類結果の無効化**
- 学習ジョブ（TE）：`ModelStore.save()` → `activate(new)` → `PredictionWriter.invalidate_all()`
- 版の切り替え API（TC の `api/models.py`）：`ModelStore.activate()` が True を返したら、依存性注入で受け取った `PredictionWriter.invalidate_all()` を呼ぶ
- 結果の掃除：分類ジョブ（TE）の開始時に `PredictionWriter.prune(InboxIndex.active_item_ids())` を呼ぶ

**ジョブの result（TE が作る）**
- 学習：`{"model_version": int, "n_images": int, "n_failed": int, "failures": [{"path": str, "reason": str}]}`（failures は先頭 100 件）
- 分類：`{"n_classified": int, "n_failed": int, "failures": [...]}`

## 6. 外部 API の確定版

ADR-008 の一覧に、次を加える。

| メソッドとパス | 担当 | 内容 |
|---|---|---|
| `GET /api/train/summary` | TE | 学習開始前の要約（TE-1、WP-F3） |
| `GET /api/train/heads` | TE | 学習方法ごとの、学習を始められるか（理由つき）、torch・GPU の有無、パッチの容量の目安（ADR-013）。`POST /api/train` は同じ検査に通らなければジョブを作らずに 400 `INVALID_SETTINGS` |

入出力モデルは `app/contracts/api_models.py`（T0 所有）に Pydantic で定義し、全ルーターが共有する。フロントは `openapi.json` から型を生成する。主要な形：

```jsonc
// GET/PUT /api/settings（PUT は settings 全体を送る全置換。tau1・tau2 の null は「自動」）
{ "settings": {
    "paths": { "library_root": "D:/...", "temp_dir": "D:/...", "unknown_dest": null, "data_dir": "./data" },
    "training": { "excluded": ["分類対象C"] },
    "classifier": { "top_k": 3, "min_class_size": 5, "second_stage": true, "tau1": null, "tau2": null,
                    "train_with_tiles": false, "global_weight": 0.5, "mixed_confidence": 0.7 },
    "extractor": { "model_id": "facebook/dinov3-vitl16-pretrain-lvd1689m", "long_side": 768,
                   "tile_overlap": 0.2, "min_short_side": 224, "batch_size": 8 },
    "upload": { "max_size_mb": 50 },
    "ui": { "theme": "system", "page_size": 200 } },
  "config_path": "/abs/path/config.toml",
  "warnings": ["..."],               // 手での編集が不正だった場合など
  "requires_reextract": false }      // PUT でモデル ID・長辺上限が変わったとき true

// GET /api/library/tree
{ "root": { "path": "", "name": "", "direct_count": 0, "total_count": 1520,
            "excluded": false, "excluded_by_parent": false, "is_unknown_dest": false,
            "warnings": ["FEW_IMAGES"], "children": [ /* 同じ形 */ ] },
  "summary": { "n_targets": 12, "n_destinations": 30, "n_images": 1500, "n_unhashed": 0 },
  "unreadable": [ { "path": "分類対象A/broken.png", "reason": "..." } ] }
// PUT /api/library/exclusions  { "excluded": ["..."] } -> { "excluded": ["...正規化済み"] }
// POST /api/library/folders     { "parent": "分類対象A", "name": "サブX" } -> { "path": "分類対象A/サブX", "created": true }

// GET /api/inbox?status=&flag=&target=&min_score=&max_score=&sort=score_desc|score_asc|filename_asc|filename_desc&page=1&page_size=
{ "items": [ { "id": "itm_...", "filename": "...", "width": 1200, "height": 1800, "size_bytes": 123, "sha256": "...",
               "status": "held", "hold_reason": "auto", "flags": ["unknown"],
               "candidates": [ { "path": "...", "target": "...", "score": 0.82 } ],
               "model_version": 7, "stale": false, "added_at": "ISO8601" } ],
  "total": 1234, "page": 1, "page_size": 200,
  "counts": { "unclassified": 10, "predicted": 1200, "held": 24 } }
// POST /api/inbox/upload（multipart、フィールド名 files）
{ "results": [ { "filename": "a.png", "ok": true, "item_id": "itm_...", "stored_filename": "a (1).png",
                 "code": null, "message": null } ] }
// POST /api/inbox/rescan -> { "added": 3, "removed": 1, "total": 1234 }

// POST /api/items/actions（ADR-008 の要求形）
{ "results": [ { "item_id": "itm_...", "ok": true, "operation_id": "op_...", "dest_path": "分類対象A/サブX/a.png",
                 "code": null, "message": null } ] }
// GET /api/operations?page=&page_size=
{ "items": [ { "id": "op_...", "created_at": "ISO8601", "type": "save | save_unknown", "item_id": "itm_...",
               "filename": "a.png", "src_filename": "a.png",
               "dest_area": "library | unknown", "dest_path": "分類対象A/サブX/a.png",   // dest_area からの相対
               "undone": false, "undone_at": null } ],
  "total": 10 }
// POST /api/operations/{id}/undo -> { "operation": { ... }, "item_id": "itm_...", "restored_filename": "a.png" }

// POST /api/train -> { "job_id": "job_..." }
// GET /api/train/summary
{ "n_targets": 12, "n_destinations": 30, "n_images": 1500, "n_new_since_last": 40, "n_uncached": 40,
  "last_model_version": 6, "warnings": [ { "code": "FEW_IMAGES", "path": "...", "message": "..." } ] }
// POST /api/classify  { "item_ids": null } -> { "job_id": "job_..." }

// GET /api/jobs?kind=train -> [ ジョブ JSON（下と同じ形）, ... ]。queued・running だけ。画面の再読み込み後に進捗へ戻るため
// POST /api/jobs/{id}/cancel -> ジョブ JSON。queued はその場で failed（error.code = JOB_CANCELLED）。running は
//   cancel_requested = true を返し、次に進捗を報告したときに AppError(JOB_CANCELLED) で failed になる。終わったジョブはそのまま
// GET /api/jobs/{id}
{ "id": "job_...", "kind": "train", "state": "running",
  "progress": { "done": 120, "total": 1500, "phase": "scan | extract | fit | evaluate | predict",
                "detail": null },   // 実行中で内訳があれば ProgressDetail と同じ項目のオブジェクト
  "cancel_requested": false, "error": null, "result": null, "created_at": "...", "started_at": "...", "finished_at": null }
// GET /api/jobs/{id}/events：SSE。イベント名は "job"、data はジョブ JSON（上と同じ形）。接続時に1件、
//   以降は変化時に最短 200ms 間隔で送り、succeeded・failed の送信後に閉じる

// GET /api/models -> [ { "version": 7, "created_at": "...", "n_images": 1500, "accuracy": 0.93, "top3_accuracy": 0.99,
//                        "active": true, "usable": true, "unusable_reason": null, "model_id": "..." } ]
// GET /api/models/{version} -> 上の各項目 + "metrics": TrainMetrics + "thresholds": { "tau1": 0.35, "tau2": 0.4 }
// POST /api/models/{version}/activate -> 上の一覧の1件
```

**TrainMetrics（`ModelBundle.metrics` と `GET /api/models/{version}` の `metrics`）**

```jsonc
{ "n_samples": 1500, "n_targets": 12, "n_destinations": 30, "cv_folds": 5, "duration_sec": 12.3,
  "accuracy": 0.93, "top3_accuracy": 0.99,                          // 振り分け先の単位
  "stage1": { "per_target": [ { "target": "A", "precision": 0.9, "recall": 0.95, "support": 120 } ],
              "confusion": { "labels": ["A", "B"], "matrix": [[110, 10], [3, 97]] } },
  "stage2": [ { "target": "A", "method": "logreg | knn | none", "n_classes": 3, "accuracy": 0.88 } ],
  "class_counts": [ { "path": "A/サブX", "target": "A", "count": 40 } ],
  "warnings": [ { "code": "FEW_IMAGES | SINGLE_IMAGE_EXCLUDED | DUPLICATES", "path": "...", "message": "..." } ],
  "unknown_detection": { "per_target": [ { "target": "A", "unknown_rate": 0.8 } ], "mean_rate": 0.75 },
  "cv_scores": { "max_prob": [0.9, ...], "max_sim": [0.8, ...] } }   // 交差検証での各サンプルの値（最大 2,000 件）。
                                                                       // UI は「max_prob < τ1 または max_sim < τ2」の割合を保留率の目安として表示する
```

**エラー**（`app/contracts/errors.py`。全ルートの OpenAPI に 400/404/409/413/422/500 の `ErrorResponse` を宣言済み。422 も `{code, message}`）
- `AppError(code, message)`。HTTP の対応：`PATH_OUT_OF_ROOT` 400、`INVALID_NAME` 400、`INVALID_IMAGE` 400、`INVALID_SETTINGS` 400、`NOT_FOUND` 404、`FILE_TOO_LARGE` 413、`VALIDATION_ERROR` 422、`NOT_ENOUGH_DATA` 422、`MODEL_NOT_READY` 409、`UNKNOWN_DEST_NOT_SET` 409、`UNDO_NOT_POSSIBLE` 409、`JOB_FAILED` 500、`JOB_CANCELLED` 409（中止したジョブの error.code）、`INTERNAL` 500
- `INVALID_SETTINGS`、`VALIDATION_ERROR`、`INTERNAL` は本書で追加した

## 7. 依存性注入と配線

- `app/deps.py`（T0 所有）：`Container`（各インターフェースの実装を持つ dataclass）と、FastAPI 用の取得関数（`get_settings`、`get_path_guard`、…）。`request.app.state.container` から引く
- `app/main.py`：`create_app(container=None, static_dir=None) -> FastAPI`、`build_container(config_path=None) -> Container`（実物）、`build_fake_container(base) -> Container`（テスト・サンプル生成用のフェイク）。実装の差し替えはこの2関数だけで行う
- ルーターが自トラック内部のサービス（TD の受信箱の一覧・移動・取り消しなど、インターフェースにない機能）を使う場合は、自トラックのファイル内に取得関数を置き、`Container` の `db`・`settings`・`path_guard` などから要求ごとに組み立てる（DB に状態を持つので組み立ては軽い）。`Container` にフィールドを足さない
- 環境変数 `DINO_SEPARATOR_FAKE_FEATURES=1` で、特徴抽出だけを GPU なしの軽い抽出器（`app/pipeline/fake_extractor.py` の `ColorExtractor`、model_id `fake:color`）に替えられる（TE-4）

## 8. DB とスレッド

- SQLite ファイルは `<data_dir>/dino.sqlite3`。`app/store/db.py` の `Database` が接続・トランザクション・マイグレーションを提供する
- 接続は操作ごとに開く（`check_same_thread=False`、WAL、`foreign_keys=ON`）。ジョブはワーカースレッドで動き、API はスレッドプールで動くため、接続を共有しない
- マイグレーションのファイル名：`NNN_<トラック>_<名前>.sql`。番号帯は T0 `000〜099`、TA `100〜199`、TB `200〜299`、TC `300〜399`、TD `400〜499`、TE `500〜599`
- API の関数は同期関数（`def`）で書く

## 9. 並列作業のルール（全ワーカー共通）

- 自分のトラックの所有ファイル、自分の番号帯のマイグレーション、`tests/unit/<トラック名小文字>/` だけを編集する
- `pyproject.toml`、`uv.lock`、`app/contracts/`、`app/deps.py`、`app/fakes/` は T0 以外が編集しない（`app/main.py` は TA と TE のみ）。変更が必要なら、作業を止めずに回避策を取り、親への報告に書く
- git の書き込み操作（add、commit、checkout、stash など）をしない。コミットは親が行う
- テストは自分の範囲だけを実行する（例：`uv run pytest tests/unit/tc`、`uv run mypy app/ml/trainer.py ...`、`uv run ruff check <自分のファイル>`）。`ruff --fix` や `ruff format` をリポジトリ全体にかけない
- テストは SOW の「テスト」節の項目を満たす最小限にする。重複を避け、パラメタライズで束ねる。同じ失敗の修正と再実行は2サイクルまで
- 乱数は固定する。秘密情報（Hugging Face のトークンなど）をコード・ログ・文書に書かない
- 報告は、変更概要と変更ファイル、実行したコマンドと結果、未解決の問題、重要な判断と残存リスク、`codebase_overview.md` に載せるべき事項（意図・不変条件・落とし穴を数行）とする

## 10. モデルのパス指定（2026-12-10 追加）

DINOv3 の重みを Hugging Face から直接取らず、ローカルのフォルダから読めるようにする。

- 設定：`[extractor] model_path`（文字列、省略可）。絶対パス、または config.toml のあるフォルダ基準の相対パス。API では `settings.extractor.model_path`（null は未指定）
- `Settings.model_path -> Path | None`：絶対パスに解決済みの値
- 形式：Hugging Face 形式のフォルダ（`config.json` と `model.safetensors` または `pytorch_model.bin`。`preprocessor_config.json` は任意）。`preprocessor_config.json` がなければ ImageNet の mean `(0.485, 0.456, 0.406)`、std `(0.229, 0.224, 0.225)` を使い、その旨をログに出す
- 読み込み：`model_path` が設定されていれば、そのフォルダから `local_files_only=True` で読む（ネットワークに出ない）。未設定なら従来どおり `model_id` で Hugging Face から取得する
- モデルの識別子：特徴キャッシュの鍵と `FeatureSignature.model_id` は、`model_path` があれば `"local:" + 解決済みの絶対パス`、なければ `model_id`。フォルダを移動すると別のモデルとして扱われ、特徴の作り直しと再学習が必要になる（取り違えを防ぐため、安全側に倒す）
- 検証：PUT 時、`model_path` が指定されていれば、存在するフォルダで `config.json` を含むこと。不正なら `INVALID_SETTINGS`。起動時・稼働中に見つからない場合は止めずに warnings に出す（ドライブ未接続に備える）
- `requires_reextract`：`model_id`・`long_side` に加えて、`model_path` が変わったときも true
- 抽出器は実行デバイスを引数で受ける（`None` は CUDA があれば CUDA）。設定項目にはしない。単体テストは CPU で動かす

## 11. temp を正解ルートの配下に置く（2026-12-15 追加）

TA-1 の「正解ルートと temp が互いを含まないこと」を緩める。

- temp は正解ルートの配下に置いてよい。temp と正解ルートが同じ場所、または正解ルートが temp の配下にある場合は、これまでどおり `INVALID_SETTINGS`（`[paths.temp_dir]`）
- 正解ルートの走査（TD の `LibraryStore.scan`）は temp フォルダの中に入らない。temp とその下の画像・フォルダは、学習用サンプル、フォルダツリー、枚数、分類対象、振り分け先の候補のどれにも出ない
- temp の中には新規フォルダを作れない（`PATH_OUT_OF_ROOT`）。temp を保存先にする移動は、もともと拒否している
