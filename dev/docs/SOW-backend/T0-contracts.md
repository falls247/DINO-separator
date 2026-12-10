# SOW（バックエンド）T0：共通契約

- 位置づけ：**先行トラック**。完了が TA〜TE の開始条件になる
- 先に読む文書：`00-overview.md`、`../ADR.md`
- 目安：短期間で終える。実装ロジックは書かず、型・インターフェース・フェイクだけを作る

---

## 1. 目的

各トラックが互いを待たずに開発できるよう、トラック間の境界（データ型、インターフェース、エラーコード、DB の仕組み、外部 API の骨格）を先に固定する。

## 2. 所有

- `app/contracts/`、`app/fakes/`、`app/store/db.py`
- `openapi.json` の初版と、API ごとのサンプル応答
- プロジェクト雛形（`pyproject.toml`、ruff・mypy・pytest の設定、CI）

## 3. 作業項目

### T0-1：プロジェクト雛形

- uv によるパッケージ定義、ディレクトリ構成（`00-overview.md` の5節）
- ruff、mypy、pytest の設定。GPU なしで全テストが走る CI

### T0-2：共通データ型（`app/contracts/types.py`）

```python
@dataclass(frozen=True)
class ImageRef:
    sha256: str            # 画像内容のハッシュ
    abs_path: Path         # 読み込み用の絶対パス

@dataclass(frozen=True)
class ImageFeatures:
    global_vec: np.ndarray # 形状 (D,)、L2 正規化済み
    tile_vecs: np.ndarray  # 形状 (T, D)、L2 正規化済み。T は 0 以上

@dataclass(frozen=True)
class TrainingSample:
    ref: ImageRef
    target: str              # 分類対象名（正解ルート直下のフォルダ名）
    dest_path: str         # 振り分け先の相対パス。分類対象直下なら target と同じ

@dataclass(frozen=True)
class Candidate:
    path: str              # 振り分け先の相対パス
    target: str
    score: float           # 0〜1

@dataclass(frozen=True)
class Prediction:
    candidates: list[Candidate]   # スコア降順
    flags: frozenset[str]         # "unknown"、"mixed"
    model_version: int

@dataclass(frozen=True)
class ModelBundle:
    version: int
    artifact_dir: Path
    metrics: dict          # 評価結果（構造は TC-classifier.md に定義）
    thresholds: dict       # tau1、tau2 の初期値

ProgressFn = Callable[[int, int, str], None]   # 完了件数、総件数、段階
```

### T0-3：内部インターフェース（`app/contracts/interfaces.py`）

| インターフェース | 実装トラック | 利用トラック | 主なメソッド |
|---|---|---|---|
| `Settings` | TA | 全トラック | `library_root`、`temp_dir`、`unknown_dest`、`data_dir`、`model_id`、`top_k`、`tau1`、`tau2`、`min_class_size` などの読み取り。`excluded_paths()`、`set_excluded_paths(paths)`（保存先は `config.toml`） |
| `PathGuard` | TA | TD | `resolve_library(rel) -> Path`、`resolve_temp(rel) -> Path`、`resolve_unknown_dest() -> Path \| None`（範囲外は例外） |
| `JobRunner` | TA | TE | `submit(kind, fn) -> job_id`。`fn` は `ProgressFn` を受け取る |
| `FeatureStore` | TB | TE | `get_or_compute(refs, on_progress) -> dict[sha256, ImageFeatures]`、`has(sha256) -> bool` |
| `Trainer` | TC | TE | `fit(samples, features, on_progress) -> ModelBundle` |
| `ModelStore` | TC | TE | `current() -> ModelBundle \| None`、`save(bundle)`、`activate(version)` |
| `Predictor` | TC | TE | `predict(features, bundle, top_k) -> Prediction` |
| `LibraryIndex` | TD | TE | `training_samples() -> list[TrainingSample]`（除外を反映済み） |
| `InboxIndex` | TD | TE | `pending(item_ids \| None) -> list[(item_id, ImageRef)]`、`mark_predicted(item_id, flags)` |
| `PredictionReader` | TE | TD | `get_many(item_ids) -> dict[item_id, Prediction]` |
| `PredictionWriter` | TE | TE | `put(item_id, prediction)`、`invalidate_all()` |

- すべて `typing.Protocol` で定義する
- 依存の受け渡しは、FastAPI の依存性注入に統一する。差し替えは `app/main.py` の1か所で行えるようにする

### T0-4：フェイク実装（`app/fakes/`）

| フェイク | 動作 |
|---|---|
| `FakeSettings` | 一時フォルダを指す値をメモリ上に持つ（更新可、ファイルには書かない） |
| `FakePathGuard` | 一時フォルダ配下だけを許可 |
| `InlineJobRunner` | 渡された関数をその場で実行し、進捗を記録 |
| `FakeFeatureStore` | ハッシュから決定的に作った乱数ベクトルを返す。分類対象名ごとに中心をずらせる（分類器のテスト用） |
| `FakeTrainer`、`FakePredictor`、`FakeModelStore` | 固定の候補と評価値を返す |
| `FakeLibraryIndex`、`FakeInboxIndex` | メモリ上のサンプル一覧を返す |
| `FakePredictionReader` | 固定の候補を返す |

フェイクだけを差し込んだ状態で、サーバーが起動し、全 API がサンプル応答を返すこと。

### T0-5：エラーコード（`app/contracts/errors.py`）

- 応答形式を `{ "code": "...", "message": "..." }` に統一する
- 初版のコード：`PATH_OUT_OF_ROOT`、`NOT_FOUND`、`INVALID_NAME`、`INVALID_IMAGE`、`FILE_TOO_LARGE`、`MODEL_NOT_READY`、`UNKNOWN_DEST_NOT_SET`、`NOT_ENOUGH_DATA`、`JOB_FAILED`、`UNDO_NOT_POSSIBLE`
- 追加は T0 担当が受け付ける

### T0-6：DB 基盤（`app/store/db.py`）

- SQLite 接続（WAL モード）、トランザクションの補助
- マイグレーションの仕組み：`migrations/` 内の SQL を、ファイル名順に適用する。ファイル名にトラック名を含める（例：`010_TD_images.sql`）
- テーブル定義そのものは、各所有トラックが書く

### T0-7：外部 API の骨格

- ADR-008 の全 API について、ルーターの雛形と入出力モデル（Pydantic）を定義する
- 初期実装は、フェイクを呼ぶかサンプル応答を返すだけにする
- `openapi.json` を出力するコマンドを用意し、フロントへ渡す
- 各 API につき1つ以上のサンプル応答（JSON）を `docs/samples/` に置く

## 4. 成果物

1. プロジェクト雛形と CI
2. `app/contracts/`、`app/fakes/`、`app/store/db.py`
3. `openapi.json`、サンプル応答
4. 各インターフェースの使い方を示す短い説明

## 5. 受け入れ基準

- [ ] フェイクだけでサーバーが起動し、ADR-008 の全 API が OpenAPI 定義どおりの形で応答する
- [ ] `openapi.json` とサンプル応答を、フロント担当へ渡した
- [ ] TA〜TE の各担当がインターフェースをレビューし、合意した
- [ ] mypy、ruff、pytest が CI で通る
- [ ] インターフェースの実装を1か所で差し替えられる

## 6. 完了後の役割

- インターフェース、エラーコード、外部 API の変更依頼の窓口になる
- 変更時は、フェイクと `openapi.json` を同時に更新し、全トラックへ知らせる
