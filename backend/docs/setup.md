# セットアップ手順書

DINO-separator をローカルで動かすまでの手順。バックエンドは `backend/`、フロントエンドは `frontend/`。

## 1. 前提

| 項目 | 内容 |
|---|---|
| Python | 3.11 以上（開発環境は 3.12） |
| uv | 依存管理に使う。<https://docs.astral.sh/uv/> |
| Node.js / npm | フロントのビルドに使う（Node.js 22 で確認） |
| GPU | 実モデル（DINOv3）で学習・分類するときに必要。NVIDIA GPU と CUDA 12.x 対応のドライバ。GPU なしの確認は 6 節 |

## 2. 依存パッケージ

```bash
cd backend
uv sync                 # torch（CUDA 12.8 版）と transformers を含む
uv sync --no-group ml   # GPU なし・CI 用。torch と transformers を入れない
```

- 配布元は `pyproject.toml` の `[tool.uv.sources]`（`https://download.pytorch.org/whl/cu128`）
- CUDA が使えるかの確認：`uv run python -c "import torch; print(torch.cuda.is_available())"`（`True` なら可）

## 3. DINOv3 の利用申請とトークン

既定のモデル `facebook/dinov3-vitl16-pretrain-lvd1689m` は Hugging Face の gated モデル。重みの取得には申請の承認とトークンが要る。

1. Hugging Face のアカウントを作り、モデルのページで利用条件に同意して申請する（承認まで数分から数日）
2. Hugging Face の設定画面でアクセストークン（read 権限）を作る
3. 端末で `uv run huggingface-cli login` を実行し、トークンを貼り付ける（環境変数 `HF_TOKEN` でも可）
4. トークンの値をリポジトリ・config.toml・ログに書かない

重みは初回の学習または分類で自動的にダウンロードされ、Hugging Face のキャッシュ（`~/.cache/huggingface`）に残る。

### 重みをローカルのフォルダから読む（`model_path`）

重みを先にダウンロードしておき、そのフォルダを指定して読み込むこともできる。指定するとモデル ID より優先し、ネットワークに接続しない。

1. 承認後に、重みを任意のフォルダへ保存する。例：`uv run huggingface-cli download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir D:/models/dinov3-vitl16`
2. config.toml の `[extractor]` に `model_path = "D:/models/dinov3-vitl16"` を書くか、設定画面の「モデルのフォルダ（任意）」に入れる。相対パスは config.toml のあるフォルダ基準
3. フォルダは Hugging Face 形式であること（`config.json` と `model.safetensors` または `pytorch_model.bin`）。`preprocessor_config.json` がなければ ImageNet の平均・標準偏差を使う
4. モデルの区別はフォルダの絶対パスで行う。フォルダを移動したり、`model_path` を設定・解除したりすると別のモデルとして扱われ、特徴の作り直しと再学習が必要になる

Meta が配布する `.pth` 形式の重みは、そのままでは読めない（Hugging Face 形式への変換が必要）。

### Windows 側のフォルダを使う（WSL で動かす場合）

正解ルート・temp・該当なし保存先・モデルのフォルダには、Windows のパス（`D:\images\library` や `D:/images/library`）をそのまま書ける。WSL では `/mnt/d/images/library` に読み替えて使う。WSL のマウント先を変えている場合は、環境変数 `DINO_SEPARATOR_WSL_MOUNT_ROOT` で基点（既定 `/mnt`）を指定する。

- WSL から Windows のドライブを読む速度は、Linux 側のフォルダより遅い。数千枚の初回の走査とハッシュの計算に時間がかかる
- ネットワーク上のフォルダ（`\\server\share`）は指定できない

## 4. 初回起動

```bash
cd backend
uv run dino-separator
```

- `127.0.0.1:8765` で待ち受ける（ポートは環境変数 `DINO_SEPARATOR_PORT` で変更）
- 設定ファイルは、環境変数 `DINO_SEPARATOR_CONFIG` で指定したパス、なければ**起動したフォルダ**の `config.toml`。無ければ既定の内容で自動作成される
- 設定ファイルの `[paths]` を、実際のフォルダに合わせる。相対パスは config.toml のあるフォルダ基準

```toml
[paths]
library_root = "D:/images/library"   # 正解ルート。直下のフォルダが分類対象
temp_dir     = "D:/images/temp"      # 受信箱（未分類画像の置き場）
# unknown_dest = "D:/images/unknown" # 「該当なし」の保存先。未設定なら機能オフ
data_dir     = "./data"              # DB・特徴キャッシュ・学習済みモデル・ログ
```

- 正解ルートと temp が存在しなくても起動はする。画面の設定から直せる
- 設定は画面（設定画面）からも変更でき、コメントを保ったまま config.toml に書き戻される
- 画面からの学習：学習実行 → 受信箱へ画像を追加 → 分類 → 保存、の順

## 5. フロントエンドのビルドと配信

```bash
cd frontend
npm install
npm run build        # frontend/dist に出力
```

`frontend/dist/index.html` があると、バックエンドが `http://127.0.0.1:8765/` で配信する。開発時は `npm run dev`（5173 番）でも使える。その場合はバックエンドを `DINO_SEPARATOR_DEV=1` で起動すると CORS が許可される。API の型は `npm run gen:api` で `backend/openapi.json` から生成する。

## 6. GPU なしでの確認

```bash
cd backend
DINO_SEPARATOR_FAKE_FEATURES=1 uv run dino-separator
```

- 特徴抽出だけを、numpy の軽い抽出器（縮小画像と色ヒストグラム。`model_id` は `fake:color`）に置き換える。DINOv3 のダウンロードも GPU も不要
- 分類は「色の近い画像」を当てる程度で、実モデルの精度の代わりにならない
- 特徴キャッシュと学習済みモデルは `model_id` で区別される。実モデルの結果とは混ざらないが、実モデルで使う前に別の `data_dir` で試すほうが分かりやすい
- 自動テスト（GPU 不要）：`cd backend && uv run pytest -m "not gpu"`

## 7. 検査コマンド

```bash
cd backend
uv run ruff check .
uv run mypy app
uv run pytest -m "not gpu"     # GPU のテストを除く
uv run pytest -m gpu           # GPU のテストだけ（GPU を使う）
uv run python -m app.export_openapi   # openapi.json と docs/samples/ を再生成
```

## 8. 実モデルでの通しテストと計測（手動・GPU を使う）

GPU を使うため、実行前に利用者へ知らせる。

1. 3 節を済ませ、実データの正解ルートと temp を config.toml に設定して `uv run dino-separator` で起動する
2. 画面（または API）で、学習 → 受信箱に画像を追加 → 分類 → 保存 → 再学習 を一通り行う
3. 2 回目の学習が速い（特徴キャッシュが効いている）ことと、保存した画像が学習に入ること（学習ジョブの `n_images` が増える）を確かめる
4. 特徴の計測：`uv run python scripts/bench_features.py --help`（1 画像あたりの時間と VRAM。長辺上限・モデルの比較に使う）
5. 学習時間の計測：`tests/unit/tc/bench_train.py`（3,000 枚）

## 9. data_dir の掃除

`data_dir` には、消す仕組みのないデータが溜まる（サムネイル、中断した学習の一時フォルダ、終わったジョブ、古い特徴キャッシュなど）。長く使ったら、**サーバーを止めて**から実行する。

```bash
cd backend
uv run python -m app.maintenance prune --dry-run   # 種類ごとの削除件数とバイト数だけ表示
uv run python -m app.maintenance prune             # 実際に削除
```

- 設定は `config.toml`（`DINO_SEPARATOR_CONFIG` か起動フォルダ。`--config` で指定可）から読む。`--data-dir DIR` で `data_dir` だけ差し替えられる。特徴キャッシュのモデル識別子（`model_path` 使用時は `local:<絶対パス>`）も config.toml から決まるので、手入力は不要
- 対象：`thumbs/`（受信箱と直近 100 件の操作履歴にない画像のもの。`--keep-operations N` で件数を変更）、`models/_tmp/`（起動時にも空にする）、`jobs`（終了から 30 日超の行。`--jobs-days N`）、`features/`（現在のモデル・版以外）
- `images` の行は既定では消さない（正解ルートを戻したときの再ハッシュを避けるため）。正解ルートの外の行も消すときは `--images-outside-root` を付ける
- 消すのは `data_dir` の中だけ。正解ルート・temp・該当なし保存先のファイルには触れない

## 10. よくある失敗と対処

| 症状 | 原因 | 対処 |
|---|---|---|
| 学習・分類のジョブが失敗し、「重みを取得できない」「403」「gated」などと出る | DINOv3 の利用申請が未承認、またはトークン未設定 | 3 節の申請状況を確認し、`huggingface-cli login` をやり直す。ネットワークエラーならプロキシ・接続を確認 |
| 「VRAM 不足」と出る画像がある | 長辺上限が大きい、バッチが大きい | 設定の `batch_size` を下げる（OOM 時は自動でバッチを半分にして再試行する）。それでも失敗する場合は `long_side` を下げる（変更後は特徴の作り直しが必要） |
| `torch.cuda.is_available()` が `False` | ドライバが古い、CUDA 非対応の torch が入っている、WSL で GPU が見えない | `nvidia-smi` が動くか確認。`uv sync` で入る torch は CUDA 12.8 版なので、ドライバを更新する。WSL は Windows 側のドライバが必要。CPU でも動くが非常に遅い |
| `config error: ...` で起動しない | config.toml の内容が不正 | メッセージの項目を直す。壊れたときは `config.toml.bak` が直前の内容 |
| 分類が `MODEL_NOT_READY`（409）になる | 分類器が未学習、または特徴の設定（モデル ID・長辺上限など）を変えて古い版が使えなくなった | 学習を実行する。モデル画面で版の `usable` と理由を確認できる |
| 学習が `NOT_ENOUGH_DATA` で失敗する | 正解画像が少ない、除外で空になった | 分類対象を 2 つ以上、各 2 枚以上にする |
| 画面が表示されず 404 になる | `frontend/dist` がない | 5 節のビルドを実行する |
