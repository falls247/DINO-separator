# DINO-separator

正解フォルダの画像から DINOv3 の特徴量で分類器を学習し、受信箱（temp）の画像に保存先の候補を出して、選んだ先へファイルを移動するローカル Web アプリ。バックエンド（FastAPI、`backend/`）とフロントエンド（React、`frontend/`）で、`127.0.0.1` だけで動く。

## 使い始める

```bash
cd backend && uv sync && uv run dino-separator   # http://127.0.0.1:8765
```

GPU がなくても、`DINO_SEPARATOR_FAKE_FEATURES=1` を付けると軽い抽出器で動作を確認できる。

## 文書

| 文書 | 内容 |
|---|---|
| [`backend/docs/setup.md`](backend/docs/setup.md) | 環境準備、Hugging Face の申請、初回起動、フロントのビルド、よくある失敗 |
| [`backend/openapi.json`](backend/openapi.json)、[`backend/docs/samples/`](backend/docs/samples/) | API 定義とサンプル応答 |
| [`dev/docs/`](dev/docs/) | 開発者向け（設計判断、コードベース概要、作業計画） |
