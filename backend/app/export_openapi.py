"""openapi.json とサンプル応答を書き出す。`uv run python -m app.export_openapi`（backend/ で実行）。

サンプル応答は、フェイクの container に対して全 API を順に呼んだ実応答から作る（collect_samples）。
"""

from __future__ import annotations

import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from app.main import build_fake_container, create_app

BACKEND_DIR = Path(__file__).resolve().parents[1]
OPENAPI_PATH = BACKEND_DIR / "openapi.json"
SAMPLES_DIR = BACKEND_DIR / "docs" / "samples"
SAMPLE_ROOT = "D:/dino-separator"  # サンプル上の作業フォルダの表示

# 画像ファイル名は画像中身ではなく API 名で付ける。image は binary のため JSON の説明だけ置く
# 実行ごとに変わる値（ランダム ID と現在時刻）。CI の差分検査のため固定値へ置き換える
_ID_RE = re.compile(r"\b(itm|op)_[0-9a-f]{16}\b")
_TS_RE = re.compile(r'"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z"')
FIXED_TIMESTAMP = "2026-01-01T00:00:00Z"

SampleResult = tuple[str, int, Any]


def _stabilize(text: str, ids: dict[str, str]) -> str:
    """ID を出現順の連番（ファイルをまたいで共通）に、小数秒つきの時刻を固定値に置き換える。"""

    def repl(m: re.Match[str]) -> str:
        key = m.group(0)
        if key not in ids:
            ids[key] = f"{m.group(1)}_{len(ids) + 1:016x}"
        return ids[key]

    text = _ID_RE.sub(repl, text)
    return _TS_RE.sub(f'"{FIXED_TIMESTAMP}"', text)


def _png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color).save(buf, format="PNG")
    return buf.getvalue()


def _prepare_files(library: Path, temp: Path) -> None:
    """正解フォルダと受信箱に、小さな画像を事前に置く。"""
    for i, name in enumerate(("分類対象A", "分類対象B", "分類対象C")):
        for j in range(2):
            (library / name).mkdir(parents=True, exist_ok=True)
            (library / name / f"{j}.png").write_bytes(_png((60 * i + 20 * j, 80, 200 - 50 * i)))
    temp.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        (temp / f"in{i}.png").write_bytes(_png((30 * i, 200, 40)))


def collect_samples(client: TestClient) -> list[SampleResult]:
    """全 API を1回ずつ呼び、(サンプル名, HTTP ステータス, JSON) を返す。呼ぶ順序に意味がある。

    フォルダ・受信箱の画像は、GET /api/settings が返すパスの下に作る（呼び出し側は一時フォルダを指すこと）。
    項目 ID・操作 ID は実際の応答から取る。
    """
    out: list[SampleResult] = []

    def rec(name: str, resp: Any) -> Any:
        ctype = resp.headers.get("content-type", "")
        if ctype.startswith("image/"):
            body: Any = {"content_type": ctype, "size_bytes": len(resp.content)}
        elif ctype.startswith("text/event-stream"):
            data = [ln[5:].strip() for ln in resp.text.splitlines() if ln.startswith("data:")]
            body = json.loads(data[0])
        else:
            body = resp.json()
        out.append((name, resp.status_code, body))
        return body

    settings = rec("settings_get", client.get("/api/settings"))
    paths = settings["settings"]["paths"]
    library, temp = Path(paths["library_root"]), Path(paths["temp_dir"])
    _prepare_files(library, temp)
    put_body = settings["settings"]
    put_body["paths"]["unknown_dest"] = str(library.parent / "unknown")
    rec("settings_put", client.put("/api/settings", json=put_body))
    rec("library_tree", client.get("/api/library/tree"))
    rec(
        "library_exclusions",
        client.put("/api/library/exclusions", json={"excluded": ["分類対象C"]}),
    )
    rec(
        "library_folders",
        client.post("/api/library/folders", json={"parent": "分類対象A", "name": "サブX"}),
    )
    rec("train_summary", client.get("/api/train/summary"))
    heads = rec("train_heads", client.get("/api/train/heads"))
    heads["free_bytes"] = 100 * 1024**3  # 空き容量は実行する環境で変わるので、サンプルは固定値にする
    job = rec("train_start", client.post("/api/train"))
    rec("jobs_get", client.get(f"/api/jobs/{job['job_id']}"))
    rec("jobs_events", client.get(f"/api/jobs/{job['job_id']}/events"))
    rec("jobs_active", client.get("/api/jobs", params={"kind": "train"}))
    rec("jobs_cancel", client.post(f"/api/jobs/{job['job_id']}/cancel"))  # 終わったジョブはそのまま返る
    rec("jobs_latest", client.get("/api/jobs/latest", params={"kind": "train"}))
    rec("jobs_seen", client.post(f"/api/jobs/{job['job_id']}/seen"))
    rec("models_list", client.get("/api/models"))
    rec("models_get", client.get("/api/models/1"))
    rec("models_cv_results", client.get("/api/models/1/cv-results", params={"truth": "分類対象A"}))
    rec("classify_start", client.post("/api/classify", json={"item_ids": None}))
    rec(
        "inbox_upload",
        client.post("/api/inbox/upload", files=[("files", ("a.png", _png((9, 9, 9)), "image/png"))]),
    )
    rec("inbox_rescan", client.post("/api/inbox/rescan"))
    listing = rec("inbox_list", client.get("/api/inbox"))
    ids = [it["id"] for it in listing["items"]]
    actions = rec(
        "items_actions",
        client.post(
            "/api/items/actions",
            json={
                "actions": [
                    {"item_id": ids[0], "type": "save", "dest_path": "分類対象A/サブX"},
                    {"item_id": ids[1], "type": "hold"},
                    {"item_id": ids[2], "type": "save_unknown"},
                ]
            },
        ),
    )
    rec("operations_list", client.get("/api/operations"))
    op_id = actions["results"][0]["operation_id"]
    rec("operations_undo", client.post(f"/api/operations/{op_id}/undo"))
    rec("images_thumb", client.get(f"/api/images/{ids[1]}/thumb"))
    rec("images_full", client.get(f"/api/images/{ids[1]}/full"))
    rec("models_activate", client.post("/api/models/1/activate"))
    return out


def main() -> None:
    """一時フォルダの中だけで完結させる（設定の library_root などもその下）。"""
    with tempfile.TemporaryDirectory(prefix="dino-export-") as tmp:
        base = Path(tmp)
        app = create_app(build_fake_container(base))
        OPENAPI_PATH.write_text(
            json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        for old in SAMPLES_DIR.glob("*.json"):
            old.unlink()
        with TestClient(app) as client:
            results = collect_samples(client)
        ids: dict[str, str] = {}
        for name, status, body in results:
            if status != 200:
                raise SystemExit(f"{name}: unexpected status {status} {body}")
            text = json.dumps(body, ensure_ascii=False, indent=2) + "\n"
            # 一時フォルダの場所が出力に残らないよう、固定の表示用パスへ置き換える
            for variant in (base.as_posix(), str(base)):
                text = text.replace(variant, SAMPLE_ROOT)
            text = _stabilize(text, ids)
            (SAMPLES_DIR / f"{name}.json").write_text(text, encoding="utf-8")
    print(f"wrote {OPENAPI_PATH} and {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
