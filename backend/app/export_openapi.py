"""openapi.json とサンプル応答を書き出す。`uv run python -m app.export_openapi`（backend/ で実行）。

サンプル応答は、フェイクの container に対して全 API を順に呼んだ実応答から作る（collect_samples）。
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.main import build_container, create_app

BACKEND_DIR = Path(__file__).resolve().parents[1]
OPENAPI_PATH = BACKEND_DIR / "openapi.json"
SAMPLES_DIR = BACKEND_DIR / "docs" / "samples"

# 画像ファイル名は画像中身ではなく API 名で付ける。image は binary のため JSON の説明だけ置く
SampleResult = tuple[str, int, Any]


def collect_samples(client: TestClient) -> list[SampleResult]:
    """全 API を1回ずつ呼び、(サンプル名, HTTP ステータス, JSON) を返す。呼ぶ順序に意味がある。"""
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
    rec("settings_put", client.put("/api/settings", json=settings["settings"]))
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
    job = rec("train_start", client.post("/api/train"))
    rec("jobs_get", client.get(f"/api/jobs/{job['job_id']}"))
    rec("jobs_events", client.get(f"/api/jobs/{job['job_id']}/events"))
    rec("models_list", client.get("/api/models"))
    rec("models_get", client.get("/api/models/1"))
    rec("classify_start", client.post("/api/classify", json={"item_ids": None}))
    rec("inbox_list", client.get("/api/inbox"))
    rec(
        "inbox_upload",
        client.post("/api/inbox/upload", files=[("files", ("a.png", b"x", "image/png"))]),
    )
    rec("inbox_rescan", client.post("/api/inbox/rescan"))
    rec(
        "items_actions",
        client.post(
            "/api/items/actions",
            json={
                "actions": [
                    {"item_id": "itm_0001", "type": "save", "dest_path": "分類対象A/サブX"},
                    {"item_id": "itm_0002", "type": "hold"},
                    {"item_id": "itm_0003", "type": "save_unknown"},
                ]
            },
        ),
    )
    rec("operations_list", client.get("/api/operations"))
    rec("operations_undo", client.post("/api/operations/op_0001/undo"))
    rec("images_thumb", client.get("/api/images/itm_0001/thumb"))
    rec("images_full", client.get("/api/images/itm_0001/full"))
    rec("models_activate", client.post("/api/models/1/activate"))
    return out


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="dino-export-") as tmp:
        container = build_container(Path(tmp))
        s: Any = container.settings
        s.library_root = Path("D:/dino-separator/library")
        s.temp_dir = Path("D:/dino-separator/temp")
        s.data_dir = Path("./data")
        app = create_app(container)
        OPENAPI_PATH.write_text(
            json.dumps(app.openapi(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        for old in SAMPLES_DIR.glob("*.json"):
            old.unlink()
        # library_folders は FakePathGuard が実在フォルダを要求しないため、そのまま呼べる
        for name, status, body in collect_samples(TestClient(app)):
            if status != 200:
                raise SystemExit(f"{name}: unexpected status {status}")
            (SAMPLES_DIR / f"{name}.json").write_text(
                json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
    print(f"wrote {OPENAPI_PATH} and {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
