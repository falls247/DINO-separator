"""GPU での通し確認（手動）。model_path のモデルで 抽出 → 学習 → 分類 → 保存 を API 経由で行う。

使い方：uv run python scripts/e2e_gpu.py <作業フォルダ（空、リポジトリの外）> <モデルのフォルダ>
作業フォルダに合成画像・config.toml・data を作る。GPU を使う。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

base = Path(sys.argv[1])
model_dir = Path(sys.argv[2])
lib, temp, unknown = base / "library", base / "temp", base / "unknown"
rng = np.random.default_rng(0)
colors = {"動物": (220, 40, 40), "風景": (40, 200, 60), "乗り物/旅客": (40, 60, 220), "乗り物/貨物": (230, 210, 30)}
sizes = [(600, 400), (400, 600), (500, 500), (900, 300)]


def make(path: Path, rgb: tuple[int, int, int], size: tuple[int, int]) -> None:
    w, h = size
    arr = np.clip(np.array(rgb) + rng.normal(0, 18, (h, w, 3)), 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


for folder, rgb in colors.items():
    for i in range(10):
        make(lib / folder / f"{i:02d}.png", rgb, sizes[i % 4])
temp.mkdir(parents=True, exist_ok=True)
unknown.mkdir(parents=True, exist_ok=True)
make(temp / "red.png", (215, 45, 35), (700, 500))
make(temp / "blue.png", (45, 55, 225), (500, 800))
make(temp / "purple.png", (150, 40, 200), (600, 600))

from app.main import build_container, create_app  # noqa: E402

import torch  # noqa: E402

client = TestClient(create_app(build_container(base / "config.toml")))


def wait(job_id: str) -> dict:
    for _ in range(600):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["state"] in ("succeeded", "failed"):
            return j
        time.sleep(0.2)
    raise TimeoutError(job_id)


body = client.get("/api/settings").json()["settings"]
body["paths"].update(library_root=str(lib), temp_dir=str(temp), unknown_dest=str(unknown))
body["extractor"]["model_path"] = str(model_dir)
r = client.put("/api/settings", json=body)
print("PUT settings", r.status_code, "requires_reextract=", r.json().get("requires_reextract"), r.json().get("warnings"))

t0 = time.perf_counter()
job = wait(client.post("/api/train").json()["job_id"])
print("train", job["state"], job["error"], job["result"], f"{time.perf_counter() - t0:.1f}s")
models = client.get("/api/models").json()
print("models", [(m["version"], m["model_id"], m["usable"], m["accuracy"]) for m in models])

t0 = time.perf_counter()
job = wait(client.post("/api/classify", json={"item_ids": None}).json()["job_id"])
print("classify", job["state"], job["error"], job["result"], f"{time.perf_counter() - t0:.1f}s")
items = client.get("/api/inbox").json()["items"]
for it in items:
    top = it["candidates"][0] if it["candidates"] else None
    print(" ", it["filename"], it["status"], it["flags"], top and (top["path"], round(top["score"], 3)))

red = next(i for i in items if i["filename"] == "red.png")
res = client.post("/api/items/actions", json={"actions": [{"item_id": red["id"], "type": "save", "dest_path": red["candidates"][0]["path"]}]}).json()
print("save", res["results"][0]["ok"], res["results"][0]["dest_path"])
print("cuda used:", torch.cuda.is_available(), "max_mem_MB=", round(torch.cuda.max_memory_allocated() / 2**20, 1))
