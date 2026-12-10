from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.deps import Container
from app.fakes import FakeSettings
from app.main import build_fake_container, create_app
from app.store.inbox import InboxStore
from app.store.library import LibraryStore
from app.store.operations import FileOperations


def make_image(path: Path, seed: int = 0, size: tuple[int, int] = (40, 30)) -> Path:
    """seed ごとに内容（ハッシュ）が異なる小さな画像を作る。拡張子で形式が決まる。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (seed % 256, (seed * 7) % 256, (seed * 13) % 256))
    im.putpixel((0, 0), (seed % 251, (seed // 251) % 251, 1))
    im.save(path)
    return path


@dataclass
class Env:
    tmp: Path
    container: Container
    client: TestClient
    settings: FakeSettings

    @property
    def library(self) -> Path:
        return self.settings.library_root

    @property
    def temp(self) -> Path:
        return self.settings.temp_dir

    def lib_store(self) -> LibraryStore:
        c = self.container
        return LibraryStore(c.db, c.settings, c.path_guard)

    def inbox(self) -> InboxStore:
        c = self.container
        return InboxStore(c.db, c.settings, c.path_guard)

    def ops(self) -> FileOperations:
        c = self.container
        return FileOperations(c.db, c.settings, c.path_guard)

    def item_id(self, filename: str) -> str:
        self.inbox().sync()
        row: Any = next(
            r for r in self.client.get("/api/inbox").json()["items"] if r["filename"] == filename
        )
        return str(row["id"])

    def act(self, item_id: str, type_: str, dest: str | None = None) -> dict[str, Any]:
        body = {"actions": [{"item_id": item_id, "type": type_, "dest_path": dest}]}
        res = self.client.post("/api/items/actions", json=body)
        assert res.status_code == 200
        out: dict[str, Any] = res.json()["results"][0]
        return out


@pytest.fixture
def env(tmp_path: Path) -> Env:
    container = build_fake_container(tmp_path)
    s = container.settings
    assert isinstance(s, FakeSettings)
    s.library_root.mkdir(parents=True)
    s.temp_dir.mkdir(parents=True)
    return Env(tmp_path, container, TestClient(create_app(container)), s)
