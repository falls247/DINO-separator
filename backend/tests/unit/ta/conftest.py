from __future__ import annotations

from pathlib import Path

import pytest

from app.core.config import ConfigSettings


@pytest.fixture
def env(tmp_path: Path) -> Path:
    (tmp_path / "library").mkdir()
    (tmp_path / "temp").mkdir()
    return tmp_path


@pytest.fixture
def cfg(env: Path) -> ConfigSettings:
    return ConfigSettings(env / "config.toml", check_interval=0)
