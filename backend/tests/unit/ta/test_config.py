from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.contracts.errors import AppError
from app.core.config import ConfigSettings, resolve_config_path
from app.core.errors import ConfigError


def test_default_file_created_and_relative_paths(env: Path, cfg: ConfigSettings) -> None:
    text = (env / "config.toml").read_text(encoding="utf-8")
    assert "# 設定ファイル" in text or "設定ファイル" in text
    assert cfg.library_root == env / "library"
    assert cfg.data_dir == env / "data"
    assert cfg.unknown_dest is None and cfg.tau1 is None
    assert cfg.snapshot().warnings == []


def test_config_path_from_env(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DINO_SEPARATOR_CONFIG", str(env / "x.toml"))
    assert resolve_config_path() == env / "x.toml"
    monkeypatch.delenv("DINO_SEPARATOR_CONFIG")
    assert resolve_config_path(env) == env / "config.toml"


def test_update_keeps_comments_backup_and_persists(env: Path, cfg: ConfigSettings) -> None:
    path = env / "config.toml"
    path.write_text(path.read_text(encoding="utf-8") + "\n# my note\n", encoding="utf-8")
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.classifier.top_k = 5
    body.classifier.tau1 = 0.4
    body.extractor.long_side = 512
    before = path.read_text(encoding="utf-8")
    res = cfg.update(body)
    assert res.requires_reextract is True
    text = path.read_text(encoding="utf-8")
    assert "# my note" in text and "# 候補数" in text and "tau1 = 0.4" in text
    assert (env / "config.toml.bak").read_text(encoding="utf-8") == before
    assert ConfigSettings(path).top_k == 5
    body.classifier.tau1 = None  # None はキーを消す
    cfg.update(body)
    assert "tau1 = 0.4" not in path.read_text(encoding="utf-8")
    cfg.set_excluded_paths(["A", "B/C"])
    assert ConfigSettings(path).excluded_paths() == ["A", "B/C"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda b, e: setattr(b.paths, "library_root", str(e / "nope")),
        lambda b, e: setattr(b.paths, "temp_dir", str(e / "library")),  # 正解ルートと同じ場所
        lambda b, e: setattr(b.paths, "unknown_dest", str(e / "temp")),
        lambda b, e: setattr(b.classifier, "tau1", 1.5),
        lambda b, e: setattr(b.training, "excluded", ["../x"]),
    ],
)
def test_update_rejects_invalid(env: Path, cfg: ConfigSettings, mutate) -> None:  # type: ignore[no-untyped-def]
    (env / "library" / "sub").mkdir()
    body = cfg.snapshot().settings.model_copy(deep=True)
    mutate(body, env)
    with pytest.raises(AppError) as ei:
        cfg.update(body)
    assert ei.value.code == "INVALID_SETTINGS"


def test_hand_edit_reload_and_invalid_keeps_last_value(env: Path, cfg: ConfigSettings) -> None:
    path = env / "config.toml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("top_k = 3", "top_k = 7"), encoding="utf-8")
    assert cfg.top_k == 7
    path.write_text(text.replace("top_k = 3", "top_k = 0"), encoding="utf-8")
    assert cfg.top_k == 7  # 直前の有効値
    warnings = cfg.snapshot().warnings
    assert warnings and "top_k" in warnings[0]
    path.write_text(text.replace("top_k = 3", "top_k = 4"), encoding="utf-8")
    assert cfg.top_k == 4 and cfg.snapshot().warnings == []


@pytest.mark.parametrize(
    ("old", "new", "expect"),
    [("top_k = 3", "top_k = 0", "top_k"), ("[ui]", "[ui", "TOML syntax")],
)
def test_invalid_at_startup_raises_with_location(
    env: Path, old: str, new: str, expect: str
) -> None:
    ConfigSettings(env / "config.toml")
    path = env / "config.toml"
    path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError, match=expect):
        ConfigSettings(path)


def test_missing_roots_only_warn_at_startup(tmp_path: Path) -> None:
    c = ConfigSettings(tmp_path / "config.toml")
    assert len(c.snapshot().warnings) == 2


def test_crash_during_write_keeps_original(
    env: Path, cfg: ConfigSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = env / "config.toml"
    before = path.read_bytes()

    def boom(*_: object) -> None:
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.classifier.top_k = 9
    with pytest.raises(OSError):
        cfg.update(body)
    assert path.read_bytes() == before
    assert not (env / "config.toml.tmp").exists()


@pytest.mark.parametrize("kind", ["missing", "no_config_json", "ok"])
def test_model_path_roundtrip_and_validation(env: Path, cfg: ConfigSettings, kind: str) -> None:
    path = env / "config.toml"
    assert cfg.model_path is None and "# model_path" in path.read_text(encoding="utf-8")
    folder = env / "models" / "m"
    if kind != "missing":
        folder.mkdir(parents=True)
    if kind == "ok":
        (folder / "config.json").write_text("{}")
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.extractor.model_path = "models/m"
    if kind != "ok":
        with pytest.raises(AppError) as ei:
            cfg.update(body)
        assert ei.value.code == "INVALID_SETTINGS"
        return
    assert cfg.update(body).requires_reextract is True
    assert 'model_path = "models/m"' in path.read_text(encoding="utf-8")
    assert ConfigSettings(path).model_path == folder
    body.extractor.model_path = None
    cfg.update(body)
    assert cfg.model_path is None and 'model_path = "models/m"' not in path.read_text("utf-8")
    # 稼働中に見つからなくなっても止めず warnings に出る
    path.write_text(path.read_text("utf-8").replace("[extractor]", '[extractor]\nmodel_path = "gone"'))
    assert cfg.model_path == env / "gone"
    assert any("model_path" in w for w in cfg.snapshot().warnings)


def test_update_rejects_only_changed_missing_paths(tmp_path: Path) -> None:
    # 初回起動の状態：既定の ./library と ./temp はまだない
    cfg = ConfigSettings(tmp_path / "config.toml", check_interval=0)
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.extractor.model_path = "m"
    res = cfg.update(body)  # 変わっていない正解ルート・temp の不在では拒否しない
    assert cfg.model_path == tmp_path / "m"
    assert any("paths.library_root" in w for w in res.warnings)
    body.paths.library_root = "./elsewhere"  # 変えた項目が存在しなければ拒否する
    with pytest.raises(AppError) as ei:
        cfg.update(body)
    assert "paths.library_root" in ei.value.message and "temp_dir" not in ei.value.message


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("D:\\a\\b", "/mnt/d/a/b"),
        ("d:/a/b", "/mnt/d/a/b"),
        ("D:/", "/mnt/d/"),
        ("/abs/x", "/abs/x"),
        ("rel/x", "rel/x"),
        ("D:", None),
        ("D:x", None),
        ("\\\\server\\share", None),
        ("//server/share", None),
    ],
)
def test_windows_path_translation(
    value: str, expected: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import translate_windows_path, windows_path_problem

    monkeypatch.delenv("DINO_SEPARATOR_WSL_MOUNT_ROOT", raising=False)
    if expected is None:
        assert windows_path_problem(value) is not None
    else:
        assert windows_path_problem(value) is None
        assert translate_windows_path(value) == expected


def test_windows_style_library_root(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mount = env / "mnt"
    (mount / "d" / "images" / "lib").mkdir(parents=True)
    monkeypatch.setenv("DINO_SEPARATOR_WSL_MOUNT_ROOT", str(mount))
    path = env / "config.toml"
    ConfigSettings(path)  # 既定の config.toml を作る
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace('library_root = "./library"', 'library_root = "D:\\\\images\\\\lib"'),
        encoding="utf-8",
    )
    cfg = ConfigSettings(path, check_interval=0)
    assert cfg.library_root == mount / "d" / "images" / "lib"
    res = cfg.snapshot()
    assert res.settings.paths.library_root == "D:\\images\\lib"  # 書かれた文字列のまま
    assert not any("library_root" in w for w in res.warnings)
    # 不正（D:）は warnings に出て起動は止まらない。PUT は拒否
    body = res.settings.model_copy(deep=True)
    body.paths.data_dir = "D:"
    with pytest.raises(AppError) as ei:
        cfg.update(body)
    assert ei.value.code == "INVALID_SETTINGS"


@pytest.mark.parametrize(
    ("lib", "tmp", "ok"),
    [("lib", "lib/temp", True), ("lib", "lib", False), ("lib/sub", "lib", False), ("lib", "other", True)],
)
def test_temp_may_be_inside_library(tmp_path: Path, lib: str, tmp: str, ok: bool) -> None:
    cfg = ConfigSettings(tmp_path / "config.toml", check_interval=0)
    for d in {lib, tmp}:
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.paths.library_root, body.paths.temp_dir = lib, tmp
    if ok:
        cfg.update(body)
        assert cfg.temp_dir == tmp_path / tmp
    else:
        with pytest.raises(AppError) as ei:
            cfg.update(body)
        assert "[paths.temp_dir]" in ei.value.message


def test_excluded_from_settings_api(env: Path, cfg: ConfigSettings) -> None:
    """設定 API から除外を変えると config.toml に入る。隠しフォルダと temp は [training.excluded] で拒否。"""
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.training.excluded = ["A", "消えた/フォルダ"]  # 存在しないフォルダも受け付ける
    cfg.update(body)
    assert ConfigSettings(env / "config.toml").excluded_paths() == ["A", "消えた/フォルダ"]
    (env / "library" / "inbox").mkdir()
    body.paths.temp_dir = str(env / "library" / "inbox")
    body.training.excluded = []
    cfg.update(body)  # temp を正解ルートの配下に置くのは可
    for bad in ([".cache"], ["A/.git"], ["inbox"], ["inbox/sub"]):
        body.training.excluded = bad
        with pytest.raises(AppError) as ei:
            cfg.update(body)
        assert ei.value.code == "INVALID_SETTINGS"
        assert ei.value.message.startswith("[training.excluded]")
        with pytest.raises(AppError):
            cfg.set_excluded_paths(bad)
    assert ConfigSettings(env / "config.toml").excluded_paths() == []


def test_head_saved_to_config_without_the_key(env: Path, cfg: ConfigSettings) -> None:
    """学習方法（classifier.head）。キーのない古い config.toml では既定の mlp、保存するとキーが足される。"""
    path = env / "config.toml"
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if not ln.startswith("head =")]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert "head" not in path.read_text(encoding="utf-8") and cfg.head == "mlp"
    body = cfg.snapshot().settings.model_copy(deep=True)
    body.classifier.head = "logreg"
    assert cfg.update(body).settings.classifier.head == "logreg"
    assert 'head = "logreg"' in path.read_text(encoding="utf-8") and "# 候補数" in path.read_text(encoding="utf-8")
    assert cfg.head == "logreg" and ConfigSettings(path).head == "logreg"
    # 手で不正な値に書き換えたら、直前の有効値を使い続ける
    path.write_text(path.read_text(encoding="utf-8").replace('head = "logreg"', 'head = "svm"'), encoding="utf-8")
    assert cfg.head == "logreg" and cfg.snapshot().warnings
