"""正解フォルダの走査・除外・ツリー（TD）。LibraryIndex の実装。

構築：`LibraryStore(db, settings, path_guard)`。呼ぶたびに再走査し、除外を反映した結果を返す。
ファイルは読むだけ（フォルダ作成 `create_folder` を除く）。
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from app.contracts.api_models import (
    ExclusionsResponse,
    LibraryTreeResponse,
    LibraryTreeSummary,
    TreeNode,
    UnreadableImage,
)
from app.contracts.errors import AppError
from app.contracts.interfaces import PathGuard, Settings
from app.contracts.types import (
    ImageRef,
    LibrarySummary,
    LibraryWarning,
    TrainingSample,
)
from app.store.db import Database
from app.store.fsops import has_image_ext, is_hidden, read_image_header, sha256_file

# 走査はプロセス内で1本ずつ。同時に来た要求は先の走査が書いたハッシュを使う（同じ画像を二重に読まない）。
# LibraryStore は要求ごとに作られるため、ロックはモジュールに置く。
_SCAN_LOCK = threading.Lock()
# 計算したハッシュは走査の途中でも書き込む。中断（要求の切断・再起動・例外）しても次の走査で再計算しない。
FLUSH_EVERY = 200
FLUSH_SECONDS = 5.0

_UPSERT_SQL = (
    "INSERT INTO images(path, sha256, size_bytes, mtime_ns, width, height) "
    "VALUES (?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET "
    "sha256=excluded.sha256, size_bytes=excluded.size_bytes, "
    "mtime_ns=excluded.mtime_ns, width=excluded.width, height=excluded.height"
)


@dataclass(frozen=True)
class ScannedImage:
    abs_path: Path
    rel_dir: str  # 画像のあるフォルダの、正解ルートからの相対パス（posix）
    sha256: str
    size_bytes: int
    mtime_ns: int
    width: int
    height: int

    @property
    def target(self) -> str:
        return self.rel_dir.split("/", 1)[0]


@dataclass
class LibraryScan:
    folders: list[str] = field(default_factory=list)  # 空フォルダを含む全フォルダ（隠し・リンクを除く）
    images: list[ScannedImage] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # (相対パス, 理由)


def normalize_rel(path: str) -> str:
    """相対パスを posix 形式にそろえ、前後のスラッシュを除く。"""
    return path.strip().replace("\\", "/").strip("/")


def _covered(path: str, roots: set[str]) -> bool:
    """path が roots のいずれか、またはその配下か。"""
    parts = path.split("/")
    return any("/".join(parts[:i]) in roots for i in range(1, len(parts) + 1))


class LibraryStore:
    def __init__(self, db: Database, settings: Settings, path_guard: PathGuard) -> None:
        self._db = db
        self._settings = settings
        self._guard = path_guard

    # -------------------------------------------------------------- 走査
    def _root(self) -> Path:
        return self._settings.library_root.resolve()

    def _unknown_rel(self, root: Path) -> str | None:
        """該当なし保存先が正解ルートの配下にある場合のその相対パス。外・未設定なら None。"""
        dest = self._guard.resolve_unknown_dest()
        if dest is None:
            return None
        dest = dest.resolve()
        if dest == root or not dest.is_relative_to(root):
            return None
        return dest.relative_to(root).as_posix()

    def _temp_rel(self, root: Path) -> str | None:
        """temp フォルダが正解ルートの配下にある場合のその相対パス。外なら None。"""
        temp = self._settings.temp_dir.resolve()
        if temp == root or not temp.is_relative_to(root):
            return None
        return temp.relative_to(root).as_posix()

    def scan(self) -> LibraryScan:
        """正解ルートを再帰走査する。(パス, サイズ, 更新時刻) が同じ画像のハッシュは再計算しない。

        temp フォルダが正解ルートの配下にあれば、その中には入らない（受信箱の画像を正解データ・
        振り分け先・ツリーに混ぜないため）。
        """
        with _SCAN_LOCK:
            return self._scan_locked()

    def _flush(self, upserts: list[tuple[str, str, int, int, int, int]]) -> None:
        if upserts:
            with self._db.transaction() as conn:
                conn.executemany(_UPSERT_SQL, upserts)
            upserts.clear()

    def _scan_locked(self) -> LibraryScan:
        root = self._root()
        temp_rel = self._temp_rel(root)
        result = LibraryScan()
        if not root.is_dir():
            return result
        with self._db.connect() as conn:
            cache = {
                r["path"]: (r["size_bytes"], r["mtime_ns"], r["sha256"], r["width"], r["height"])
                for r in conn.execute(
                    "SELECT path, size_bytes, mtime_ns, sha256, width, height FROM images"
                )
            }
        upserts: list[tuple[str, str, int, int, int, int]] = []
        last_flush = time.monotonic()
        seen: set[str] = set()
        stack: list[tuple[Path, str]] = [(root, "")]
        while stack:
            folder, rel = stack.pop()
            try:
                entries = sorted(os.scandir(folder), key=lambda e: e.name)
            except OSError as e:
                result.unreadable.append((rel, f"cannot read folder: {e.strerror or e}"))
                continue
            for entry in entries:
                if is_hidden(entry.name):
                    continue
                try:
                    if entry.is_symlink():
                        continue  # リンクは辿らない（範囲外を読まない・二重計上しない）
                    if entry.is_dir(follow_symlinks=False):
                        sub = f"{rel}/{entry.name}" if rel else entry.name
                        if sub == temp_rel:
                            continue  # temp は走査しない（学習・候補・ツリーから外す）
                        result.folders.append(sub)
                        stack.append((Path(entry.path), sub))
                        continue
                    if not rel or not entry.is_file(follow_symlinks=False):
                        continue  # 正解ルート直下のファイルは対象外
                    if not has_image_ext(entry.name):
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError as e:
                    result.unreadable.append((f"{rel}/{entry.name}", str(e.strerror or e)))
                    continue
                key = str(Path(entry.path))
                hit = cache.get(key)
                try:
                    if hit is not None and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
                        sha, w, h = hit[2], hit[3], hit[4]
                    else:
                        header = read_image_header(Path(entry.path))
                        sha, w, h = sha256_file(Path(entry.path)), header.width, header.height
                        upserts.append((key, sha, st.st_size, st.st_mtime_ns, w, h))
                        if (
                            len(upserts) >= FLUSH_EVERY
                            or time.monotonic() - last_flush >= FLUSH_SECONDS
                        ):
                            self._flush(upserts)
                            last_flush = time.monotonic()
                except (ValueError, OSError) as e:
                    result.unreadable.append((f"{rel}/{entry.name}", str(e)))
                    continue
                seen.add(key)
                result.images.append(
                    ScannedImage(Path(entry.path), rel, sha, st.st_size, st.st_mtime_ns, w, h)
                )
        # 消えた画像の行は、走査を最後まで終えたときだけ消す（途中で止まった走査では判断できない）
        stale = [(p,) for p in cache if p not in seen]
        if upserts or stale:
            with self._db.transaction() as conn:
                conn.executemany(_UPSERT_SQL, upserts)
                conn.executemany("DELETE FROM images WHERE path = ?", stale)
        result.folders.sort()
        result.images.sort(key=lambda i: (i.rel_dir, i.abs_path.name))
        return result

    # -------------------------------------------------------------- 除外
    def excluded_set(self) -> set[str]:
        return {p for p in (normalize_rel(x) for x in self._settings.excluded_paths()) if p}

    def _active_images(
        self, scan: LibraryScan, root: Path
    ) -> tuple[list[ScannedImage], set[str], str | None]:
        """学習対象の画像（除外・該当なし保存先を除く）、除外集合、該当なし保存先の相対パス。"""
        excluded = self.excluded_set()
        unknown = self._unknown_rel(root)
        active = [
            i
            for i in scan.images
            if not _covered(i.rel_dir, excluded)
            and not (unknown is not None and _covered(i.rel_dir, {unknown}))
        ]
        return active, excluded, unknown

    def set_exclusions(self, paths: list[str]) -> ExclusionsResponse:
        """除外を保存する（config.toml への書き込みは Settings 経由）。消えたフォルダも受け付ける。"""
        out: set[str] = set()
        for raw in paths:
            rel = normalize_rel(raw)
            if not rel:
                continue
            self._guard.resolve_library(rel)  # 範囲外は PATH_OUT_OF_ROOT
            if any(is_hidden(part) for part in rel.split("/")):
                raise AppError("INVALID_NAME", f"hidden folder cannot be excluded: {raw}")
            out.add(rel)
        normalized = sorted(out)
        self._settings.set_excluded_paths(normalized)
        return ExclusionsResponse(excluded=normalized)

    # -------------------------------------------------------------- LibraryIndex
    def training_samples(self) -> list[TrainingSample]:
        scan = self.scan()
        active, _, _ = self._active_images(scan, self._root())
        return [
            TrainingSample(ImageRef(i.sha256, i.abs_path), i.target, i.rel_dir) for i in active
        ]

    def summary(self) -> LibrarySummary:
        scan = self.scan()
        active, _, _ = self._active_images(scan, self._root())
        return self._summarize(active)

    def _summarize(self, active: list[ScannedImage]) -> LibrarySummary:
        counts = Counter(i.rel_dir for i in active)
        return LibrarySummary(
            n_targets=len({i.target for i in active}),
            n_destinations=len(counts),
            n_images=len(active),
            warnings=self._warnings(active, counts),
        )

    def _warnings(self, active: list[ScannedImage], counts: Counter[str]) -> list[LibraryWarning]:
        out: list[LibraryWarning] = []
        min_size = self._settings.min_class_size
        for path in sorted(counts):
            n = counts[path]
            if n == 1:
                out.append(
                    LibraryWarning("SINGLE_IMAGE_EXCLUDED", path, f"{path}: 画像が1枚のみ")
                )
            elif n < min_size:
                out.append(
                    LibraryWarning("FEW_IMAGES", path, f"{path}: 画像が少ない（{n}枚）")
                )
        sha_count = Counter(i.sha256 for i in active)
        dup_by_dir = Counter(i.rel_dir for i in active if sha_count[i.sha256] > 1)
        for path in sorted(dup_by_dir):
            out.append(
                LibraryWarning("DUPLICATES", path, f"{path}: 重複画像 {dup_by_dir[path]} 枚")
            )
        return out

    # -------------------------------------------------------------- ツリー
    def tree(self) -> LibraryTreeResponse:
        root = self._root()
        scan = self.scan()
        active, excluded, unknown = self._active_images(scan, root)
        direct = Counter(i.rel_dir for i in scan.images)
        warn_by_path: dict[str, list[str]] = {}
        for w in self._warnings(active, Counter(i.rel_dir for i in active)):
            warn_by_path.setdefault(w.path, []).append(w.code)

        children_of: dict[str, list[str]] = {"": []}
        for f in scan.folders:
            children_of.setdefault(f, [])
            children_of.setdefault(f.rpartition("/")[0], []).append(f)

        def build(path: str) -> tuple[TreeNode, int]:
            kids: list[TreeNode] = []
            total = direct.get(path, 0)
            for child in sorted(children_of.get(path, [])):
                node, child_total = build(child)
                kids.append(node)
                if not node.is_unknown_dest:
                    total += child_total  # 該当なし保存先の画像は親の合計に含めない
            is_unknown = unknown is not None and path != "" and _covered(path, {unknown})
            ex_self = path in excluded
            parent = path.rpartition("/")[0]
            ex_parent = parent != "" and _covered(parent, excluded)
            inactive = ex_self or ex_parent or is_unknown
            node = TreeNode(
                path=path,
                name=path.rpartition("/")[2],
                direct_count=direct.get(path, 0),
                total_count=total,
                excluded=ex_self,
                excluded_by_parent=ex_parent,
                is_unknown_dest=is_unknown,
                warnings=[] if inactive else warn_by_path.get(path, []),
                children=kids,
            )
            return node, total

        root_node, _ = build("")
        summary = self._summarize(active)
        return LibraryTreeResponse(
            root=root_node,
            summary=LibraryTreeSummary(
                n_targets=summary.n_targets,
                n_destinations=summary.n_destinations,
                n_images=summary.n_images,
            ),
            unreadable=[UnreadableImage(path=p, reason=r) for p, r in scan.unreadable],
        )

    # -------------------------------------------------------------- フォルダ作成
    def create_folder(self, parent: str, name: str) -> tuple[str, bool]:
        """正解ルート配下に1階層だけ作る。親が存在しなければ NOT_FOUND（上位は作らない）。"""
        clean = self._guard.validate_folder_name(name)
        if is_hidden(clean):
            raise AppError("INVALID_NAME", f"invalid folder name: {name!r}")
        parent_abs = self._guard.resolve_library(normalize_rel(parent))
        root = self._root()
        if not (parent_abs == root or parent_abs.is_relative_to(root)):
            raise AppError("PATH_OUT_OF_ROOT", f"path is outside the library: {parent}")
        if not parent_abs.is_dir():
            raise AppError("NOT_FOUND", f"parent folder not found: {parent}")
        target = parent_abs / clean
        temp = self._settings.temp_dir.resolve()
        if target.resolve() == temp or target.resolve().is_relative_to(temp):
            raise AppError("PATH_OUT_OF_ROOT", f"cannot create a folder in the temp folder: {parent}")
        created = True
        try:
            target.mkdir()
        except FileExistsError:
            if target.is_symlink() or not target.is_dir():
                raise AppError("INVALID_NAME", f"a file with this name exists: {clean}") from None
            created = False
        rel = target.relative_to(root).as_posix()
        return rel, created
