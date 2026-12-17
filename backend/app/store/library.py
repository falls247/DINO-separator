"""正解フォルダの走査・除外・ツリー（TD）。LibraryIndex の実装。

構築：`LibraryStore(db, settings, path_guard)`。呼ぶたびに再走査し、除外を反映した結果を返す。
ファイルは読むだけ（フォルダ作成 `create_folder` を除く）。
"""

from __future__ import annotations

import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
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
    ProgressDetail,
    ProgressFn,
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
# フォルダ列挙の並列数（実測：9.6 万ファイルで 1 本 15 秒、8 本 4 秒）
WALK_WORKERS = 8
# 走査の進捗を報告する間隔（秒）。最初と最後は必ず報告する
REPORT_SECONDS = 0.5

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
    sha256: str | None  # 軽い走査では images テーブルにある値だけ。未計算なら None

    @property
    def target(self) -> str:
        return self.rel_dir.split("/", 1)[0]


@dataclass
class LibraryScan:
    folders: list[str] = field(default_factory=list)  # 空フォルダを含む全フォルダ（隠しを除く。辿ったリンクを含む）
    images: list[ScannedImage] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)  # (相対パス, 理由)
    # images テーブルの行（パス -> (sha256, サイズ, 更新時刻)）と、stat した画像の (サイズ, 更新時刻)
    known: dict[str, tuple[str, int, int]] = field(default_factory=dict)
    stats: dict[str, tuple[int, int]] = field(default_factory=dict)
    # 先に届かないリンク（ドライブ未接続など）の相対パス。配下の images の行は消さない
    unreached: list[str] = field(default_factory=list)


@dataclass
class _Listing:
    folders: list[tuple[Path, str]] = field(default_factory=list)
    links: list[tuple[Path, str, Path]] = field(default_factory=list)  # (パス, 相対パス, 解決したリンク先)
    unreached: list[str] = field(default_factory=list)
    files: list[tuple[Path, str, os.stat_result | None]] = field(default_factory=list)
    unreadable: list[tuple[str, str]] = field(default_factory=list)


def overlaps(a: Path, b: Path) -> bool:
    """a と b が同じか、どちらかがもう一方の配下か。"""
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def normalize_rel(path: str) -> str:
    """相対パスを posix 形式にそろえ、前後のスラッシュを除く。"""
    return path.strip().replace("\\", "/").strip("/")


def _covered(path: str, roots: Set[str]) -> bool:
    """path が roots のいずれか、またはその配下か。"""
    parts = path.split("/")
    return any("/".join(parts[:i]) in roots for i in range(1, len(parts) + 1))


def _stale_rows(
    scan: LibraryScan, root: Path, failed: set[str], keep: Sequence[Path] = ()
) -> list[str]:
    """最後まで走査したあとに images から消す行のパス。

    消すのは、正解ルートの配下にあって今回見つからなかった（または読めなかった）行だけ。
    正解ルートの外の行は残す（正解ルートを切り替えて戻したときに再計算しないため）。keep の配下も残す。
    配下かどうかは文字列の前方一致ではなく Path の成分で判定する（/a/b と /a/bc を取り違えない）。
    """
    seen = {str(i.abs_path) for i in scan.images}
    out: list[str] = []
    for p in scan.known:
        if p in seen and p not in failed:
            continue
        path = Path(p)
        if path.is_relative_to(root) and not any(path.is_relative_to(k) for k in keep):
            out.append(p)
    return out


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

    def scan(self, *, hash_missing: bool = False, on_progress: ProgressFn | None = None) -> LibraryScan:
        """正解ルートを再帰走査する。

        既定（hash_missing=False）は軽い走査：フォルダの一覧だけを読み、ファイルを開かず stat もしない。
        sha256 は images テーブルにある値（パスで引く）を使い、なければ None。DB は書き換えない。
        hash_missing=True は学習用：stat して (パス, サイズ, 更新時刻) が変わった画像と未計算の画像の
        ハッシュを計算し、images に書く。消えた画像の行は、最後まで走査できたときだけ消す。

        temp フォルダが正解ルートの配下にあれば、その中には入らない（受信箱の画像を正解データ・
        振り分け先・ツリーに混ぜないため）。
        """
        if not hash_missing:
            return self._walk(with_stat=False)  # 除外フォルダも列挙する（ツリーで除外を外せるように）
        with _SCAN_LOCK:  # 重い走査だけ直列化する（軽い走査をハッシュ計算の後ろで待たせない）
            return self._hash_scan(on_progress)

    def _walk(
        self,
        *,
        with_stat: bool,
        skip: frozenset[str] = frozenset(),
        on_found: Callable[[int], None] | None = None,
    ) -> LibraryScan:
        """フォルダを並列に列挙する（9P などの遅いファイルシステムでは往復の待ちが支配的なため）。

        skip（正解ルートからの相対パス）の配下には入らない。on_found には見つけた画像数の累計を渡す。

        ディレクトリへのリンクは、実フォルダを列挙し終えてから相対パスの順に辿る（どれを辿るかを
        並列の順序に左右させないため）。辿らないのは PathGuard.link_target_ok でないものと、辿り済みの
        リンク先と重なるもの（同じ先への2本目・ループ）。ファイルへのリンクは辿らない。
        画像のパスはリンクを解決しない形（正解ルート/リンク名/...）で返す。
        """
        root = self._root()
        result = LibraryScan()
        if not root.is_dir():
            return result
        temp_rel = self._temp_rel(root)
        with self._db.connect() as conn:
            known = {
                r["path"]: (r["sha256"], r["size_bytes"], r["mtime_ns"])
                for r in conn.execute("SELECT path, sha256, size_bytes, mtime_ns FROM images")
            }
        result.known = known

        def list_folder(folder: Path, rel: str) -> _Listing:
            out = _Listing()
            try:
                entries = list(os.scandir(folder))
            except OSError as e:
                out.unreadable.append((rel, f"cannot read folder: {e.strerror or e}"))
                return out
            for entry in entries:
                if is_hidden(entry.name):
                    continue
                try:
                    if entry.is_symlink():
                        sub = f"{rel}/{entry.name}" if rel else entry.name
                        if sub == temp_rel or _covered(sub, skip):
                            continue
                        if entry.is_dir():
                            real = Path(os.path.realpath(entry.path))
                            out.links.append((Path(entry.path), sub, real))
                        elif not os.path.exists(entry.path):  # 先に届かない（未接続のドライブなど）
                            out.unreached.append(sub)
                            out.unreadable.append((sub, "link target not found"))
                        continue  # ファイルへのリンクは辿らない
                    if entry.is_dir(follow_symlinks=False):
                        sub = f"{rel}/{entry.name}" if rel else entry.name
                        # temp は走査しない（学習・候補・ツリーから外す）
                        if sub != temp_rel and not _covered(sub, skip):
                            out.folders.append((Path(entry.path), sub))
                        continue
                    if not rel or not entry.is_file(follow_symlinks=False):
                        continue  # 正解ルート直下のファイルは対象外
                    if not has_image_ext(entry.name):
                        continue
                    st = entry.stat(follow_symlinks=False) if with_stat else None
                except OSError as e:
                    out.unreadable.append((f"{rel}/{entry.name}", str(e.strerror or e)))
                    continue
                out.files.append((Path(entry.path), rel, st))
            return out

        followed: list[Path] = []  # 辿ったリンクの先
        with ThreadPoolExecutor(max_workers=WALK_WORKERS) as ex:
            pending = [ex.submit(list_folder, root, "")]
            links: list[tuple[Path, str, Path]] = []
            while pending or links:
                if not pending:  # 実フォルダを列挙し終えたら、見つかったリンクを順に辿る
                    for path, sub, real in sorted(links, key=lambda x: x[1]):
                        if not self._guard.link_target_ok(real) or any(
                            overlaps(real, f) for f in followed
                        ):
                            continue
                        followed.append(real)
                        result.folders.append(sub)
                        pending.append(ex.submit(list_folder, path, sub))
                    links = []
                    continue
                listing = pending.pop().result()
                result.unreadable.extend(listing.unreadable)
                result.unreached.extend(listing.unreached)
                links.extend(listing.links)
                for path, sub in listing.folders:
                    result.folders.append(sub)
                    pending.append(ex.submit(list_folder, path, sub))
                for path, rel, st in listing.files:
                    hit = known.get(str(path))
                    sha = hit[0] if hit is not None else None
                    if st is not None:
                        result.stats[str(path)] = (st.st_size, st.st_mtime_ns)
                        if hit is not None and (hit[1], hit[2]) != (st.st_size, st.st_mtime_ns):
                            sha = None  # 内容が変わった可能性がある
                    result.images.append(ScannedImage(path, rel, sha))
                if on_found is not None:
                    on_found(len(result.images))
        result.folders.sort()
        result.images.sort(key=lambda i: (i.rel_dir, i.abs_path.name))
        return result

    def _flush(self, upserts: list[tuple[str, str, int, int, int, int]]) -> None:
        if upserts:
            with self._db.transaction() as conn:
                conn.executemany(_UPSERT_SQL, upserts)
            upserts.clear()

    def _hash_scan(self, on_progress: ProgressFn | None) -> LibraryScan:
        # 除外フォルダと該当なし保存先は学習に使わないので、中に入らない（stat もハッシュもしない）
        root = self._root()
        unknown = self._unknown_rel(root)
        skip = frozenset(self.excluded_set() | ({unknown} if unknown is not None else set()))
        report = on_progress or (lambda *_: None)
        # 1段目：stat して一覧を作る（全体の量はここが終わるまで分からない。total は 0）
        listing = ProgressDetail(stage="listing")
        report(0, 0, "scan", listing)
        last_report = time.monotonic()

        def found(n: int) -> None:
            nonlocal last_report
            now = time.monotonic()
            if now - last_report >= REPORT_SECONDS:
                report(n, 0, "scan", listing)
                last_report = now

        scan = self._walk(with_stat=True, skip=skip, on_found=found)
        # 2段目：ハッシュが必要な画像だけを読む。計算済みの画像は cached に数え、total・バイト数に入れない
        todo = [i for i in scan.images if i.sha256 is None]
        total = len(todo)
        n_cached = len(scan.images) - total
        bytes_total = sum(scan.stats[str(i.abs_path)][0] for i in todo)
        bytes_done = 0

        def detail() -> ProgressDetail:
            return ProgressDetail(
                stage="hashing",
                todo=total,
                computed=len(hashed),
                cached=n_cached,
                failed=len(failed),
                bytes_done=bytes_done,
                bytes_total=bytes_total,
            )

        hashed: dict[str, str] = {}
        failed: set[str] = set()
        report(0, total, "scan", detail())
        upserts: list[tuple[str, str, int, int, int, int]] = []
        last_flush = last_report = time.monotonic()
        for n, img in enumerate(todo, 1):
            key = str(img.abs_path)
            size, mtime = scan.stats[key]
            bytes_done += size
            try:
                header = read_image_header(img.abs_path)
                sha = sha256_file(img.abs_path)
            except (ValueError, OSError) as e:
                scan.unreadable.append((f"{img.rel_dir}/{img.abs_path.name}", str(e)))
                failed.add(key)
            else:
                hashed[key] = sha
                upserts.append((key, sha, size, mtime, header.width, header.height))
            now = time.monotonic()
            if len(upserts) >= FLUSH_EVERY or now - last_flush >= FLUSH_SECONDS:
                self._flush(upserts)
                last_flush = now
            if now - last_report >= REPORT_SECONDS:
                try:
                    report(n, total, "scan", detail())
                except BaseException:
                    self._flush(upserts)  # 中止（JOB_CANCELLED は進捗の報告から送出される）でも計算済みを残す
                    raise
                last_report = now
        # 消えた画像の行は、走査を最後まで終えたときだけ消す（途中で止まった走査では判断できない）
        # 入らなかったフォルダの行は残す（除外を外したときに再計算しない）。先に届かないリンクの配下も残す
        keep = [root / s for s in (*skip, *scan.unreached)]
        stale = [(p,) for p in _stale_rows(scan, root, failed, keep)]
        with self._db.transaction() as conn:
            conn.executemany(_UPSERT_SQL, upserts)
            conn.executemany("DELETE FROM images WHERE path = ?", stale)
        scan.images = [
            ScannedImage(i.abs_path, i.rel_dir, i.sha256 or hashed[str(i.abs_path)])
            for i in scan.images
            if str(i.abs_path) not in failed
        ]
        report(total, total, "scan", detail())  # 最後は必ず done == total で終える
        return scan

    # -------------------------------------------------------------- 除外
    def locate_training_image(self, sha256: str) -> Path | None:
        """sha256 の画像の現在の場所。正解ルートの中で学習対象のものだけ（移動・削除・除外済みは None）。"""
        with self._db.connect() as conn:
            rows = conn.execute(
                "SELECT path FROM images WHERE sha256 = ? ORDER BY path", (sha256,)
            ).fetchall()
        root = self._root()
        excluded = self.excluded_set()
        unknown = self._unknown_rel(root)
        skip = excluded | ({unknown} if unknown is not None else set())
        for row in rows:
            path = Path(row["path"])
            try:
                rel = self._guard.to_library_rel(path)
            except AppError:
                continue
            parts = rel.split("/")
            if len(parts) < 2 or any(is_hidden(p) for p in parts):
                continue  # 正解ルート直下（分類対象に属さない）・隠しは学習対象外
            if _covered("/".join(parts[:-1]), skip):
                continue
            if path.is_file():
                return path
        return None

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
    def training_samples(self, on_progress: ProgressFn | None = None) -> list[TrainingSample]:
        """未計算のハッシュを計算してから返す（進捗は phase=scan）。読めない画像は含めない。"""
        scan = self.scan(hash_missing=True, on_progress=on_progress)
        active, _, _ = self._active_images(scan, self._root())
        return [
            TrainingSample(ImageRef(i.sha256, i.abs_path), i.target, i.rel_dir)
            for i in active
            if i.sha256 is not None
        ]

    def summary(self) -> LibrarySummary:
        """軽い走査による要約。ハッシュ未計算の画像は n_unhashed に数え、重複の判定から外す。"""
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
            n_unhashed=sum(1 for i in active if i.sha256 is None),
            sha256s=frozenset(i.sha256 for i in active if i.sha256 is not None),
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
        # 重複はハッシュ計算済みの画像だけで判定する（軽い走査ではファイルを開かないため）
        sha_count = Counter(i.sha256 for i in active if i.sha256 is not None)
        dup_by_dir = Counter(
            i.rel_dir for i in active if i.sha256 is not None and sha_count[i.sha256] > 1
        )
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
                n_unhashed=summary.n_unhashed,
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
