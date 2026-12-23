"""Workspace 文件与版本管理模块：统一路径边界、快照/Diff/回滚与 worktree/copy 隔离副本。"""

import contextlib
import difflib
import errno
import hashlib
import os
import shutil
import stat
import subprocess
import tempfile
import weakref
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Literal, TypeAlias

WorkspaceMode: TypeAlias = Literal["direct", "worktree", "copy"]
FileChangeKind: TypeAlias = Literal["added", "modified", "deleted"]

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".transcripts",
        ".basalt",
        "node_modules",
        "dist",
        "build",
    }
)
_DEFAULT_IGNORE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo"})
_VALID_MODES: frozenset[str] = frozenset({"direct", "worktree", "copy"})
_HASH_CHUNK_BYTES: int = 65_536


class WorkspaceError(RuntimeError):
    """工作区路径越界、隔离创建、快照回滚或合回失败时抛出的统一异常。"""


def _utc_now_iso() -> str:
    """返回秒级精度的 ISO-8601 UTC 时间戳字符串。"""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _decode_utf8_if_text(data: bytes) -> str | None:
    """尝试按 UTF-8 文本解码字节；含 NUL 或解码失败时视为二进制返回 None。"""
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _compute_unified_diff(rel_path: str, old_bytes: bytes | None, new_bytes: bytes | None) -> str:
    """生成单个文件的 unified diff，二进制文件返回占位说明。"""
    old_text = "" if old_bytes is None else _decode_utf8_if_text(old_bytes)
    new_text = "" if new_bytes is None else _decode_utf8_if_text(new_bytes)
    if old_text is None or new_text is None:
        return "(binary file changed)"

    old_label = "/dev/null" if old_bytes is None else f"a/{rel_path}"
    new_label = "/dev/null" if new_bytes is None else f"b/{rel_path}"
    lines = list(
        difflib.unified_diff(
            old_text.splitlines(keepends=True),
            new_text.splitlines(keepends=True),
            fromfile=old_label,
            tofile=new_label,
        )
    )
    return "".join(lines).rstrip("\n")


def _directory_id(path: Path) -> tuple[int, int]:
    """校验根目录仍是实体目录，并返回用于识别目录替换的设备号与 inode。"""
    try:
        info = path.lstat()
    except OSError as exc:
        raise WorkspaceError(f"Cannot access workspace directory '{path}': {exc}") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise WorkspaceError(f"Not a workspace directory: '{path}'.")
    return info.st_dev, info.st_ino


def _raise_walk_error(exc: OSError) -> None:
    """禁止 os.walk 静默跳过无法扫描的子树。"""
    raise WorkspaceError(f"Cannot scan workspace: {exc}") from exc


def _walk_managed(root: Path, ignore_dirs: frozenset[str]) -> Iterator[tuple[Path, list[Path]]]:
    """让快照与隔离复制共用文件筛选规则，同时保留空目录。"""
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise_walk_error, followlinks=False):
        current = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if d not in ignore_dirs)
        files = []
        for name in sorted(filenames):
            path = current / name
            if path.suffix.lower() in _DEFAULT_IGNORE_SUFFIXES:
                continue
            try:
                resolved = path.resolve(strict=True)
                if not resolved.is_relative_to(root):
                    continue
                info = path.stat()
            except (OSError, RuntimeError) as exc:
                # Python 3.13 之前，resolve 遇到循环链接会抛出 RuntimeError。
                invalid_link = isinstance(exc, RuntimeError) or exc.errno in (
                    errno.ENOENT,
                    errno.ENOTDIR,
                    errno.ELOOP,
                )
                if invalid_link and path.is_symlink():
                    continue
                raise WorkspaceError(f"Cannot inspect '{path}': {exc}") from exc
            if stat.S_ISREG(info.st_mode):
                files.append(path)
        yield current, files


def _cleanup_empty_parents(path: Path, stop_at: Path) -> None:
    """向上清理因删除文件产生的空目录，绝不删除 `stop_at` 根目录本身。"""
    current = path.parent
    while current != stop_at and current.is_relative_to(stop_at):
        try:
            current.rmdir()
        except OSError:
            break
        current = current.parent


def _prepare_file_changes(
    root: Path, removals: set[Path], writes: list[Path], ignore_dirs: frozenset[str]
) -> None:
    """先预检全部路径，再删除计划内文件。目录仅在确认已空后移除。"""
    directories: list[Path] = []
    try:
        for path in [*removals, *writes]:
            parent = root
            for part in path.relative_to(root).parts[:-1]:
                parent /= part
                if parent.is_symlink():
                    raise WorkspaceError(f"Refusing to traverse symlink '{parent}'.")
                if parent.exists() and not parent.is_dir() and parent not in removals:
                    raise WorkspaceError(f"Unexpected file blocking write: '{parent}'.")

        for path in writes:
            if not path.is_dir():
                continue
            if path.is_symlink() or path.name in ignore_dirs:
                raise WorkspaceError(f"Refusing to replace unmanaged directory '{path}'.")
            # 检查真实目录的全部内容，不能沿用快照的忽略规则来隐藏冲突。
            for current, dirs, files in os.walk(path, onerror=_raise_walk_error):
                directory = Path(current)
                directories.append(directory)
                for name in dirs:
                    child = directory / name
                    if name in ignore_dirs or child.is_symlink():
                        raise WorkspaceError(f"Refusing to remove unmanaged directory '{child}'.")
                for name in files:
                    if directory / name not in removals:
                        raise WorkspaceError(
                            f"Refusing to remove unmanaged file '{directory / name}'."
                        )

        for path in sorted(removals):
            if path.is_symlink() or path.is_file():
                path.unlink()
                _cleanup_empty_parents(path, root)
        for directory in reversed(directories):
            with contextlib.suppress(FileNotFoundError):
                directory.rmdir()
        for path in writes:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_symlink():
                path.unlink()
    except OSError as exc:
        raise WorkspaceError(f"Cannot prepare workspace changes: {exc}") from exc


def _run_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """在指定目录运行 git 子命令并返回结果。"""
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def _is_git_repo_with_head(path: Path) -> bool:
    """探测目标路径是否为存在有效 HEAD 提交的 Git 仓库。"""
    try:
        proc = _run_git(path, "rev-parse", "--verify", "HEAD")
    except OSError:
        return False
    return proc.returncode == 0


@dataclass(frozen=True, slots=True)
class LargeFileMeta:
    """超过快照字节上限的大文件元数据（仅记录体积与 SHA-256 摘要，避免占用快照内存）。"""

    size: int
    sha256: str


def _hash_bytes(data: bytes) -> LargeFileMeta:
    """计算内存字节串的体积与 SHA-256 摘要。"""
    return LargeFileMeta(size=len(data), sha256=hashlib.sha256(data).hexdigest())


def _hash_file_streaming(file_path: Path) -> LargeFileMeta:
    """流式计算大文件的体积与 SHA-256 摘要，避免将整文件载入内存。"""
    hasher = hashlib.sha256()
    total_size = 0
    with file_path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            total_size += len(chunk)
            hasher.update(chunk)
    return LargeFileMeta(size=total_size, sha256=hasher.hexdigest())


@dataclass(frozen=True, slots=True)
class FileChange:
    """单个受管文件的变更记录与可选 unified diff。"""

    path: str
    kind: FileChangeKind
    diff: str = ""


@dataclass(frozen=True, slots=True)
class WorkspaceSnapshot:
    """工作区某时刻的文件字节快照（只读）；超限大文件仅保存元数据以控制内存占用。"""

    snapshot_id: str
    label: str
    created_at: str
    file_count: int
    files: Mapping[str, bytes] = field(default_factory=dict)
    large_files: Mapping[str, LargeFileMeta] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))
        object.__setattr__(self, "large_files", MappingProxyType(dict(self.large_files)))


@dataclass(frozen=True, slots=True)
class WorkspaceDiff:
    """当前工作区相对于某个基线快照的变更集合。"""

    base_snapshot_id: str
    changes: tuple[FileChange, ...] = ()

    @property
    def has_changes(self) -> bool:
        """是否存在任何新增、修改或删除变更。"""
        return bool(self.changes)

    @property
    def added(self) -> tuple[FileChange, ...]:
        """返回全部新增文件条目。"""
        return tuple(c for c in self.changes if c.kind == "added")

    @property
    def modified(self) -> tuple[FileChange, ...]:
        """返回全部修改文件条目。"""
        return tuple(c for c in self.changes if c.kind == "modified")

    @property
    def deleted(self) -> tuple[FileChange, ...]:
        """返回全部删除文件条目。"""
        return tuple(c for c in self.changes if c.kind == "deleted")

    def format_summary(self, *, include_diff: bool = False, max_chars: int = 12_000) -> str:
        """格式化变更摘要，可选附带 unified diff 正文。"""
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not self.changes:
            return f"No changes since snapshot '{self.base_snapshot_id}'."

        prefix_map = {"added": "A", "modified": "M", "deleted": "D"}
        lines = [
            f"Changes since '{self.base_snapshot_id}' "
            f"({len(self.added)} added, {len(self.modified)} modified, {len(self.deleted)} deleted):"
        ]
        for change in self.changes:
            lines.append(f"  {prefix_map[change.kind]} {change.path}")
            if include_diff and change.diff:
                lines.append(change.diff)
        return _truncate("\n".join(lines), max_chars)


class Workspace:
    """统一管理工作区路径边界、通用文件快照/Diff/回滚与隔离副本（worktree/copy）。"""

    def __init__(
        self,
        root: Path | str,
        *,
        mode: WorkspaceMode = "direct",
        ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS,
        max_snapshot_file_bytes: int = 2_000_000,
        auto_baseline: bool = True,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Invalid workspace mode '{mode}': expected direct, worktree, or copy."
            )
        if max_snapshot_file_bytes <= 0:
            raise ValueError("max_snapshot_file_bytes must be positive")

        source_root = Path(root).expanduser().resolve()
        if not source_root.exists() or not source_root.is_dir():
            raise WorkspaceError(
                f"Workspace directory does not exist or is not a directory: {source_root}"
            )

        self._source_root = source_root
        self._source_id = _directory_id(source_root)
        self._mode: WorkspaceMode = mode
        self._ignore_dirs = ignore_dirs
        self._max_snapshot_file_bytes = max_snapshot_file_bytes
        self._closed = False
        self._snapshots: list[WorkspaceSnapshot] = []
        self._snapshot_map: dict[str, WorkspaceSnapshot] = {}
        self._snapshot_seq = 0
        self._worktree_dir: Path | None = None

        if mode == "direct":
            self._root = source_root
        elif mode == "copy":
            self._root = self._create_copy_workspace(source_root, ignore_dirs)
        else:
            self._root, self._worktree_dir = self._create_worktree_workspace(source_root)

        self._root_id = _directory_id(self._root)
        self._release_root: Callable[[], object] | None = None
        try:
            # POSIX 可能立即复用已删除目录的 inode。持有副本目录描述符直到关闭。
            if self.is_isolated and hasattr(os, "O_DIRECTORY"):
                try:
                    fd = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY)
                except OSError as exc:
                    raise WorkspaceError(f"Cannot open workspace '{self._root}': {exc}") from exc
                self._release_root = weakref.finalize(self, os.close, fd)
            if auto_baseline:
                self.snapshot(label="baseline")
        except Exception:
            self.close()
            raise

    @classmethod
    def create_isolated(
        cls,
        root: Path | str,
        *,
        prefer_worktree: bool = True,
        ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS,
        max_snapshot_file_bytes: int = 2_000_000,
        auto_baseline: bool = True,
    ) -> "Workspace":
        """创建隔离工作区：含 HEAD 的 Git 仓库优先 `worktree`，否则自动降级为 `copy`。"""
        source_root = Path(root).expanduser().resolve()
        mode: WorkspaceMode = (
            "worktree" if (prefer_worktree and _is_git_repo_with_head(source_root)) else "copy"
        )
        return cls(
            source_root,
            mode=mode,
            ignore_dirs=ignore_dirs,
            max_snapshot_file_bytes=max_snapshot_file_bytes,
            auto_baseline=auto_baseline,
        )

    @staticmethod
    def _create_copy_workspace(source_root: Path, ignore_dirs: frozenset[str]) -> Path:
        """创建过滤忽略目录后的临时拷贝副本目录。"""
        tmp_dir = Path(tempfile.mkdtemp(prefix="basalt-ws-copy-")).resolve()
        try:
            for current_dir, files in _walk_managed(source_root, ignore_dirs):
                target_dir = tmp_dir / current_dir.relative_to(source_root)
                target_dir.mkdir(parents=True, exist_ok=True)
                for src_file in files:
                    shutil.copy2(src_file, target_dir / src_file.name)
        except Exception as exc:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise WorkspaceError(f"Failed to create copy workspace: {exc}") from exc
        return tmp_dir

    @staticmethod
    def _create_worktree_workspace(source_root: Path) -> tuple[Path, Path]:
        """基于 Git HEAD 创建独立分离头 worktree 工作目录；若源路径为子目录则对齐对应前缀。"""
        if not _is_git_repo_with_head(source_root):
            raise WorkspaceError(
                f"Cannot create git worktree: '{source_root}' is not a git repository with a valid HEAD commit."
            )

        try:
            prefix_proc = _run_git(
                source_root, "-c", "core.quotepath=false", "rev-parse", "--show-prefix"
            )
        except OSError as exc:
            raise WorkspaceError(f"Failed to resolve git repository prefix: {exc}") from exc
        if prefix_proc.returncode != 0:
            detail = (prefix_proc.stderr or prefix_proc.stdout).strip()
            raise WorkspaceError(f"Failed to resolve git repository prefix: {detail}")
        rel_prefix = prefix_proc.stdout.strip().strip("/")

        tmp_parent = Path(tempfile.mkdtemp(prefix="basalt-ws-wt-")).resolve()
        worktree_dir = tmp_parent / "tree"
        try:
            proc = _run_git(
                source_root,
                "worktree",
                "add",
                "--detach",
                str(worktree_dir),
                "HEAD",
            )
        except OSError as exc:
            shutil.rmtree(tmp_parent, ignore_errors=True)
            raise WorkspaceError(f"Failed to invoke git worktree: {exc}") from exc

        if proc.returncode != 0:
            shutil.rmtree(tmp_parent, ignore_errors=True)
            detail = (proc.stderr or proc.stdout).strip()
            raise WorkspaceError(f"Failed to create git worktree: {detail}")

        resolved_wt = worktree_dir.resolve()
        if not rel_prefix:
            return resolved_wt, resolved_wt

        scoped_root = (resolved_wt / rel_prefix).resolve()
        if (
            not scoped_root.is_relative_to(resolved_wt)
            or not scoped_root.exists()
            or not scoped_root.is_dir()
        ):
            with contextlib.suppress(OSError):
                _run_git(source_root, "worktree", "remove", "--force", str(resolved_wt))
                _run_git(source_root, "worktree", "prune")
            shutil.rmtree(tmp_parent, ignore_errors=True)
            raise WorkspaceError(
                f"Cannot create git worktree: subdirectory '{rel_prefix}' does not exist in HEAD."
            )
        return scoped_root, resolved_wt

    @property
    def root(self) -> Path:
        """返回当前工作区实际操作的根目录绝对路径。"""
        return self._root

    @property
    def source_root(self) -> Path:
        """返回源工作区根目录绝对路径（direct 模式下等于 root）。"""
        return self._source_root

    @property
    def mode(self) -> WorkspaceMode:
        """返回当前工作区模式。"""
        return self._mode

    @property
    def is_isolated(self) -> bool:
        """返回当前是否处于隔离副本模式（worktree 或 copy）。"""
        return self._mode != "direct"

    @property
    def is_closed(self) -> bool:
        """返回隔离资源是否已释放。"""
        return self._closed

    @property
    def snapshots(self) -> tuple[WorkspaceSnapshot, ...]:
        """返回按创建时间排序的全部快照元数据元组。"""
        return tuple(self._snapshots)

    def _ensure_open(self) -> None:
        """校验工作区尚未关闭，防止释放隔离目录后继续访问或误删源目录。"""
        if self._closed:
            raise WorkspaceError("Workspace is closed.")
        if _directory_id(self._root) != self._root_id:
            raise WorkspaceError(f"Workspace directory was replaced: '{self._root}'.")

    def resolve_path(self, raw_path: str | Path) -> Path:
        """解析路径并校验必须位于当前工作区内，禁止 ../ 或符号链接越界。"""
        self._ensure_open()
        if isinstance(raw_path, str) and not raw_path.strip():
            raise WorkspaceError("Path must be non-empty.")

        candidate = Path(raw_path).expanduser()
        target = (
            candidate.resolve() if candidate.is_absolute() else (self._root / candidate).resolve()
        )
        if not target.is_relative_to(self._root):
            raise WorkspaceError(f"Path '{raw_path}' escapes workspace '{self._root}'.")
        return target

    def list_files(self) -> tuple[str, ...]:
        """有序返回工作区内受管文件的 POSIX 相对路径（跳过忽略目录与越界符号链接）。"""
        self._ensure_open()
        paths = [
            path.relative_to(self._root).as_posix()
            for _, files in _walk_managed(self._root, self._ignore_dirs)
            for path in files
        ]
        self._ensure_open()
        return tuple(sorted(paths))

    def _capture_files(self) -> tuple[dict[str, bytes], dict[str, LargeFileMeta]]:
        """扫描工作区受管文件：小文件缓存完整字节，超限大文件仅记录体积与流式 SHA-256。"""
        captured: dict[str, bytes] = {}
        large_files: dict[str, LargeFileMeta] = {}
        for rel_path in self.list_files():
            file_path = self._root / rel_path
            try:
                if file_path.stat().st_size > self._max_snapshot_file_bytes:
                    large_files[rel_path] = _hash_file_streaming(file_path)
                    continue
                data = file_path.read_bytes()
                if len(data) > self._max_snapshot_file_bytes:
                    large_files[rel_path] = _hash_bytes(data)
                else:
                    captured[rel_path] = data
            except OSError as exc:
                raise WorkspaceError(f"Cannot capture '{rel_path}': {exc}") from exc
        self._ensure_open()
        return captured, large_files

    def read_text(self, path: str | Path) -> str:
        """安全读取工作区内 UTF-8 文本文件。"""
        self._ensure_open()
        target = self.resolve_path(path)
        if not target.exists():
            raise WorkspaceError(f"File not found: '{target}'.")
        if not target.is_file():
            raise WorkspaceError(f"Path is not a regular file: '{target}'.")
        raw = target.read_bytes()
        text = _decode_utf8_if_text(raw)
        if text is None:
            raise WorkspaceError(f"File is binary or invalid UTF-8: '{target}'.")
        return text

    def write_text(self, path: str | Path, content: str) -> Path:
        """安全写入工作区内 UTF-8 文本文件（自动创建父目录）。"""
        self._ensure_open()
        target = self.resolve_path(path)
        if target.is_dir():
            raise WorkspaceError(f"Path is a directory: '{target}'.")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def delete_file(self, path: str | Path) -> bool:
        """安全删除工作区内指定文件（或工作区内符号链接本身，绝不误删链接目标）；不存在时返回 False。"""
        self._ensure_open()
        if isinstance(path, str) and not path.strip():
            raise WorkspaceError("Path must be non-empty.")

        candidate = Path(path).expanduser()
        raw_target = candidate if candidate.is_absolute() else (self._root / candidate)
        norm_target = Path(os.path.normpath(str(raw_target)))

        if norm_target == self._root:
            raise WorkspaceError(f"Path is not a regular file: '{self._root}'.")

        resolved_parent = norm_target.parent.resolve()
        if not resolved_parent.is_relative_to(self._root):
            if not norm_target.is_symlink() and norm_target.resolve() == self._root:
                raise WorkspaceError(f"Path is not a regular file: '{self._root}'.")
            raise WorkspaceError(f"Path '{path}' escapes workspace '{self._root}'.")

        link_path = resolved_parent / norm_target.name
        if link_path == self._root:
            raise WorkspaceError(f"Path is not a regular file: '{self._root}'.")

        if link_path.is_symlink():
            try:
                resolved_target = link_path.resolve()
            except (OSError, RuntimeError) as exc:
                raise WorkspaceError(f"Failed to resolve symlink '{path}': {exc}") from exc
            if not resolved_target.is_relative_to(self._root):
                raise WorkspaceError(f"Path '{path}' escapes workspace '{self._root}'.")
            link_path.unlink()
            _cleanup_empty_parents(link_path, self._root)
            return True

        if not link_path.exists():
            return False
        if not link_path.is_file():
            raise WorkspaceError(f"Path is not a regular file: '{link_path}'.")
        link_path.unlink()
        _cleanup_empty_parents(link_path, self._root)
        return True

    def snapshot(self, label: str = "") -> WorkspaceSnapshot:
        """拍摄当前工作区文件快照并返回只读 WorkspaceSnapshot。"""
        self._ensure_open()
        files, large_files = self._capture_files()
        self._snapshot_seq += 1
        snapshot_id = f"snap_{self._snapshot_seq:04d}"
        snap = WorkspaceSnapshot(
            snapshot_id=snapshot_id,
            label=label.strip() or snapshot_id,
            created_at=_utc_now_iso(),
            file_count=len(files) + len(large_files),
            files=files,
            large_files=large_files,
        )
        self._snapshots.append(snap)
        self._snapshot_map[snapshot_id] = snap
        return snap

    def get_snapshot(self, snapshot_id: str) -> WorkspaceSnapshot | None:
        """按 ID 查询已记录的快照。"""
        return self._snapshot_map.get(snapshot_id)

    def _resolve_snapshot(
        self, snapshot_id: str | None, *, default_last: bool
    ) -> WorkspaceSnapshot:
        if not self._snapshots:
            raise WorkspaceError("No snapshots exist in this workspace yet.")
        if snapshot_id is None:
            return self._snapshots[-1] if default_last else self._snapshots[0]
        snap = self._snapshot_map.get(snapshot_id)
        if snap is None:
            available = ", ".join(s.snapshot_id for s in self._snapshots)
            raise WorkspaceError(f"Unknown snapshot '{snapshot_id}'. Available: {available}.")
        return snap

    def diff(self, snapshot_id: str | None = None) -> WorkspaceDiff:
        """计算当前工作区相对基线（或指定快照）的新增、修改、删除与 unified diff。"""
        self._ensure_open()
        base = self._resolve_snapshot(snapshot_id, default_last=False)
        current_files, current_large = self._capture_files()
        all_paths = sorted(
            set(base.files) | set(base.large_files) | set(current_files) | set(current_large)
        )

        changes: list[FileChange] = []
        for rel_path in all_paths:
            old_bytes = base.files.get(rel_path)
            old_large = base.large_files.get(rel_path)
            new_bytes = current_files.get(rel_path)
            new_large = current_large.get(rel_path)

            old_exists = old_bytes is not None or old_large is not None
            new_exists = new_bytes is not None or new_large is not None

            if not old_exists and new_exists:
                if new_bytes is not None:
                    diff_text = _compute_unified_diff(rel_path, None, new_bytes)
                else:
                    assert new_large is not None
                    diff_text = (
                        f"(large file added: {new_large.size} bytes, "
                        f"sha256={new_large.sha256[:12]})"
                    )
                changes.append(FileChange(path=rel_path, kind="added", diff=diff_text))
            elif old_exists and not new_exists:
                if old_bytes is not None:
                    diff_text = _compute_unified_diff(rel_path, old_bytes, None)
                else:
                    assert old_large is not None
                    diff_text = (
                        f"(large file deleted: {old_large.size} bytes, "
                        f"sha256={old_large.sha256[:12]})"
                    )
                changes.append(FileChange(path=rel_path, kind="deleted", diff=diff_text))
            elif old_bytes is not None and new_bytes is not None:
                if old_bytes != new_bytes:
                    changes.append(
                        FileChange(
                            path=rel_path,
                            kind="modified",
                            diff=_compute_unified_diff(rel_path, old_bytes, new_bytes),
                        )
                    )
            else:
                old_meta = old_large if old_large is not None else _hash_bytes(old_bytes or b"")
                new_meta = new_large if new_large is not None else _hash_bytes(new_bytes or b"")
                if old_meta != new_meta:
                    changes.append(
                        FileChange(
                            path=rel_path,
                            kind="modified",
                            diff=(
                                f"(large file changed: {old_meta.size} -> {new_meta.size} bytes, "
                                f"sha256={new_meta.sha256[:12]})"
                            ),
                        )
                    )

        return WorkspaceDiff(base_snapshot_id=base.snapshot_id, changes=tuple(changes))

    def changed_files(self, snapshot_id: str | None = None) -> tuple[FileChange, ...]:
        """返回相对基线（或指定快照）发生变更的文件列表。"""
        self._ensure_open()
        return self.diff(snapshot_id).changes

    def rollback(self, snapshot_id: str | None = None) -> WorkspaceDiff:
        """将工作区精确回滚到最新（或指定）快照，返回被撤销的变更集合。"""
        self._ensure_open()
        target = self._resolve_snapshot(snapshot_id, default_last=True)
        undone = self.diff(target.snapshot_id)

        unrestorable = [
            change.path
            for change in undone.changes
            if change.kind != "added" and change.path not in target.files
        ]
        if unrestorable:
            listed = ", ".join(unrestorable)
            raise WorkspaceError(
                f"Cannot rollback to '{target.snapshot_id}': large file(s) exceeded "
                f"max_snapshot_file_bytes and have no stored content: {listed}."
            )

        removals = {self._root / change.path for change in undone.added}
        writes = {
            self._root / change.path: target.files[change.path]
            for change in undone.changes
            if change.kind != "added"
        }
        _prepare_file_changes(self._root, removals, list(writes), self._ignore_dirs)
        for file_path, original in writes.items():
            file_path.write_bytes(original)

        return undone

    def _resolve_source_target(self, rel_path: str) -> Path:
        """校验合回目标路径严格位于 source_root 内部且不通过越界符号链接逃逸。"""
        norm = Path(os.path.normpath(str(self._source_root / rel_path)))
        if not norm.is_relative_to(self._source_root) or norm == self._source_root:
            raise WorkspaceError(f"Refusing to write outside source workspace: '{rel_path}'.")
        try:
            resolved = norm.resolve()
        except (OSError, RuntimeError) as exc:
            raise WorkspaceError(f"Cannot resolve source path '{rel_path}': {exc}") from exc
        if not resolved.is_relative_to(self._source_root):
            raise WorkspaceError(f"Refusing to write outside source workspace: '{rel_path}'.")
        return norm

    def apply_to_source(self) -> WorkspaceDiff:
        """将隔离副本相对基线的改动精确合回 `source_root`（仅隔离模式可用）。"""
        self._ensure_open()
        if not self.is_isolated:
            raise WorkspaceError("apply_to_source() is only available for isolated workspaces.")
        ws_diff = self.diff()
        if _directory_id(self._source_root) != self._source_id:
            raise WorkspaceError(f"Source directory was replaced: '{self._source_root}'.")

        removals = {self._resolve_source_target(change.path) for change in ws_diff.deleted}
        writes = {
            self._resolve_source_target(change.path): self._root / change.path
            for change in ws_diff.changes
            if change.kind != "deleted"
        }
        self._ensure_open()
        _prepare_file_changes(self._source_root, removals, list(writes), self._ignore_dirs)
        for src_target, src_file in writes.items():
            with src_file.open("rb") as src_fh, src_target.open("wb") as dst_fh:
                shutil.copyfileobj(src_fh, dst_fh, length=_HASH_CHUNK_BYTES)

        return ws_diff

    def discard(self) -> None:
        """丢弃隔离副本并释放相关临时目录或 git worktree。"""
        self.close()

    def close(self) -> None:
        """幂等释放隔离工作区资源；`direct` 模式绝不删除原目录。"""
        if self._closed:
            return
        self._closed = True

        if self._mode == "direct":
            return
        # 外部替换的同名目录不属于当前工作区，不能清理。
        try:
            if _directory_id(self._root) != self._root_id:
                return
        except WorkspaceError:
            if self._mode == "copy" or self._root.exists() or self._root.is_symlink():
                return
        finally:
            if self._release_root is not None:
                self._release_root()
        if self._mode == "copy":
            shutil.rmtree(self._root, ignore_errors=True)
            return

        # worktree 模式：始终针对完整 worktree 根目录执行 remove 与临时父目录清理
        wt_dir = self._worktree_dir if self._worktree_dir is not None else self._root
        with contextlib.suppress(OSError):
            _run_git(self._source_root, "worktree", "remove", "--force", str(wt_dir))
            _run_git(self._source_root, "worktree", "prune")
        parent_dir = wt_dir.parent
        if parent_dir.name.startswith("basalt-ws-wt-"):
            shutil.rmtree(parent_dir, ignore_errors=True)
        elif wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
