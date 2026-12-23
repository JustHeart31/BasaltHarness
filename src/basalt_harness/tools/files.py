"""基础文本文件与只读探索工具集：`read_file`、`list_dir`、`search_files`、`write_file`、`edit_file`。"""

import fnmatch
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_harness.types import ToolSchema
from basalt_harness.workspace import DEFAULT_IGNORE_DIRS, Workspace

_READ_FILE_SCHEMA = ToolSchema(
    name="read_file",
    description=(
        "Read a UTF-8 text file with 1-based line numbers. "
        "Supports optional start_line and end_line to read a specific range."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to read.",
            },
            "start_line": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional 1-based starting line number.",
            },
            "end_line": {
                "type": "integer",
                "minimum": 1,
                "description": "Optional 1-based inclusive ending line number.",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    },
)

_WRITE_FILE_SCHEMA = ToolSchema(
    name="write_file",
    description=(
        "Create or overwrite a UTF-8 text file with the given content. "
        "Parent directories are created automatically if needed."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to create or overwrite.",
            },
            "content": {
                "type": "string",
                "description": "Full text content to write to the file.",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    },
)

_EDIT_FILE_SCHEMA = ToolSchema(
    name="edit_file",
    description=(
        "Replace exact text in an existing UTF-8 text file. "
        "By default requires old_text to match uniquely unless replace_all is true."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Path to the file to edit.",
            },
            "old_text": {
                "type": "string",
                "description": "Exact existing text to search for and replace.",
            },
            "new_text": {
                "type": "string",
                "description": "Replacement text.",
            },
            "replace_all": {
                "type": "boolean",
                "description": "Whether to replace all occurrences instead of requiring a unique match.",
            },
        },
        "required": ["path", "old_text", "new_text"],
        "additionalProperties": False,
    },
)

_LIST_DIR_SCHEMA = ToolSchema(
    name="list_dir",
    description=(
        "List files and subdirectories inside a workspace directory (read-only). "
        "Use this to discover paths before calling read_file instead of guessing filenames."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory path to list (defaults to '.' workspace root).",
            },
            "recursive": {
                "type": "boolean",
                "description": "Whether to list entries recursively (skips common cache/VCS dirs).",
            },
            "max_entries": {
                "type": "integer",
                "minimum": 1,
                "maximum": 1000,
                "description": "Maximum number of entries to return (default 200).",
            },
        },
        "additionalProperties": False,
    },
)

_SEARCH_FILES_SCHEMA = ToolSchema(
    name="search_files",
    description=(
        "Search UTF-8 text files inside the workspace for a literal text or regex pattern "
        "(read-only). Returns matching file paths, 1-based line numbers, and line excerpts."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Non-empty literal substring or regular expression to search for.",
            },
            "path": {
                "type": "string",
                "description": "File or directory to search (defaults to '.' workspace root).",
            },
            "glob": {
                "type": "string",
                "description": "Optional filename or relative-path glob filter (e.g. '*.py').",
            },
            "is_regex": {
                "type": "boolean",
                "description": "Interpret pattern as a regular expression instead of literal text.",
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Whether matching is case-sensitive (default true).",
            },
            "max_matches": {
                "type": "integer",
                "minimum": 1,
                "maximum": 500,
                "description": "Maximum number of matching lines to return (default 100).",
            },
        },
        "required": ["pattern"],
        "additionalProperties": False,
    },
)

_MAX_READ_FILE_BYTES = 5 * 1024 * 1024
_MAX_SEARCH_FILE_BYTES = 2 * 1024 * 1024
_MAX_REGEX_PATTERN_CHARS = 500
_MAX_WILDCARD_REPEATS = 3
_MAX_SAFE_BOUNDED_REPEAT = 5
_MAX_SEARCH_SECONDS = 5.0
_QUANTIFIER_BRACE_RE = re.compile(r"\{(\d*)(?:,(\d*))?\}")
_REGEX_META_CHARS = frozenset(r"\.^$*+?{}[]()|")


def _parse_regex_quantifier(pattern: str, idx: int) -> tuple[bool, bool, bool, int]:
    """解析紧随正则原子/分组后的量词，返回 `(是否重复>1, 是否重度/无界量词, 是否可变长度, 新下标)`。"""
    if idx >= len(pattern):
        return False, False, False, idx
    ch = pattern[idx]
    if ch in {"*", "+"}:
        next_idx = idx + 1
        if next_idx < len(pattern) and pattern[next_idx] in {"?", "+"}:
            next_idx += 1
        return True, True, True, next_idx
    if ch == "?":
        next_idx = idx + 1
        if next_idx < len(pattern) and pattern[next_idx] in {"?", "+"}:
            next_idx += 1
        return False, False, True, next_idx
    if ch == "{":
        match = _QUANTIFIER_BRACE_RE.match(pattern, idx)
        if match is not None:
            min_str, max_str = match.group(1), match.group(2)
            has_comma = "," in match.group(0)
            if min_str or (has_comma and max_str):
                next_idx = match.end()
                if next_idx < len(pattern) and pattern[next_idx] in {"?", "+"}:
                    next_idx += 1
                min_val = int(min_str) if min_str else 0
                if not has_comma:
                    return (
                        min_val > 1,
                        min_val > _MAX_SAFE_BOUNDED_REPEAT,
                        False,
                        next_idx,
                    )
                if not max_str:
                    return True, True, True, next_idx
                max_val = int(max_str)
                return (
                    max_val > 1,
                    max_val > _MAX_SAFE_BOUNDED_REPEAT,
                    min_val != max_val,
                    next_idx,
                )
    return False, False, False, idx


def _alternation_branches_are_safe(branches: list[str]) -> bool:
    """判断重复分支交替（如 `(foo|bar)+`）是否全部为无前缀重叠的简单字面量。"""
    if not branches or any(not b for b in branches):
        return False
    for branch in branches:
        if any(ch in _REGEX_META_CHARS for ch in branch):
            return False
    for i, left in enumerate(branches):
        for j, right in enumerate(branches):
            if i != j and (left.startswith(right) or right.startswith(left)):
                return False
    return True


@dataclass(slots=True)
class _RegexGroupFrame:
    """正则安全静态扫描时的分组栈帧。"""

    branch_start: int
    has_heavy_quantifier: bool = False
    has_variable_quantifier: bool = False
    has_alternation: bool = False
    branches: list[str] = field(default_factory=list)


def _validate_regex_safety(pattern: str) -> str | None:
    """静态校验正则模式以防范明显 ReDoS（超长模式、嵌套量词、歧义重复交替、反向引用与过量通配）。"""
    if len(pattern) > _MAX_REGEX_PATTERN_CHARS:
        return (
            f"Error: regular expression pattern is too long "
            f"(max {_MAX_REGEX_PATTERN_CHARS} characters)."
        )

    stack: list[_RegexGroupFrame] = [_RegexGroupFrame(branch_start=0)]
    wildcard_repeats = 0
    idx = 0
    length = len(pattern)

    while idx < length:
        ch = pattern[idx]
        if ch == "\\":
            if idx + 1 < length and pattern[idx + 1].isdigit() and pattern[idx + 1] != "0":
                return "Error: regular expression rejected as potentially unsafe (backreferences are not allowed)."
            idx += 2
            is_rep, is_heavy, is_var, idx = _parse_regex_quantifier(pattern, idx)
            if is_heavy:
                stack[-1].has_heavy_quantifier = True
            if is_var or is_rep:
                stack[-1].has_variable_quantifier = stack[-1].has_variable_quantifier or is_var
            continue

        if ch == "[":
            idx += 1
            if idx < length and pattern[idx] == "^":
                idx += 1
            if idx < length and pattern[idx] == "]":
                idx += 1
            while idx < length and pattern[idx] != "]":
                if pattern[idx] == "\\":
                    idx += 2
                else:
                    idx += 1
            if idx < length:
                idx += 1
            is_rep, is_heavy, is_var, idx = _parse_regex_quantifier(pattern, idx)
            if is_heavy:
                stack[-1].has_heavy_quantifier = True
            if is_var:
                stack[-1].has_variable_quantifier = True
            continue

        if ch == "(":
            group_body_start = idx + 1
            if idx + 1 < length and pattern[idx + 1] == "?":
                if pattern.startswith("(?P=", idx):
                    return "Error: regular expression rejected as potentially unsafe (backreferences are not allowed)."
                # 跳过 (?P<name>...) / (?:...) / (?=...) 等分组前缀，避免误把 '?' 视作量词
                if pattern.startswith("(?P<", idx):
                    close_angle = pattern.find(">", idx + 4)
                    group_body_start = close_angle + 1 if close_angle != -1 else idx + 2
                elif pattern.startswith(("(?<=", "(?<!"), idx):
                    group_body_start = idx + 4
                elif pattern.startswith(("(?:", "(?=", "(?!", "(?>"), idx):
                    group_body_start = idx + 3
                else:
                    # (?imsx...) 标志组
                    colon_or_end = idx + 2
                    while colon_or_end < length and pattern[colon_or_end] not in {":", ")"}:
                        colon_or_end += 1
                    group_body_start = (
                        colon_or_end + 1
                        if colon_or_end < length and pattern[colon_or_end] == ":"
                        else colon_or_end
                    )
            stack.append(_RegexGroupFrame(branch_start=group_body_start))
            idx = group_body_start
            continue

        if ch == "|":
            frame = stack[-1]
            frame.has_alternation = True
            frame.branches.append(pattern[frame.branch_start : idx])
            frame.branch_start = idx + 1
            idx += 1
            continue

        if ch == ")":
            if len(stack) == 1:
                idx += 1
                continue
            frame = stack.pop()
            if frame.has_alternation:
                frame.branches.append(pattern[frame.branch_start : idx])
            idx += 1
            is_rep, is_heavy, is_var, idx = _parse_regex_quantifier(pattern, idx)
            if is_rep and frame.has_heavy_quantifier:
                return (
                    "Error: regular expression rejected as potentially unsafe (nested quantifiers)."
                )
            if is_heavy and frame.has_variable_quantifier:
                return (
                    "Error: regular expression rejected as potentially unsafe (nested quantifiers)."
                )
            if (
                is_heavy
                and frame.has_alternation
                and not _alternation_branches_are_safe(frame.branches)
            ):
                return (
                    "Error: regular expression rejected as potentially unsafe "
                    "(ambiguous repeated alternation)."
                )
            if frame.has_heavy_quantifier or is_heavy:
                stack[-1].has_heavy_quantifier = True
            if frame.has_variable_quantifier or is_var:
                stack[-1].has_variable_quantifier = True
            continue

        # 普通单字符原子（含 '.'）
        atom = ch
        idx += 1
        is_rep, is_heavy, is_var, idx = _parse_regex_quantifier(pattern, idx)
        if atom == "." and is_heavy:
            wildcard_repeats += 1
            if wildcard_repeats > _MAX_WILDCARD_REPEATS:
                return (
                    "Error: regular expression rejected as potentially unsafe "
                    "(too many unbounded wildcard quantifiers)."
                )
        if is_heavy:
            stack[-1].has_heavy_quantifier = True
        if is_var:
            stack[-1].has_variable_quantifier = True

    return None


def _is_positive_int(value: Any) -> bool:
    """判断是否为正整数，显式排除 bool（Python 中 bool 是 int 子类）。"""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免长输出撑爆上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _workspace_root(workspace: Path | Workspace | None) -> Path | None:
    """返回解析后的工作区根目录；未配置 workspace 时返回 None。"""
    if workspace is None:
        return None
    return workspace.root if isinstance(workspace, Workspace) else workspace.expanduser().resolve()


def _is_within_workspace(candidate: Path, root: Path | None) -> bool:
    """校验候选路径解析符号链接后仍位于工作区根目录内；未配置工作区时恒返回 True。"""
    if root is None:
        return True
    try:
        return candidate.resolve().is_relative_to(root)
    except (OSError, RuntimeError):
        return False


def _resolve_path(
    raw_path: Any,
    workspace: Path | Workspace | None,
) -> tuple[Path | None, str | None]:
    """校验并解析文件路径；若配置了 workspace，则禁止访问工作区外路径。"""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, "Error: 'path' must be a non-empty string."

    candidate = Path(raw_path).expanduser()
    root = _workspace_root(workspace)
    if root is None:
        return candidate.resolve(), None

    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not target.is_relative_to(root):
        return None, f"Error: path '{raw_path}' escapes workspace '{root}'."
    return target, None


def _read_utf8_text(
    target: Path,
    *,
    max_bytes: int | None = None,
) -> tuple[str | None, str | None]:
    """校验目标为普通文本文件、未超大小上限并读取 UTF-8 内容。"""
    limit = _MAX_READ_FILE_BYTES if max_bytes is None else max_bytes
    if not target.exists():
        return None, f"Error: file not found: '{target}'."
    if target.is_dir():
        return None, f"Error: '{target}' is a directory, not a file."
    if not target.is_file():
        return None, f"Error: '{target}' is not a regular file."

    try:
        size = target.stat().st_size
        if size > limit:
            return (
                None,
                f"Error: '{target}' is too large to read ({size} bytes > limit {limit} bytes).",
            )
        with target.open("rb") as fh:
            raw_bytes = fh.read(limit + 1)
    except OSError as exc:
        return None, f"Error reading '{target}': {exc}"

    if len(raw_bytes) > limit:
        return (
            None,
            f"Error: '{target}' is too large to read (exceeds limit {limit} bytes).",
        )

    if b"\x00" in raw_bytes:
        return None, f"Error: '{target}' appears to be a binary file."

    try:
        return raw_bytes.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"Error: '{target}' is not valid UTF-8 text."


@dataclass(slots=True)
class ReadFileTool:
    """按行范围读取 UTF-8 文本文件，附带行号与截断保护。"""

    workspace: Path | Workspace | None = None
    max_output_chars: int = 12_000
    default_max_lines: int = 200
    _schema: ToolSchema = field(default=_READ_FILE_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        if self.default_max_lines <= 0:
            raise ValueError("default_max_lines must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 read_file 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """读取指定路径与行范围的文本内容。"""
        target, err = _resolve_path(arguments.get("path"), self.workspace)
        if err is not None or target is None:
            return err or "Error: invalid path."

        raw_start = arguments.get("start_line")
        raw_end = arguments.get("end_line")
        if raw_start is not None and not _is_positive_int(raw_start):
            return "Error: 'start_line' must be a positive integer."
        if raw_end is not None and not _is_positive_int(raw_end):
            return "Error: 'end_line' must be a positive integer."

        start_line: int = raw_start if raw_start is not None else 1
        if raw_end is not None and raw_end < start_line:
            return "Error: 'end_line' must be greater than or equal to 'start_line'."

        content, read_err = _read_utf8_text(target)
        if read_err is not None or content is None:
            return read_err or "Error: unable to read file."

        if content == "":
            return "(empty file)"

        lines = content.splitlines()
        total_lines = len(lines)
        if start_line > total_lines:
            return (
                f"Error: start_line {start_line} exceeds total lines ({total_lines}) in '{target}'."
            )

        end_line = (
            min(total_lines, raw_end)
            if raw_end is not None
            else min(total_lines, start_line + self.default_max_lines - 1)
        )

        selected = lines[start_line - 1 : end_line]
        numbered = [f"{idx}: {line}" for idx, line in enumerate(selected, start=start_line)]
        header = f"file: {target} (lines {start_line}-{end_line} of {total_lines})"
        parts = [header, *numbered]
        if end_line < total_lines:
            remaining = total_lines - end_line
            parts.append(
                f"... [{remaining} more lines; pass start_line={end_line + 1} to continue]"
            )
        return _truncate("\n".join(parts), self.max_output_chars)


@dataclass(slots=True)
class WriteFileTool:
    """创建或覆写 UTF-8 文本文件，自动创建缺失的父目录。"""

    workspace: Path | Workspace | None = None
    _schema: ToolSchema = field(default=_WRITE_FILE_SCHEMA, init=False, repr=False)

    @property
    def schema(self) -> ToolSchema:
        """返回 write_file 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """将完整文本写入目标路径。"""
        target, err = _resolve_path(arguments.get("path"), self.workspace)
        if err is not None or target is None:
            return err or "Error: invalid path."

        content = arguments.get("content")
        if not isinstance(content, str):
            return "Error: 'content' must be a string."

        if target.is_dir():
            return f"Error: '{target}' is a directory, not a file."

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return f"Error writing '{target}': {exc}"

        line_count = len(content.splitlines()) if content else 0
        return f"Wrote {len(content)} chars ({line_count} lines) to '{target}'."


@dataclass(slots=True)
class EditFileTool:
    """对已存在的 UTF-8 文本文件执行精确文本替换。"""

    workspace: Path | Workspace | None = None
    _schema: ToolSchema = field(default=_EDIT_FILE_SCHEMA, init=False, repr=False)

    @property
    def schema(self) -> ToolSchema:
        """返回 edit_file 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """在目标文件中查找并替换指定文本片段。"""
        target, err = _resolve_path(arguments.get("path"), self.workspace)
        if err is not None or target is None:
            return err or "Error: invalid path."

        old_text = arguments.get("old_text")
        new_text = arguments.get("new_text")
        replace_all = arguments.get("replace_all", False)

        if not isinstance(old_text, str) or old_text == "":
            return "Error: 'old_text' must be a non-empty string."
        if not isinstance(new_text, str):
            return "Error: 'new_text' must be a string."
        if not isinstance(replace_all, bool):
            return "Error: 'replace_all' must be a boolean."

        original, read_err = _read_utf8_text(target)
        if read_err is not None or original is None:
            return read_err or "Error: unable to read file."

        count = original.count(old_text)
        if count == 0:
            return f"Error: 'old_text' not found in '{target}'."
        if count > 1 and not replace_all:
            return (
                f"Error: 'old_text' matched {count} times in '{target}'. "
                "Provide more surrounding context or set replace_all=true."
            )

        updated = (
            original.replace(old_text, new_text)
            if replace_all
            else original.replace(old_text, new_text, 1)
        )
        replaced_count = count if replace_all else 1

        try:
            target.write_text(updated, encoding="utf-8")
        except OSError as exc:
            return f"Error writing '{target}': {exc}"

        return f"Replaced {replaced_count} occurrence(s) in '{target}'."


@dataclass(slots=True)
class ListDirTool:
    """只读列目录工具，遵守工作区边界并跳过常见缓存与 VCS 目录。"""

    workspace: Path | Workspace | None = None
    max_output_chars: int = 12_000
    default_max_entries: int = 200
    _schema: ToolSchema = field(default=_LIST_DIR_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        if self.default_max_entries <= 0:
            raise ValueError("default_max_entries must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 list_dir 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """列出目标目录下的子目录与文件。"""
        raw_path = arguments.get("path", ".")
        target, err = _resolve_path(raw_path, self.workspace)
        if err is not None or target is None:
            return err or "Error: invalid path."

        raw_recursive = arguments.get("recursive", False)
        if not isinstance(raw_recursive, bool):
            return "Error: 'recursive' must be a boolean."

        raw_max = arguments.get("max_entries")
        if raw_max is not None and not _is_positive_int(raw_max):
            return "Error: 'max_entries' must be a positive integer."
        limit = min(1000, raw_max) if raw_max is not None else self.default_max_entries

        if not target.exists():
            return f"Error: directory not found: '{target}'."
        if not target.is_dir():
            return f"Error: '{target}' is not a directory."

        root = _workspace_root(self.workspace)
        entries: list[str] = []
        total_found = 0
        try:
            if not raw_recursive:
                visible_children = [
                    child for child in target.iterdir() if _is_within_workspace(child, root)
                ]
                children = sorted(
                    visible_children,
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
                for child in children:
                    total_found += 1
                    if len(entries) >= limit:
                        continue
                    if child.is_dir():
                        entries.append(f"{child.name}/")
                    else:
                        try:
                            size = child.stat().st_size
                            entries.append(f"{child.name} ({size} bytes)")
                        except OSError:
                            entries.append(child.name)
            else:
                for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                    current_dir = Path(dirpath)
                    if not _is_within_workspace(current_dir, root):
                        dirnames[:] = []
                        continue
                    dirnames[:] = sorted(
                        d
                        for d in dirnames
                        if d not in DEFAULT_IGNORE_DIRS
                        and _is_within_workspace(current_dir / d, root)
                    )
                    rel_dir = current_dir.relative_to(target)
                    for dname in dirnames:
                        total_found += 1
                        if len(entries) < limit:
                            rel_entry = (rel_dir / dname).as_posix()
                            entries.append(f"{rel_entry}/")
                    for fname in sorted(filenames):
                        if not _is_within_workspace(current_dir / fname, root):
                            continue
                        total_found += 1
                        if len(entries) < limit:
                            rel_entry = (rel_dir / fname).as_posix()
                            entries.append(rel_entry)
        except OSError as exc:
            return f"Error listing '{target}': {exc}"

        if total_found == 0:
            return f"directory: {target} (empty)"

        header = f"directory: {target} (showing {len(entries)} of {total_found} entries)"
        parts = [header, *entries]
        if total_found > len(entries):
            omitted = total_found - len(entries)
            parts.append(f"... [{omitted} more entries; narrow path or increase max_entries]")
        return _truncate("\n".join(parts), self.max_output_chars)


@dataclass(slots=True)
class SearchFilesTool:
    """只读文本搜索工具，支持字面量/正则匹配、glob 过滤与工作区边界校验。"""

    workspace: Path | Workspace | None = None
    max_output_chars: int = 12_000
    default_max_matches: int = 100
    _schema: ToolSchema = field(default=_SEARCH_FILES_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        if self.default_max_matches <= 0:
            raise ValueError("default_max_matches must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 search_files 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """在指定文件或目录内搜索匹配行并返回文件路径与 1-based 行号。"""
        raw_pattern = arguments.get("pattern")
        if not isinstance(raw_pattern, str) or not raw_pattern:
            return "Error: 'pattern' must be a non-empty string."

        raw_path = arguments.get("path", ".")
        target, err = _resolve_path(raw_path, self.workspace)
        if err is not None or target is None:
            return err or "Error: invalid path."

        raw_glob = arguments.get("glob")
        if raw_glob is not None and (not isinstance(raw_glob, str) or not raw_glob.strip()):
            return "Error: 'glob' must be a non-empty string when provided."
        glob_pattern = raw_glob.strip() if isinstance(raw_glob, str) else None

        is_regex = arguments.get("is_regex", False)
        if not isinstance(is_regex, bool):
            return "Error: 'is_regex' must be a boolean."

        case_sensitive = arguments.get("case_sensitive", True)
        if not isinstance(case_sensitive, bool):
            return "Error: 'case_sensitive' must be a boolean."

        raw_max = arguments.get("max_matches")
        if raw_max is not None and not _is_positive_int(raw_max):
            return "Error: 'max_matches' must be a positive integer."
        limit = min(500, raw_max) if raw_max is not None else self.default_max_matches

        if not target.exists():
            return f"Error: path not found: '{target}'."

        compiled: re.Pattern[str] | None = None
        if is_regex:
            if len(raw_pattern) > _MAX_REGEX_PATTERN_CHARS:
                return (
                    f"Error: regular expression pattern is too long "
                    f"(max {_MAX_REGEX_PATTERN_CHARS} characters)."
                )
            flags = 0 if case_sensitive else re.IGNORECASE
            try:
                compiled = re.compile(raw_pattern, flags)
            except re.error as exc:
                return f"Error: invalid regular expression: {exc}"
            safety_err = _validate_regex_safety(raw_pattern)
            if safety_err is not None:
                return safety_err
        needle = raw_pattern if case_sensitive else raw_pattern.lower()

        root = _workspace_root(self.workspace)
        files_to_scan: list[tuple[Path, str]] = []
        if target.is_file():
            if _is_within_workspace(target, root):
                files_to_scan.append((target, target.name))
        elif target.is_dir():
            for dirpath, dirnames, filenames in os.walk(target, followlinks=False):
                current_dir = Path(dirpath)
                if not _is_within_workspace(current_dir, root):
                    dirnames[:] = []
                    continue
                dirnames[:] = sorted(
                    d
                    for d in dirnames
                    if d not in DEFAULT_IGNORE_DIRS and _is_within_workspace(current_dir / d, root)
                )
                rel_dir = current_dir.relative_to(target)
                for fname in sorted(filenames):
                    full = current_dir / fname
                    if not _is_within_workspace(full, root):
                        continue
                    rel_posix = (rel_dir / fname).as_posix()
                    if glob_pattern is not None and not (
                        fnmatch.fnmatch(fname, glob_pattern)
                        or fnmatch.fnmatch(rel_posix, glob_pattern)
                    ):
                        continue
                    files_to_scan.append((full, rel_posix))
        else:
            return f"Error: '{target}' is not a regular file or directory."

        matches: list[str] = []
        matched_files: set[str] = set()
        truncated_matches = False
        timed_out = False
        deadline = time.monotonic() + _MAX_SEARCH_SECONDS

        for file_path, display_path in files_to_scan:
            if time.monotonic() > deadline:
                timed_out = True
                break
            if not _is_within_workspace(file_path, root):
                continue
            try:
                if file_path.stat().st_size > _MAX_SEARCH_FILE_BYTES:
                    continue
                raw_bytes = file_path.read_bytes()
            except OSError:
                continue
            if b"\x00" in raw_bytes:
                continue
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                continue

            for lineno, line in enumerate(text.splitlines(), start=1):
                if lineno % 256 == 0 and time.monotonic() > deadline:
                    timed_out = True
                    break
                hit = (
                    compiled.search(line) is not None
                    if compiled is not None
                    else (needle in (line if case_sensitive else line.lower()))
                )
                if not hit:
                    continue
                if len(matches) >= limit:
                    truncated_matches = True
                    break
                matched_files.add(display_path)
                excerpt = line if len(line) <= 200 else f"{line[:199]}…"
                matches.append(f"{display_path}:{lineno}: {excerpt}")
            if truncated_matches or timed_out:
                break

        if not matches:
            if timed_out:
                return (
                    f"Error: search timed out after {_MAX_SEARCH_SECONDS:.1f}s for '{raw_pattern}'."
                )
            return f"No matches for '{raw_pattern}' in '{target}'."

        header = (
            f"Matches for '{raw_pattern}' in {target} "
            f"({len(matches)} matches across {len(matched_files)} files):"
        )
        parts = [header, *matches]
        if truncated_matches:
            parts.append(f"... [reached max_matches={limit}; narrow path or glob to see more]")
        elif timed_out:
            parts.append(
                f"... [search timed out after {_MAX_SEARCH_SECONDS:.1f}s; narrow path or pattern]"
            )
        return _truncate("\n".join(parts), self.max_output_chars)
