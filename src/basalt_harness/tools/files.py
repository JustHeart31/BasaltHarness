"""基础文本文件操作工具集：`read_file`、`write_file`、`edit_file`。"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_harness.types import ToolSchema
from basalt_harness.workspace import Workspace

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


def _resolve_path(
    raw_path: Any,
    workspace: Path | Workspace | None,
) -> tuple[Path | None, str | None]:
    """校验并解析文件路径；若配置了 workspace，则禁止访问工作区外路径。"""
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None, "Error: 'path' must be a non-empty string."

    candidate = Path(raw_path).expanduser()
    if workspace is None:
        return candidate.resolve(), None

    root = workspace.root if isinstance(workspace, Workspace) else workspace.expanduser().resolve()
    target = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not target.is_relative_to(root):
        return None, f"Error: path '{raw_path}' escapes workspace '{root}'."
    return target, None


def _read_utf8_text(target: Path) -> tuple[str | None, str | None]:
    """校验目标为普通文本文件并读取 UTF-8 内容。"""
    if not target.exists():
        return None, f"Error: file not found: '{target}'."
    if target.is_dir():
        return None, f"Error: '{target}' is a directory, not a file."
    if not target.is_file():
        return None, f"Error: '{target}' is not a regular file."

    try:
        raw_bytes = target.read_bytes()
    except OSError as exc:
        return None, f"Error reading '{target}': {exc}"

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
