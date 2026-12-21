"""供模型按需调用的长期记忆工具集（search / read / save / delete）。"""

from dataclasses import dataclass, field
from typing import Any

from basalt_harness.memory.manager import MemoryManager
from basalt_harness.memory.store import (
    MemoryKind,
    MemoryScope,
    derive_summary,
)
from basalt_harness.protocols import Tool
from basalt_harness.types import ToolSchema

_MEMORY_SEARCH_SCHEMA = ToolSchema(
    name="memory_search",
    description=(
        "Search saved long-term memories by keyword query. "
        "Returns a compact ranked list of matching memory IDs and summaries."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search keywords or phrase (English or Chinese).",
            },
            "scope": {
                "type": "string",
                "enum": ["user", "workspace"],
                "description": "Optional scope filter: 'user' (global) or 'workspace' (project).",
            },
            "kind": {
                "type": "string",
                "enum": ["preference", "rule", "fact", "experience"],
                "description": "Optional memory kind filter.",
            },
            "limit": {
                "type": "integer",
                "minimum": 1,
                "maximum": 20,
                "description": "Maximum number of results to return (default 5).",
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    },
)

_MEMORY_READ_SCHEMA = ToolSchema(
    name="memory_read",
    description="Read the full content and metadata of a saved long-term memory by its memory_id.",
    parameters={
        "type": "object",
        "properties": {
            "memory_id": {
                "type": "string",
                "description": "The identifier of the memory to read.",
            },
            "scope": {
                "type": "string",
                "enum": ["user", "workspace"],
                "description": "Optional scope filter; defaults to preferring 'workspace' over 'user'.",
            },
        },
        "required": ["memory_id"],
        "additionalProperties": False,
    },
)

_MEMORY_SAVE_SCHEMA = ToolSchema(
    name="memory_save",
    description=(
        "Save or update a durable long-term memory (preference, rule, fact, or experience). "
        "Reuse an existing memory_id to overwrite/update instead of creating duplicates. "
        "Never store API keys, tokens, or secrets."
    ),
    parameters={
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short descriptive title for the memory.",
            },
            "content": {
                "type": "string",
                "description": "Full Markdown body of the memory.",
            },
            "kind": {
                "type": "string",
                "enum": ["preference", "rule", "fact", "experience"],
                "description": "Memory category (default 'fact').",
            },
            "scope": {
                "type": "string",
                "enum": ["user", "workspace"],
                "description": "Storage scope: 'workspace' (default) or 'user' (cross-project).",
            },
            "memory_id": {
                "type": "string",
                "description": "Optional explicit ID matching ^[a-z0-9][a-z0-9_-]{0,63}$ for upsert.",
            },
            "summary": {
                "type": "string",
                "description": "Optional one-line summary shown in the prompt index.",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional keyword tags to aid future search.",
            },
            "pinned": {
                "type": "boolean",
                "description": "Set true only for critical rules that must survive context compaction.",
            },
        },
        "required": ["title", "content"],
        "additionalProperties": False,
    },
)

_MEMORY_DELETE_SCHEMA = ToolSchema(
    name="memory_delete",
    description="Delete an obsolete or incorrect long-term memory by its memory_id.",
    parameters={
        "type": "object",
        "properties": {
            "memory_id": {
                "type": "string",
                "description": "The identifier of the memory to delete.",
            },
            "scope": {
                "type": "string",
                "enum": ["user", "workspace"],
                "description": "Optional scope when the same ID exists in both scopes.",
            },
        },
        "required": ["memory_id"],
        "additionalProperties": False,
    },
)


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免单条记忆撑爆上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _parse_optional_scope(raw: Any) -> tuple[MemoryScope | None, str | None]:
    """解析可选 scope 参数，非法时返回错误信息。"""
    if raw is None:
        return None, None
    if raw == "user":
        return "user", None
    if raw == "workspace":
        return "workspace", None
    return None, "Error: 'scope' must be 'user' or 'workspace'."


def _parse_optional_kind(raw: Any) -> tuple[MemoryKind | None, str | None]:
    """解析可选 kind 参数，非法时返回错误信息。"""
    if raw is None:
        return None, None
    if raw == "preference":
        return "preference", None
    if raw == "rule":
        return "rule", None
    if raw == "fact":
        return "fact", None
    if raw == "experience":
        return "experience", None
    return None, "Error: 'kind' must be one of: preference, rule, fact, experience."


@dataclass(slots=True)
class MemorySearchTool:
    """按关键词检索长期记忆目录的只读工具。"""

    manager: MemoryManager
    max_output_chars: int = 8_000
    _schema: ToolSchema = field(default=_MEMORY_SEARCH_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 memory_search 工具 Schema。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """执行记忆搜索并返回紧凑命中列表。"""
        raw_query = arguments.get("query")
        if not isinstance(raw_query, str) or not raw_query.strip():
            return "Error: 'query' must be a non-empty string."

        scope, scope_err = _parse_optional_scope(arguments.get("scope"))
        if scope_err is not None:
            return scope_err
        kind, kind_err = _parse_optional_kind(arguments.get("kind"))
        if kind_err is not None:
            return kind_err

        raw_limit = arguments.get("limit", 5)
        if (
            isinstance(raw_limit, bool)
            or not isinstance(raw_limit, int)
            or not (1 <= raw_limit <= 20)
        ):
            return "Error: 'limit' must be an integer between 1 and 20."

        query = raw_query.strip()
        results = self.manager.search(query, scope=scope, kind=kind, limit=raw_limit)
        if not results:
            return f"No memories matched '{query}'."

        lines = [f"Matches for '{query}' ({len(results)}):"]
        for item in results:
            rec = item.record
            pin_mark = " [pinned]" if rec.pinned else ""
            summary = rec.summary or derive_summary(rec.content, max_chars=120)
            line = f"- {rec.id} [{rec.scope}/{rec.kind}]{pin_mark} (score={item.score:.2f}): {rec.title}"
            if summary and summary != rec.title:
                line = f"{line} — {summary}"
            lines.append(line)
        return _truncate("\n".join(lines), self.max_output_chars)


@dataclass(slots=True)
class MemoryReadTool:
    """按 ID 读取单条长期记忆完整正文的只读工具。"""

    manager: MemoryManager
    max_output_chars: int = 16_000
    _schema: ToolSchema = field(default=_MEMORY_READ_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 memory_read 工具 Schema。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """按 memory_id 读取并返回完整记录详情。"""
        raw_id = arguments.get("memory_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return "Error: 'memory_id' must be a non-empty string."

        scope, scope_err = _parse_optional_scope(arguments.get("scope"))
        if scope_err is not None:
            return scope_err

        memory_id = raw_id.strip()
        try:
            record = self.manager.get(memory_id, scope=scope)
        except ValueError as exc:
            return f"Error: {exc}"
        if record is None:
            return f"Error: memory '{memory_id}' not found."
        return _truncate(self.manager.format_record_detail(record), self.max_output_chars)


@dataclass(slots=True)
class MemorySaveTool:
    """新增或覆盖保存长期记忆的工具。"""

    manager: MemoryManager
    _schema: ToolSchema = field(default=_MEMORY_SAVE_SCHEMA, init=False, repr=False)

    @property
    def schema(self) -> ToolSchema:
        """返回 memory_save 工具 Schema。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """校验参数并写入长期记忆。"""
        raw_title = arguments.get("title")
        if not isinstance(raw_title, str) or not raw_title.strip():
            return "Error: 'title' must be a non-empty string."

        raw_content = arguments.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            return "Error: 'content' must be a non-empty string."

        raw_kind = arguments.get("kind", "fact")
        parsed_kind, kind_err = _parse_optional_kind(raw_kind)
        if kind_err is not None or parsed_kind is None:
            return kind_err or "Error: 'kind' must be one of: preference, rule, fact, experience."

        raw_scope = arguments.get("scope", "workspace")
        parsed_scope, scope_err = _parse_optional_scope(raw_scope)
        if scope_err is not None or parsed_scope is None:
            return scope_err or "Error: 'scope' must be 'user' or 'workspace'."

        raw_id = arguments.get("memory_id")
        if raw_id is not None and not isinstance(raw_id, str):
            return "Error: 'memory_id' must be a string."
        memory_id = raw_id.strip() if isinstance(raw_id, str) and raw_id.strip() else None

        raw_summary = arguments.get("summary", "")
        if not isinstance(raw_summary, str):
            return "Error: 'summary' must be a string."

        raw_tags = arguments.get("tags", ())
        tags: list[str] = []
        if raw_tags is not None:
            if not isinstance(raw_tags, list) or not all(isinstance(t, str) for t in raw_tags):
                return "Error: 'tags' must be a list of strings."
            tags = list(raw_tags)

        raw_pinned = arguments.get("pinned", False)
        if not isinstance(raw_pinned, bool):
            return "Error: 'pinned' must be a boolean."

        try:
            saved = self.manager.save(
                title=raw_title,
                content=raw_content,
                kind=parsed_kind,
                scope=parsed_scope,
                memory_id=memory_id,
                summary=raw_summary,
                tags=tags,
                pinned=raw_pinned,
            )
        except ValueError as exc:
            return f"Error: {exc}"

        location = f" path={saved.path}" if saved.path is not None else ""
        return (
            f"Saved memory '{saved.id}' "
            f"(scope={saved.scope}, kind={saved.kind}, pinned={saved.pinned}).{location}"
        )


@dataclass(slots=True)
class MemoryDeleteTool:
    """删除过期或错误长期记忆的工具。"""

    manager: MemoryManager
    _schema: ToolSchema = field(default=_MEMORY_DELETE_SCHEMA, init=False, repr=False)

    @property
    def schema(self) -> ToolSchema:
        """返回 memory_delete 工具 Schema。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """按 memory_id 删除记忆。"""
        raw_id = arguments.get("memory_id")
        if not isinstance(raw_id, str) or not raw_id.strip():
            return "Error: 'memory_id' must be a non-empty string."

        scope, scope_err = _parse_optional_scope(arguments.get("scope"))
        if scope_err is not None:
            return scope_err

        memory_id = raw_id.strip()
        try:
            deleted = self.manager.delete(memory_id, scope=scope)
        except ValueError as exc:
            return f"Error: {exc}"

        if not deleted:
            return f"Memory '{memory_id}' not found."
        scope_suffix = f" (scope={scope})" if scope is not None else ""
        return f"Deleted memory '{memory_id}'{scope_suffix}."


def create_memory_tools(manager: MemoryManager) -> list[Tool]:
    """创建并返回一个绑定指定 MemoryManager 的完整记忆工具列表。"""
    return [
        MemorySearchTool(manager=manager),
        MemoryReadTool(manager=manager),
        MemorySaveTool(manager=manager),
        MemoryDeleteTool(manager=manager),
    ]
