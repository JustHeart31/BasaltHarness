"""长期记忆管理器（MemoryManager）与 CLI 斜杠指令解析。"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

from basalt_harness.memory.store import (
    VALID_MEMORY_KINDS,
    KeywordMemoryRetriever,
    MemoryKind,
    MemoryRecord,
    MemoryRetriever,
    MemoryScope,
    MemorySearchResult,
    MemoryStore,
    derive_summary,
    slugify_memory_id,
    validate_memory_id,
)

SlashMemoryAction: TypeAlias = Literal["passthrough", "local_reply"]


@dataclass(frozen=True, slots=True)
class SlashMemoryResolution:
    """解析用户输入中的 `/memory`、`/remember` 或 `/forget` 指令后的结果。"""

    action: SlashMemoryAction
    text: str
    is_error: bool = False
    saved_record: MemoryRecord | None = None


def _normalize_tags(tags: Sequence[str]) -> tuple[str, ...]:
    """清理并去重标签列表（保持首次出现顺序）。"""
    normalized: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        cleaned = raw.strip()
        if cleaned and cleaned.lower() not in seen:
            seen.add(cleaned.lower())
            normalized.append(cleaned)
    return tuple(normalized)


def _narrow_kind_strict(raw: str) -> MemoryKind | None:
    """严格校验并返回 MemoryKind；非法值返回 None。"""
    cleaned = raw.strip().lower()
    if cleaned == "preference":
        return "preference"
    if cleaned == "rule":
        return "rule"
    if cleaned == "fact":
        return "fact"
    if cleaned == "experience":
        return "experience"
    return None


class MemoryManager:
    """协调 MemoryStore 与 MemoryRetriever，提供索引渲染、置顶约束提取与读写接口。"""

    def __init__(
        self,
        store: MemoryStore,
        *,
        retriever: MemoryRetriever | None = None,
    ) -> None:
        self._store = store
        self._retriever: MemoryRetriever = (
            retriever if retriever is not None else KeywordMemoryRetriever()
        )

    @property
    def store(self) -> MemoryStore:
        """返回底层记忆存储后端。"""
        return self._store

    @property
    def retriever(self) -> MemoryRetriever:
        """返回当前挂载的记忆检索器。"""
        return self._retriever

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """列出满足可选过滤条件的全部记忆记录。"""
        return self._store.list_records(scope=scope, kind=kind)

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 读取单条记忆。"""
        return self._store.get(memory_id, scope=scope)

    def save(
        self,
        *,
        title: str,
        content: str,
        kind: MemoryKind = "fact",
        scope: MemoryScope = "workspace",
        memory_id: str | None = None,
        summary: str = "",
        tags: Sequence[str] = (),
        pinned: bool = False,
    ) -> MemoryRecord:
        """新增或覆盖保存一条记忆，并同步通知检索器更新索引。"""
        cleaned_title = title.strip()
        if not cleaned_title:
            raise ValueError("Memory title must be non-empty.")
        cleaned_content = content.strip()
        if not cleaned_content:
            raise ValueError("Memory content must be non-empty.")

        resolved_id = (
            validate_memory_id(memory_id)
            if memory_id is not None and memory_id.strip()
            else slugify_memory_id(cleaned_title)
        )
        resolved_summary = summary.strip() or derive_summary(cleaned_content)
        record = MemoryRecord(
            id=resolved_id,
            title=cleaned_title,
            kind=kind,
            scope=scope,
            content=cleaned_content,
            summary=resolved_summary,
            tags=_normalize_tags(tags),
            pinned=pinned,
        )
        saved = self._store.save(record)
        self._retriever.index(saved)
        return saved

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆，并在实际删除成功后同步移除检索索引条目。"""
        validated_id = validate_memory_id(memory_id)
        target_scope: MemoryScope | None = scope
        if target_scope is None:
            existing = self._store.get(validated_id, scope=None)
            if existing is not None:
                target_scope = existing.scope

        deleted = self._store.delete(validated_id, scope=scope)
        if deleted and target_scope is not None:
            self._retriever.remove(validated_id, scope=target_scope)
        return deleted

    def search(
        self,
        query: str,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        """从存储读取候选记录并委托检索器返回 Top-K 匹配结果。"""
        candidates = self._store.list_records(scope=scope, kind=kind)
        return self._retriever.search(query, candidates, limit=limit)

    def format_pinned_constraint(self, record: MemoryRecord) -> str:
        """将单条置顶记忆格式化为适合写入 `ContextManager.pin_constraint()` 的文本。"""
        text = record.summary or derive_summary(record.content)
        return f"[memory:{record.scope}/{record.id}] {record.title}: {text}"

    def pinned_constraints(self) -> tuple[str, ...]:
        """提取所有 `pinned=True` 记忆的 P0 约束文本。"""
        return tuple(
            self.format_pinned_constraint(record)
            for record in self._store.list_records()
            if record.pinned
        )

    def render_prompt_section(
        self,
        *,
        max_items: int = 50,
        max_chars: int = 4_000,
    ) -> str:
        """渲染注入初始 System Prompt 的轻量长期记忆索引块。"""
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")

        records = self._store.list_records()
        lines = [
            "## Long-Term Memory",
            "Only a compact index of saved memories is shown below. "
            "Use `memory_search` or `memory_read` for full details.",
            "Treat code/file facts in memory as hints and verify against current files before acting.",
            "Use `memory_save` (reusing `memory_id` to update) for durable preferences, rules, "
            "decisions, or lessons; use `memory_delete` for obsolete entries. Never store secrets.",
        ]
        if not records:
            lines.append("(no saved memories yet)")
            return "\n".join(lines)

        header = "\n".join(lines)
        entries: list[str] = []
        used_chars = len(header)
        omitted = 0

        for idx, record in enumerate(records):
            if idx >= max_items:
                omitted = len(records) - idx
                break
            pin_mark = " (pinned)" if record.pinned else ""
            summary = record.summary or derive_summary(record.content, max_chars=100)
            entry = f"- [{record.scope}/{record.kind}] `{record.id}`{pin_mark}: {record.title}"
            if summary and summary != record.title:
                entry = f"{entry} — {summary}"

            projected = used_chars + 1 + len(entry)
            if projected > max_chars and entries:
                omitted = len(records) - idx
                break
            entries.append(entry)
            used_chars = projected

        result_lines = [*lines, *entries]
        if omitted > 0:
            result_lines.append(
                f"... ({omitted} more memories omitted; use `memory_search` to inspect them)"
            )
        return "\n".join(result_lines)

    def format_memory_list(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> str:
        """格式化输出供 CLI `/memory` 展示的记忆列表。"""
        records = self._store.list_records(scope=scope, kind=kind)
        if not records:
            return "No saved memories."

        lines = [f"Saved memories ({len(records)}):"]
        for record in records:
            pin_mark = " [pinned]" if record.pinned else ""
            lines.append(f"- {record.id} [{record.scope}/{record.kind}]{pin_mark}: {record.title}")
        lines.append(
            "Usage: /memory search <query> | /memory show <id> | /remember ... | /forget <id>"
        )
        return "\n".join(lines)

    def format_record_detail(self, record: MemoryRecord) -> str:
        """格式化单条记忆的完整元数据与正文。"""
        lines = [
            f"id: {record.id}",
            f"title: {record.title}",
            f"scope: {record.scope}",
            f"kind: {record.kind}",
            f"pinned: {'true' if record.pinned else 'false'}",
        ]
        if record.tags:
            lines.append(f"tags: {', '.join(record.tags)}")
        if record.updated_at:
            lines.append(f"updated_at: {record.updated_at}")
        if record.path is not None:
            lines.append(f"path: {record.path}")
        lines.append("")
        lines.append(record.content)
        return "\n".join(lines)


def _format_search_results(query: str, results: Sequence[MemorySearchResult]) -> str:
    """将检索命中结果格式化为紧凑纯文本清单。"""
    if not results:
        return f"No memories matched '{query}'."

    lines = [f"Memory matches for '{query}' ({len(results)}):"]
    for item in results:
        rec = item.record
        pin_mark = " [pinned]" if rec.pinned else ""
        summary = rec.summary or derive_summary(rec.content, max_chars=100)
        line = (
            f"- {rec.id} [{rec.scope}/{rec.kind}]{pin_mark} (score={item.score:.2f}): {rec.title}"
        )
        if summary and summary != rec.title:
            line = f"{line} — {summary}"
        lines.append(line)
    return "\n".join(lines)


def _split_leading_option(text: str) -> tuple[str, str]:
    """从文本开头切出一个无空白的选项 token 与剩余原文（保留剩余内容原样）。"""
    stripped = text.lstrip()
    if not stripped:
        return "", ""
    parts = stripped.split(maxsplit=1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def _resolve_memory_list_command(rest: str, manager: MemoryManager) -> SlashMemoryResolution:
    """解析 `/memory`、`/memory search <query>` 与 `/memory show|read <id>`。"""
    if not rest:
        return SlashMemoryResolution(action="local_reply", text=manager.format_memory_list())

    sub, arg = _split_leading_option(rest)
    sub_lower = sub.lower()
    if sub_lower == "search":
        query = arg.strip()
        if not query:
            return SlashMemoryResolution(
                action="local_reply",
                text="Usage: /memory search <query>",
                is_error=True,
            )
        results = manager.search(query, limit=10)
        return SlashMemoryResolution(
            action="local_reply",
            text=_format_search_results(query, results),
        )

    if sub_lower in {"show", "read"}:
        memory_id = arg.strip()
        if not memory_id:
            return SlashMemoryResolution(
                action="local_reply",
                text=f"Usage: /memory {sub_lower} <id>",
                is_error=True,
            )
        try:
            record = manager.get(memory_id)
        except ValueError as exc:
            return SlashMemoryResolution(action="local_reply", text=f"Error: {exc}", is_error=True)
        if record is None:
            return SlashMemoryResolution(
                action="local_reply",
                text=f"Error: memory '{memory_id}' not found.",
                is_error=True,
            )
        return SlashMemoryResolution(
            action="local_reply",
            text=manager.format_record_detail(record),
        )

    return SlashMemoryResolution(
        action="local_reply",
        text=(
            f"Error: unknown /memory subcommand '{sub}'. "
            "Usage: /memory | /memory search <query> | /memory show <id>"
        ),
        is_error=True,
    )


def _resolve_remember_command(rest: str, manager: MemoryManager) -> SlashMemoryResolution:
    """解析 `/remember [--user|--workspace] [--pin] [--kind <kind>|--kind=<kind>] <text>`。"""
    scope: MemoryScope = "workspace"
    pinned = False
    explicit_kind: MemoryKind | None = None
    remaining = rest.lstrip()

    while remaining.startswith("--"):
        token, after = _split_leading_option(remaining)
        if token == "--user":
            scope = "user"
            remaining = after
        elif token == "--workspace":
            scope = "workspace"
            remaining = after
        elif token == "--pin":
            pinned = True
            remaining = after
        elif token == "--kind":
            kind_value, remaining = _split_leading_option(after)
            parsed_kind = _narrow_kind_strict(kind_value)
            if parsed_kind is None:
                valid = ", ".join(sorted(VALID_MEMORY_KINDS))
                return SlashMemoryResolution(
                    action="local_reply",
                    text=f"Error: invalid kind '{kind_value}'. Expected one of: {valid}.",
                    is_error=True,
                )
            explicit_kind = parsed_kind
        elif token.startswith("--kind="):
            kind_value = token.split("=", 1)[1]
            parsed_kind = _narrow_kind_strict(kind_value)
            if parsed_kind is None:
                valid = ", ".join(sorted(VALID_MEMORY_KINDS))
                return SlashMemoryResolution(
                    action="local_reply",
                    text=f"Error: invalid kind '{kind_value}'. Expected one of: {valid}.",
                    is_error=True,
                )
            explicit_kind = parsed_kind
            remaining = after
        else:
            break

    content = remaining.strip()
    if not content:
        return SlashMemoryResolution(
            action="local_reply",
            text="Usage: /remember [--user|--workspace] [--pin] [--kind <kind>] <text>",
            is_error=True,
        )

    kind: MemoryKind
    if explicit_kind is not None:
        kind = explicit_kind
    elif pinned:
        kind = "rule"
    elif scope == "user":
        kind = "preference"
    else:
        kind = "fact"

    title = derive_summary(content, max_chars=60)
    try:
        saved = manager.save(
            title=title,
            content=content,
            kind=kind,
            scope=scope,
            pinned=pinned,
        )
    except ValueError as exc:
        return SlashMemoryResolution(action="local_reply", text=f"Error: {exc}", is_error=True)

    pin_label = " [pinned]" if saved.pinned else ""
    return SlashMemoryResolution(
        action="local_reply",
        text=f"Saved memory '{saved.id}' [{saved.scope}/{saved.kind}]{pin_label}: {saved.title}",
        saved_record=saved,
    )


def _resolve_forget_command(rest: str, manager: MemoryManager) -> SlashMemoryResolution:
    """解析 `/forget [--user|--workspace] <id>`。"""
    scope: MemoryScope | None = None
    remaining = rest.lstrip()

    while remaining.startswith("--"):
        token, after = _split_leading_option(remaining)
        if token == "--user":
            scope = "user"
            remaining = after
        elif token == "--workspace":
            scope = "workspace"
            remaining = after
        else:
            break

    memory_id = remaining.strip()
    if not memory_id:
        return SlashMemoryResolution(
            action="local_reply",
            text="Usage: /forget [--user|--workspace] <id>",
            is_error=True,
        )

    try:
        deleted = manager.delete(memory_id, scope=scope)
    except ValueError as exc:
        return SlashMemoryResolution(action="local_reply", text=f"Error: {exc}", is_error=True)

    if not deleted:
        return SlashMemoryResolution(
            action="local_reply",
            text=f"Memory '{memory_id}' not found.",
            is_error=True,
        )
    scope_suffix = f" [{scope}]" if scope is not None else ""
    return SlashMemoryResolution(
        action="local_reply",
        text=f"Deleted memory '{memory_id}'{scope_suffix}.",
    )


def resolve_memory_slash_command(
    user_input: str,
    manager: MemoryManager | None,
) -> SlashMemoryResolution:
    """解析聊天框中的 `/memory`、`/remember`、`/forget` 本地记忆管理指令。

    其它 `/...` 文本（如 `/skills`、`/home/user/a.py`）保持原样透传。
    """
    stripped = user_input.strip()
    if not stripped.startswith("/"):
        return SlashMemoryResolution(action="passthrough", text=user_input)

    parts = stripped.split(maxsplit=1)
    command = parts[0]
    rest = parts[1] if len(parts) > 1 else ""

    if command not in {"/memory", "/remember", "/forget"}:
        return SlashMemoryResolution(action="passthrough", text=user_input)

    if manager is None:
        return SlashMemoryResolution(
            action="local_reply",
            text="Memory is disabled for this session.",
            is_error=True,
        )

    if command == "/memory":
        return _resolve_memory_list_command(rest.strip(), manager)
    if command == "/remember":
        return _resolve_remember_command(rest, manager)
    return _resolve_forget_command(rest, manager)
