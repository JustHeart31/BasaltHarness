"""长期记忆管理器（MemoryManager）与三层渐进式 CLI 斜杠指令解析。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias

from basalt_harness.memory.store import (
    VALID_MEMORY_KINDS,
    KeywordMemoryRetriever,
    MemoryKind,
    MemoryMeta,
    MemoryRecord,
    MemoryRetriever,
    MemoryScope,
    MemorySearchResult,
    MemoryStore,
    derive_summary,
    search_records_deep,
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
    """协调 MemoryStore 与 MemoryRetriever，提供 L1/L2/L3 三层渐进式记忆访问。"""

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
        """返回当前挂载的 L1 记忆检索器。"""
        return self._retriever

    def list_metas(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryMeta, ...]:
        """列出满足可选过滤条件的 L1 轻量元数据（不读取正文）。"""
        return self._store.list_metas(scope=scope, kind=kind)

    def list_records(
        self,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
    ) -> tuple[MemoryRecord, ...]:
        """列出满足可选过滤条件的全部 L1+L2 记忆记录。"""
        return self._store.list_records(scope=scope, kind=kind)

    def get(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> MemoryRecord | None:
        """按 ID 读取单条 L1+L2 记忆（不展开 L3 扩展正文）。"""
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
        extensions: Mapping[str, str] | None = None,
    ) -> MemoryRecord:
        """新增或覆盖保存一条记忆（及可选 L3 扩展），并同步通知检索器更新 L1 索引。"""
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
        saved = self._store.save(record, extensions=extensions)
        self._retriever.index(saved.to_meta())
        return saved

    def delete(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆及其 L3 扩展目录，并在实际删除成功后同步移除检索索引条目。"""
        validated_id = validate_memory_id(memory_id)
        target_scope: MemoryScope | None = scope
        if target_scope is None:
            for meta in self._store.list_metas():
                if meta.id == validated_id:
                    target_scope = meta.scope
                    break

        deleted = self._store.delete(validated_id, scope=scope)
        if deleted and target_scope is not None:
            self._retriever.remove(validated_id, scope=target_scope)
        return deleted

    def list_extensions(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None = None,
    ) -> tuple[str, ...]:
        """列出指定记忆下已存储的 L3 扩展文件名。"""
        return self._store.list_extensions(memory_id, scope=scope)

    def read_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> str | None:
        """按需读取指定记忆的单个 L3 扩展文件内容。"""
        return self._store.read_extension(memory_id, extension_name, scope=scope)

    def _find_meta_for_scope_priority(
        self,
        memory_id: str,
        *,
        scope: MemoryScope | None,
    ) -> MemoryMeta | None:
        """按与 store 一致的优先级（workspace 优先于 user）查找目标记忆的 L1 元数据。"""
        scopes: tuple[MemoryScope, ...] = (scope,) if scope is not None else ("workspace", "user")
        for current_scope in scopes:
            for meta in self._store.list_metas(scope=current_scope):
                if meta.id == memory_id:
                    return meta
        return None

    def save_extension(
        self,
        memory_id: str,
        extension_name: str,
        content: str,
        *,
        scope: MemoryScope | None = None,
    ) -> Path:
        """向已有记忆写入或覆盖单个 L3 扩展文件，并同步更新 L1 检索索引。"""
        saved_path = self._store.save_extension(memory_id, extension_name, content, scope=scope)
        validated_id = validate_memory_id(memory_id)
        target_meta = self._find_meta_for_scope_priority(validated_id, scope=scope)
        if target_meta is not None:
            self._retriever.index(target_meta)
        return saved_path

    def delete_extension(
        self,
        memory_id: str,
        extension_name: str,
        *,
        scope: MemoryScope | None = None,
    ) -> bool:
        """删除指定记忆下的单个 L3 扩展文件，并同步更新 L1 检索索引。"""
        deleted = self._store.delete_extension(memory_id, extension_name, scope=scope)
        if deleted:
            validated_id = validate_memory_id(memory_id)
            target_meta = self._find_meta_for_scope_priority(validated_id, scope=scope)
            if target_meta is not None:
                self._retriever.index(target_meta)
        return deleted

    def search(
        self,
        query: str,
        *,
        scope: MemoryScope | None = None,
        kind: MemoryKind | None = None,
        limit: int = 5,
        deep: bool = False,
    ) -> tuple[MemorySearchResult, ...]:
        """检索记忆：默认仅检索 L1 元数据索引；`deep=True` 时融合 L2 正文兜底检索。"""
        if limit <= 0:
            raise ValueError("limit must be positive")
        l1_candidates = self._store.list_metas(scope=scope, kind=kind)
        if not l1_candidates:
            return ()

        if not deep:
            return self._retriever.search(query, l1_candidates, limit=limit)

        l1_results = self._retriever.search(query, l1_candidates, limit=len(l1_candidates))
        l2_records = self._store.list_records(scope=scope, kind=kind)
        l2_results = search_records_deep(query, l2_records, limit=max(len(l2_records), 1))

        merged: dict[tuple[MemoryScope, str], MemorySearchResult] = {}
        for item in l1_results:
            merged[(item.meta.scope, item.meta.id)] = item
        for item in l2_results:
            key = (item.meta.scope, item.meta.id)
            existing = merged.get(key)
            if existing is not None:
                merged[key] = MemorySearchResult(
                    meta=existing.meta,
                    score=round(existing.score + item.score, 4),
                    matched_layer="l1",
                )
            else:
                merged[key] = item

        ranked = list(merged.values())
        ranked.sort(key=lambda item: item.meta.id)
        ranked.sort(key=lambda item: item.meta.updated_at, reverse=True)
        ranked.sort(key=lambda item: item.score, reverse=True)
        return tuple(ranked[:limit])

    def format_pinned_constraint(self, record: MemoryMeta | MemoryRecord) -> str:
        """将单条置顶记忆格式化为适合写入 `ContextManager.pin_constraint()` 的文本。"""
        text = record.summary or (
            derive_summary(record.content) if isinstance(record, MemoryRecord) else record.title
        )
        return f"[memory:{record.scope}/{record.id}] {record.title}: {text}"

    def pinned_constraints(self) -> tuple[str, ...]:
        """从 L1 元数据提取所有 `pinned=True` 记忆的 P0 约束文本。"""
        return tuple(
            self.format_pinned_constraint(meta) for meta in self._store.list_metas() if meta.pinned
        )

    def render_prompt_section(
        self,
        *,
        max_items: int = 50,
        max_chars: int = 4_000,
    ) -> str:
        """渲染注入初始 System Prompt 的 L1 轻量记忆索引块。"""
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")

        metas = self._store.list_metas()
        lines = [
            "## Long-Term Memory (L1 Index)",
            "Memories use progressive 3-layer loading: L1 compact index below, "
            "L2 body via `memory_read`, and optional L3 attachments via `memory_read_extension`.",
            "Search defaults to fast L1 metadata (`memory_search`); pass `deep=true` to fall back to L2 body.",
            "Treat code/file facts in memory as hints and verify against current files before acting.",
            "Use `memory_save` (reusing `memory_id` to update; optional `extensions` for large L3 notes) "
            "for durable preferences, rules, decisions, or lessons; use `memory_delete` for obsolete entries. "
            "Never store secrets.",
        ]
        if not metas:
            lines.append("(no saved memories yet)")
            return "\n".join(lines)

        header = "\n".join(lines)
        entries: list[str] = []
        used_chars = len(header)
        omitted = 0

        for idx, meta in enumerate(metas):
            if idx >= max_items:
                omitted = len(metas) - idx
                break
            pin_mark = " (pinned)" if meta.pinned else ""
            ext_mark = f" [ext: {len(meta.extensions)}]" if meta.extensions else ""
            summary = meta.summary
            entry = f"- [{meta.scope}/{meta.kind}] `{meta.id}`{pin_mark}{ext_mark}: {meta.title}"
            if summary and summary != meta.title:
                entry = f"{entry} — {summary}"

            projected = used_chars + 1 + len(entry)
            if projected > max_chars and entries:
                omitted = len(metas) - idx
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
        """格式化输出供 CLI `/memory` 展示的 L1 记忆列表。"""
        metas = self._store.list_metas(scope=scope, kind=kind)
        if not metas:
            return "No saved memories."

        lines = [f"Saved memories ({len(metas)}):"]
        for meta in metas:
            pin_mark = " [pinned]" if meta.pinned else ""
            ext_mark = f" [ext: {len(meta.extensions)}]" if meta.extensions else ""
            lines.append(
                f"- {meta.id} [{meta.scope}/{meta.kind}]{pin_mark}{ext_mark}: {meta.title}"
            )
        lines.append(
            "Usage: /memory search [--deep] <query> | /memory show <id> | "
            "/memory ext <id> <name> | /remember ... | /forget <id>"
        )
        return "\n".join(lines)

    def format_record_detail(self, record: MemoryRecord) -> str:
        """格式化单条记忆的 L1 元数据与 L2 正文（L3 仅列清单，不展开内容）。"""
        lines = [
            f"id: {record.id}",
            f"title: {record.title}",
            f"scope: {record.scope}",
            f"kind: {record.kind}",
            f"pinned: {'true' if record.pinned else 'false'}",
        ]
        if record.tags:
            lines.append(f"tags: {', '.join(record.tags)}")
        if record.keywords:
            lines.append(f"keywords: {', '.join(record.keywords)}")
        if record.updated_at:
            lines.append(f"updated_at: {record.updated_at}")
        if record.path is not None:
            lines.append(f"path: {record.path}")
        lines.append("")
        lines.append(record.content)
        if record.extensions:
            lines.append("")
            lines.append(
                f"extensions (L3, use `memory_read_extension` to read): "
                f"{', '.join(record.extensions)}"
            )
        return "\n".join(lines)


def _format_search_results(
    query: str,
    results: Sequence[MemorySearchResult],
    *,
    deep: bool,
) -> str:
    """将检索命中结果格式化为紧凑纯文本清单。"""
    if not results:
        hint = "" if deep else " (try --deep to search L2 body)"
        return f"No memories matched '{query}'{hint}."

    mode_label = "L1+L2" if deep else "L1"
    lines = [f"Memory matches for '{query}' [{mode_label}] ({len(results)}):"]
    for item in results:
        meta = item.meta
        pin_mark = " [pinned]" if meta.pinned else ""
        layer_mark = " [L2]" if item.matched_layer == "l2" else ""
        ext_mark = f" [ext: {', '.join(meta.extensions)}]" if meta.extensions else ""
        summary = meta.summary
        line = (
            f"- {meta.id} [{meta.scope}/{meta.kind}]{pin_mark}{layer_mark}{ext_mark} "
            f"(score={item.score:.2f}): {meta.title}"
        )
        if summary and summary != meta.title:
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
    """解析 `/memory`、`/memory search [--deep] <query>`、`/memory show|read <id>` 与 `/memory ext <id> <name>`。"""
    if not rest:
        return SlashMemoryResolution(action="local_reply", text=manager.format_memory_list())

    sub, arg = _split_leading_option(rest)
    sub_lower = sub.lower()
    if sub_lower == "search":
        deep = False
        remaining = arg.lstrip()
        if remaining.startswith("--deep"):
            token, after = _split_leading_option(remaining)
            if token == "--deep":
                deep = True
                remaining = after
        query = remaining.strip()
        if not query:
            return SlashMemoryResolution(
                action="local_reply",
                text="Usage: /memory search [--deep] <query>",
                is_error=True,
            )
        results = manager.search(query, limit=10, deep=deep)
        return SlashMemoryResolution(
            action="local_reply",
            text=_format_search_results(query, results, deep=deep),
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

    if sub_lower in {"ext", "extension"}:
        memory_id, ext_rest = _split_leading_option(arg)
        ext_name = ext_rest.strip()
        if not memory_id or not ext_name:
            return SlashMemoryResolution(
                action="local_reply",
                text="Usage: /memory ext <id> <extension>",
                is_error=True,
            )
        try:
            content = manager.read_extension(memory_id, ext_name)
        except ValueError as exc:
            return SlashMemoryResolution(action="local_reply", text=f"Error: {exc}", is_error=True)
        if content is None:
            available = manager.list_extensions(memory_id)
            if available:
                return SlashMemoryResolution(
                    action="local_reply",
                    text=(
                        f"Error: extension '{ext_name}' not found for memory '{memory_id}'. "
                        f"Available: {', '.join(available)}."
                    ),
                    is_error=True,
                )
            return SlashMemoryResolution(
                action="local_reply",
                text=f"Error: extension '{ext_name}' not found for memory '{memory_id}'.",
                is_error=True,
            )
        return SlashMemoryResolution(
            action="local_reply",
            text=f"memory_id: {memory_id}\nextension: {ext_name}\n\n{content}",
        )

    return SlashMemoryResolution(
        action="local_reply",
        text=(
            f"Error: unknown /memory subcommand '{sub}'. "
            "Usage: /memory | /memory search [--deep] <query> | "
            "/memory show <id> | /memory ext <id> <name>"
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
