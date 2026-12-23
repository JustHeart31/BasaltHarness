"""四步渐进式上下文压缩引擎：tool_result_budget、snip_compact、micro_compact 与 compact_history。"""

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from basalt_harness.context import estimate_messages_chars
from basalt_harness.protocols import Model
from basalt_harness.types import Message

_logger = logging.getLogger(__name__)

_OFFLOAD_MARKER = "[Tool result offloaded to "
_MICRO_MARKER = "[Compacted tool result:"
_ARCHIVE_MARKER = "[Archived "
_COMPACTED_MARKER = "[Compacted]"
_DIRECTIVES_HEADER = "Preserved user directives:"
_CONSTRAINTS_SECTION_HEADER = "## User Constraints & Directives (Must Follow)"
_CURRENT_REQUEST_SECTION_HEADER = "## Current User Request"
_NO_ACTIVE_REQUEST_PLACEHOLDER = "(no active user request recorded)"

_SUMMARY_SYSTEM_PROMPT = (
    "You compress an AI agent conversation into a concise, strictly factual state summary. "
    "Include only verified facts from the conversation: completed actions, modified or read file paths, "
    "key tool outputs/errors, user constraints/prohibitions, decisions, and pending work. "
    "Do not invent details and do not repeat the full raw tool outputs."
)


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    """四步上下文压缩配置，集中管理各阶段触发与保留阈值。"""

    transcript_dir: Path = Path(".transcripts")

    # Step 1: tool_result_budget（单批最新 tool_result 预算与大输出落盘）
    tool_result_max_chars: int = 40_000
    tool_result_offload_min_chars: int = 30_000
    tool_result_preview_chars: int = 2_000

    # Step 2: snip_compact（消息条数达到阈值时头尾裁剪）
    snip_trigger_messages: int = 50
    snip_target_messages: int = 30
    snip_keep_head: int = 3

    # Step 3 & Step 4: 基于总字符数的触发阈值与压缩目标（兼顾 64K 安全线与 128K+ 注意力质量）
    context_char_limit: int = 160_000
    micro_keep_recent_read_results: int = 3
    micro_min_result_chars: int = 120
    micro_target_ratio: float = 0.8

    # Step 4: 摘要请求输入上限，防止摘要请求自身撑爆上下文
    summary_max_input_chars: int = 100_000

    # 防约束漂移：历史 user 指令摘录上限（P0 pinned_constraints 不受此上限裁剪）
    max_preserved_directives: int = 20
    max_directive_chars: int = 300

    def __post_init__(self) -> None:
        if self.tool_result_max_chars <= 0:
            raise ValueError("tool_result_max_chars must be positive")
        if self.tool_result_offload_min_chars <= 0:
            raise ValueError("tool_result_offload_min_chars must be positive")
        if self.tool_result_preview_chars <= 0:
            raise ValueError("tool_result_preview_chars must be positive")
        if self.tool_result_preview_chars >= self.tool_result_offload_min_chars:
            raise ValueError(
                "tool_result_preview_chars must be less than tool_result_offload_min_chars"
            )
        if self.snip_keep_head < 0:
            raise ValueError("snip_keep_head must be non-negative")
        if self.snip_target_messages <= self.snip_keep_head + 1:
            raise ValueError("snip_target_messages must be greater than snip_keep_head + 1")
        if self.snip_trigger_messages <= self.snip_target_messages:
            raise ValueError("snip_trigger_messages must be greater than snip_target_messages")
        if self.context_char_limit <= 0:
            raise ValueError("context_char_limit must be positive")
        if self.micro_keep_recent_read_results < 0:
            raise ValueError("micro_keep_recent_read_results must be non-negative")
        if self.micro_min_result_chars <= 0:
            raise ValueError("micro_min_result_chars must be positive")
        if not (0 < self.micro_target_ratio <= 1.0):
            raise ValueError("micro_target_ratio must be in (0, 1.0]")
        if self.summary_max_input_chars <= 0:
            raise ValueError("summary_max_input_chars must be positive")
        if self.max_preserved_directives <= 0:
            raise ValueError("max_preserved_directives must be positive")
        if self.max_directive_chars <= 0:
            raise ValueError("max_directive_chars must be positive")


@dataclass(frozen=True, slots=True)
class CompactionReport:
    """单次 `ContextCompactor.prepare()` 执行后的压缩报告。"""

    ran_steps: tuple[str, ...] = ()
    offloaded_tool_results: int = 0
    snipped_messages: int = 0
    micro_compacted_results: int = 0
    compacted_history: bool = False
    transcript_paths: tuple[Path, ...] = ()
    preserved_constraints: tuple[str, ...] = ()
    chars_before: int = 0
    chars_after: int = 0


def _content_as_text(content: object) -> str:
    """将消息 content 转为文本字符串，便于长度判定与归档落盘。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False)
    except TypeError:
        return str(content)


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _make_transcript_filename(prefix: str, ext: str) -> str:
    """生成带 UTC 时间戳与随机后缀的唯一归档文件名。"""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return f"{prefix}_{stamp}_{suffix}.{ext}"


def _write_json_transcript(
    transcript_dir: Path,
    prefix: str,
    messages: Sequence[Message],
) -> Path:
    """将完整消息历史以 UTF-8 JSON 写入 `.transcripts/`，返回绝对路径。"""
    root = transcript_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / _make_transcript_filename(prefix, "json")
    path.write_text(json.dumps(list(messages), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _prepare_text_artifact_path(transcript_dir: Path, prefix: str) -> Path:
    """计算单条工具输出归档文件的目标绝对路径（尚未创建目录或写入磁盘）。"""
    root = transcript_dir.expanduser().resolve()
    return root / _make_transcript_filename(prefix, "txt")


def _write_text_artifact(transcript_dir: Path, prefix: str, content: str) -> Path:
    """将单条工具完整输出以 UTF-8 文本写入 `.transcripts/`，返回绝对路径。"""
    path = _prepare_text_artifact_path(transcript_dir, prefix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _split_system_prefix(messages: Sequence[Message]) -> tuple[list[Message], list[Message]]:
    """分离位于对话最前端的连续 system 消息，确保裁剪/摘要始终保留系统约束。"""
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        idx += 1
    return list(messages[:idx]), list(messages[idx:])


def _group_atomic_messages(body: Sequence[Message]) -> list[list[Message]]:
    """将 `assistant(tool_calls)` 及其紧随的所有 `role='tool'` 结果合并为不可拆分的原子组。"""
    groups: list[list[Message]] = []
    idx = 0
    total = len(body)
    while idx < total:
        msg = body[idx]
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            group = [msg]
            idx += 1
            while idx < total and body[idx].get("role") == "tool":
                group.append(body[idx])
                idx += 1
            groups.append(group)
        else:
            groups.append([msg])
            idx += 1
    return groups


def apply_tool_result_budget(
    messages: list[Message],
    config: CompactionConfig,
) -> tuple[int, list[Path]]:
    """Step 1：检查最新一批 tool_result 总长度，超预算时按长度降序将超长结果落盘转存。"""
    batch_indices: list[int] = []
    idx = len(messages) - 1
    while idx >= 0 and messages[idx].get("role") == "tool":
        batch_indices.append(idx)
        idx -= 1

    if not batch_indices:
        return 0, []

    batch_indices.reverse()
    lengths: dict[int, int] = {
        i: len(_content_as_text(messages[i].get("content"))) for i in batch_indices
    }
    batch_total = sum(lengths.values())
    if batch_total <= config.tool_result_max_chars:
        return 0, []

    offloaded = 0
    paths: list[Path] = []
    offloaded_indices: set[int] = set()

    def _offload_pass(min_chars: int) -> None:
        nonlocal batch_total, offloaded
        candidates = sorted(
            (
                i
                for i in batch_indices
                if i not in offloaded_indices
                and lengths[i] > min_chars
                and not _content_as_text(messages[i].get("content")).startswith(_OFFLOAD_MARKER)
            ),
            key=lambda i: lengths[i],
            reverse=True,
        )
        for target_idx in candidates:
            if batch_total <= config.tool_result_max_chars:
                break
            raw = _content_as_text(messages[target_idx].get("content"))
            saved_path = _prepare_text_artifact_path(config.transcript_dir, "tool_result")
            preview = raw[: config.tool_result_preview_chars]
            replacement = (
                f"{_OFFLOAD_MARKER}{saved_path} ({len(raw)} chars). "
                f"Preview (first {len(preview)} chars):]\n{preview}"
            )
            if len(replacement) >= len(raw):
                continue
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            saved_path.write_text(raw, encoding="utf-8")
            messages[target_idx] = {**messages[target_idx], "content": replacement}
            batch_total -= len(raw) - len(replacement)
            offloaded += 1
            offloaded_indices.add(target_idx)
            paths.append(saved_path)

    # 第一轮：按单条长度从大到小转存超过 tool_result_offload_min_chars 的条目
    _offload_pass(config.tool_result_offload_min_chars)

    # 第二轮兜底：并发多条中等结果仍超预算时，放宽阈值至 preview_chars * 2 继续转存最大剩余条目
    if batch_total > config.tool_result_max_chars:
        fallback_min_chars = config.tool_result_preview_chars * 2
        if fallback_min_chars < config.tool_result_offload_min_chars:
            _offload_pass(fallback_min_chars)

    return offloaded, paths


def _normalize_directive(text: str, max_chars: int) -> str:
    """将用户指令规整为单行，并在超长时截断，避免旧日志粘连撑爆约束区。"""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[:max_chars]}..."


def _parse_bullet_lines_after(text: str, header: str) -> list[str]:
    """从指定标题行之后提取 `- ...` 列表项，遇到下一个 Markdown 节标题时停止。"""
    lines = text.splitlines()
    start_idx = -1
    for idx, line in enumerate(lines):
        if line.strip() == header:
            start_idx = idx + 1
            break
    if start_idx < 0:
        return []

    items: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if stripped.startswith("## "):
            break
        if stripped.startswith("- "):
            item = stripped[2:].strip()
            if item:
                items.append(item)
    return items


def _parse_section_text_after(text: str, header: str) -> str:
    """提取指定 Markdown 节标题之后、下一个 `## ` 节之前的正文文本。"""
    lines = text.splitlines()
    start_idx = -1
    for idx, line in enumerate(lines):
        if line.strip() == header:
            start_idx = idx + 1
            break
    if start_idx < 0:
        return ""

    body_lines: list[str] = []
    for line in lines[start_idx:]:
        if line.strip().startswith("## "):
            break
        body_lines.append(line)
    return "\n".join(body_lines).strip()


def _extract_directives_from_messages(
    messages: Sequence[Message],
    *,
    max_directive_chars: int,
    exclude_text: str | None = None,
) -> list[str]:
    """从消息序列提取用户指令，并链式继承旧 `[Archived]`/`[Compacted]` 中的保留约束与前序请求。"""
    excluded_norm = (
        _normalize_directive(exclude_text, max_directive_chars)
        if exclude_text is not None and exclude_text.strip()
        else None
    )
    extracted: list[str] = []
    seen: set[str] = set()

    def add_item(item: str) -> None:
        if item and item not in seen:
            seen.add(item)
            extracted.append(item)

    for msg in messages:
        if msg.get("role") != "user":
            continue
        raw = _content_as_text(msg.get("content")).strip()
        if not raw:
            continue
        if raw.startswith(_ARCHIVE_MARKER):
            for inherited in _parse_bullet_lines_after(raw, _DIRECTIVES_HEADER):
                if excluded_norm is not None and inherited == excluded_norm:
                    continue
                add_item(inherited)
            continue
        if raw.startswith(_COMPACTED_MARKER):
            for inherited in _parse_bullet_lines_after(raw, _CONSTRAINTS_SECTION_HEADER):
                if excluded_norm is not None and inherited == excluded_norm:
                    continue
                add_item(inherited)
            prior_request = _parse_section_text_after(raw, _CURRENT_REQUEST_SECTION_HEADER)
            if prior_request and prior_request != _NO_ACTIVE_REQUEST_PLACEHOLDER:
                normalized_req = _normalize_directive(prior_request, max_directive_chars)
                if excluded_norm is None or normalized_req != excluded_norm:
                    add_item(normalized_req)
            continue

        normalized = _normalize_directive(raw, max_directive_chars)
        if excluded_norm is not None and normalized == excluded_norm:
            continue
        add_item(normalized)

    return extracted


def _merge_constraints(
    pinned: Sequence[str],
    extracted: Sequence[str],
    *,
    max_preserved_directives: int,
) -> list[str]:
    """按 P0 置顶约束优先、P1 历史用户指令兜底的规则去重合并（保留首条历史指令与最新指令）。"""
    pinned_clean: list[str] = []
    seen: set[str] = set()
    for item in pinned:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            pinned_clean.append(cleaned)

    remaining = [item for item in extracted if item and item not in seen]
    if len(remaining) > max_preserved_directives:
        if max_preserved_directives >= 2:
            remaining = [remaining[0], *remaining[-(max_preserved_directives - 1) :]]
        else:
            remaining = [remaining[-1]]

    return [*pinned_clean, *remaining]


def snip_compact(
    messages: list[Message],
    config: CompactionConfig,
    *,
    pinned_constraints: Sequence[str] = (),
) -> tuple[int, Path | None]:
    """Step 2：消息数量达阈值时，先归档完整历史，再向目标条数做原子组裁剪并保活被裁区用户指令。"""
    system_prefix, body = _split_system_prefix(messages)
    if len(body) < config.snip_trigger_messages:
        return 0, None

    groups = _group_atomic_messages(body)
    head_end_group = -1
    head_count = 0
    if config.snip_keep_head > 0:
        for idx, group in enumerate(groups):
            head_end_group = idx
            head_count += len(group)
            if head_count >= config.snip_keep_head:
                break

    keep_tail = config.snip_target_messages - config.snip_keep_head - 1
    tail_start_group = len(groups)
    tail_count = 0
    for idx in range(len(groups) - 1, -1, -1):
        tail_start_group = idx
        tail_count += len(group_item) if (group_item := groups[idx]) else 0
        if tail_count >= keep_tail:
            break

    # 若原子组对齐后头尾重叠或中间没有可删组，则不改动历史
    if head_end_group + 1 >= tail_start_group:
        return 0, None

    transcript_path = _write_json_transcript(config.transcript_dir, "snip", messages)
    head_msgs = [msg for group in groups[: head_end_group + 1] for msg in group]
    snipped_msgs = [msg for group in groups[head_end_group + 1 : tail_start_group] for msg in group]
    tail_msgs = [msg for group in groups[tail_start_group:] for msg in group]
    snipped_count = len(snipped_msgs)

    extracted_directives = _extract_directives_from_messages(
        snipped_msgs,
        max_directive_chars=config.max_directive_chars,
    )
    preserved = _merge_constraints(
        pinned_constraints,
        extracted_directives,
        max_preserved_directives=config.max_preserved_directives,
    )

    archive_text = (
        f"{_ARCHIVE_MARKER}{snipped_count} messages. Full transcript saved to: {transcript_path}]"
    )
    if preserved:
        bullet_lines = "\n".join(f"- {item}" for item in preserved)
        archive_text = f"{archive_text}\n\n{_DIRECTIVES_HEADER}\n{bullet_lines}"

    archive_marker: Message = {
        "role": "user",
        "content": archive_text,
    }
    messages[:] = [*system_prefix, *head_msgs, archive_marker, *tail_msgs]
    return snipped_count, transcript_path


def micro_compact(
    messages: list[Message],
    config: CompactionConfig,
) -> tuple[int, list[Path]]:
    """Step 3：超过字符上限时，落盘并缩短模型已读过的早期工具结果直至降至 80% 阈值。"""
    current_chars = estimate_messages_chars(messages)
    if current_chars <= config.context_char_limit:
        return 0, []

    last_assistant_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "assistant":
            last_assistant_idx = idx
            break

    if last_assistant_idx <= 0:
        return 0, []

    read_tool_indices = [
        idx for idx in range(last_assistant_idx) if messages[idx].get("role") == "tool"
    ]
    if config.micro_keep_recent_read_results > 0:
        if len(read_tool_indices) <= config.micro_keep_recent_read_results:
            return 0, []
        candidate_indices = read_tool_indices[: -config.micro_keep_recent_read_results]
    else:
        candidate_indices = read_tool_indices

    target_chars = int(config.context_char_limit * config.micro_target_ratio)
    compacted_count = 0
    paths: list[Path] = []

    for idx in candidate_indices:
        if current_chars <= target_chars:
            break
        raw = _content_as_text(messages[idx].get("content"))
        if raw.startswith(_MICRO_MARKER) or len(raw) <= config.micro_min_result_chars:
            continue

        saved_path = _prepare_text_artifact_path(config.transcript_dir, "micro")
        placeholder = f"{_MICRO_MARKER} full output ({len(raw)} chars) saved to {saved_path}]"
        # 路径过长时占位符可能不短于原文，跳过替换避免反向膨胀上下文
        if len(placeholder) >= len(raw):
            continue
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        saved_path.write_text(raw, encoding="utf-8")
        messages[idx] = {**messages[idx], "content": placeholder}
        current_chars -= len(raw) - len(placeholder)
        compacted_count += 1
        paths.append(saved_path)

    return compacted_count, paths


def _find_active_user_request(
    body: Sequence[Message],
    current_user_prompt: str | None,
) -> str:
    """提取当前活跃用户目标，优先使用入口捕获的 prompt，否则从历史倒序查找。"""
    if current_user_prompt is not None and current_user_prompt.strip():
        return current_user_prompt.strip()

    for msg in reversed(body):
        if msg.get("role") != "user":
            continue
        text = _content_as_text(msg.get("content")).strip()
        if not text:
            continue
        if text.startswith(_ARCHIVE_MARKER) or text.startswith(_COMPACTED_MARKER):
            continue
        return text
    return _NO_ACTIVE_REQUEST_PLACEHOLDER


def _format_history_for_summary(messages: Sequence[Message], max_chars: int) -> str:
    """将待摘要历史整理为紧凑纯文本，供模型或规则兜底摘要使用。"""
    lines: list[str] = []
    for msg in messages:
        role = str(msg.get("role", "unknown"))
        content = _content_as_text(msg.get("content")).strip()
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            call_names = []
            if isinstance(tool_calls, list):
                for item in tool_calls:
                    if isinstance(item, dict):
                        func = item.get("function")
                        if isinstance(func, dict) and func.get("name"):
                            call_names.append(str(func["name"]))
            calls_desc = ", ".join(call_names) or "tool_calls"
            lines.append(f"[{role}] (called: {calls_desc}) {content}".strip())
        elif content:
            lines.append(f"[{role}] {content}")
    return _truncate("\n".join(lines), max_chars)


def _fallback_factual_summary(
    history_messages: Sequence[Message],
    transcript_path: Path,
) -> str:
    """当未提供模型或摘要请求失败时，生成确定性的纯事实本地摘要。"""
    assistant_notes: list[str] = []
    tool_count = 0
    for msg in history_messages:
        role = msg.get("role")
        if role == "tool":
            tool_count += 1
        elif role == "assistant":
            text = _content_as_text(msg.get("content")).strip()
            if text:
                assistant_notes.append(text[:200])

    recent_notes = assistant_notes[-3:]
    summary_lines = [
        f"- Compacted {len(history_messages)} historical messages ({tool_count} tool results).",
        f"- Full uncompacted transcript path: {transcript_path}",
    ]
    for note in recent_notes:
        summary_lines.append(f"- Recent assistant state: {note}")
    return "\n".join(summary_lines)


def _generate_factual_summary(
    history_messages: Sequence[Message],
    config: CompactionConfig,
    transcript_path: Path,
    model: Model | None,
) -> str:
    """请求模型生成只包含事实的状态摘要；失败时自动回退本地规则摘要。"""
    if model is None or not history_messages:
        return _fallback_factual_summary(history_messages, transcript_path)

    serialized = _format_history_for_summary(history_messages, config.summary_max_input_chars)
    prompt_messages: list[Message] = [
        {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Summarize the verified factual progress and current state of the following "
                f"conversation history:\n\n{serialized}"
            ),
        },
    ]
    try:
        response = model.generate(prompt_messages, tools=())
    except Exception:
        _logger.warning(
            "Step 4 factual summary generation failed; falling back to local summary.",
            exc_info=True,
        )
        return _fallback_factual_summary(history_messages, transcript_path)

    summary = (response.content or "").strip()
    if not summary:
        return _fallback_factual_summary(history_messages, transcript_path)
    return summary


def compact_history(
    messages: list[Message],
    config: CompactionConfig,
    *,
    model: Model | None = None,
    current_user_prompt: str | None = None,
    pinned_constraints: Sequence[str] = (),
    source_messages: Sequence[Message] | None = None,
) -> tuple[bool, Path | None]:
    """Step 4：字符数仍超限时，落盘全文、硬保活用户约束、生成事实摘要并分离当前请求。

    若提供 `source_messages`（例如 Step 3 micro_compact 前的快照），则归档与摘要生成优先读取
    该完整历史，避免摘要模型只看到占位符而丢失工具输出事实。
    """
    if estimate_messages_chars(messages) <= config.context_char_limit:
        return False, None

    summary_source = source_messages if source_messages is not None else messages
    transcript_path = _write_json_transcript(config.transcript_dir, "compact", summary_source)
    system_prefix, body = _split_system_prefix(messages)
    groups = _group_atomic_messages(body)

    # 若末尾是尚未被模型读取的新一轮工具原子组，则将其保留在摘要消息之后
    unread_tail_group: list[Message] = []
    history_groups = groups
    if groups and groups[-1][-1].get("role") == "tool":
        unread_tail_group = groups[-1]
        history_groups = groups[:-1]

    if source_messages is not None:
        _, source_body = _split_system_prefix(source_messages)
        source_groups = _group_atomic_messages(source_body)
        if source_groups and source_groups[-1][-1].get("role") == "tool":
            source_history_groups = source_groups[:-1]
        else:
            source_history_groups = source_groups
        history_messages = [msg for group in source_history_groups for msg in group]
    else:
        history_messages = [msg for group in history_groups for msg in group]

    active_request = _find_active_user_request(body, current_user_prompt)
    extracted_directives = _extract_directives_from_messages(
        history_messages,
        max_directive_chars=config.max_directive_chars,
        exclude_text=active_request,
    )
    preserved = _merge_constraints(
        pinned_constraints,
        extracted_directives,
        max_preserved_directives=config.max_preserved_directives,
    )

    factual_summary = _generate_factual_summary(
        history_messages,
        config,
        transcript_path,
        model,
    )

    sections: list[str] = []
    if preserved:
        bullet_lines = "\n".join(f"- {item}" for item in preserved)
        sections.append(f"{_CONSTRAINTS_SECTION_HEADER}\n{bullet_lines}")
    sections.append(f"## Factual State Summary\n{factual_summary}")
    sections.append(f"{_CURRENT_REQUEST_SECTION_HEADER}\n{active_request}")

    compacted_message: Message = {
        "role": "user",
        "content": (
            f"{_COMPACTED_MARKER} Full transcript saved to: {transcript_path}\n\n"
            + "\n\n".join(sections)
        ),
    }
    messages[:] = [*system_prefix, compacted_message, *unread_tail_group]
    return True, transcript_path


class ContextCompactor:
    """按 4 步渐进流水线编排上下文压缩：Step 1/2 每轮执行，Step 3/4 按阈值按需触发。"""

    def __init__(self, config: CompactionConfig | None = None) -> None:
        self.config = config if config is not None else CompactionConfig()

    def prepare(
        self,
        messages: list[Message],
        *,
        model: Model | None = None,
        current_user_prompt: str | None = None,
        pinned_constraints: Sequence[str] = (),
    ) -> CompactionReport:
        """在调模型前原地压缩活跃上下文，并在压缩全过程中保护用户约束不漂移。"""
        chars_before = estimate_messages_chars(messages)
        ran_steps: list[str] = []
        transcript_paths: list[Path] = []

        # Step 1 & Step 2: 每轮固定检查
        offloaded, step1_paths = apply_tool_result_budget(messages, self.config)
        if offloaded > 0:
            ran_steps.append("tool_result_budget")
            transcript_paths.extend(step1_paths)

        snipped, snip_path = snip_compact(
            messages,
            self.config,
            pinned_constraints=pinned_constraints,
        )
        if snipped > 0:
            ran_steps.append("snip_compact")
            if snip_path is not None:
                transcript_paths.append(snip_path)

        # Step 3: 前两步后若仍超过 CONTEXT_CHAR_LIMIT 才触发 micro_compact
        micro_count = 0
        pre_micro_messages: list[Message] | None = None
        if estimate_messages_chars(messages) > self.config.context_char_limit:
            pre_micro_messages = [dict(msg) for msg in messages]
            micro_count, micro_paths = micro_compact(messages, self.config)
            if micro_count > 0:
                ran_steps.append("micro_compact")
                transcript_paths.extend(micro_paths)

        # Step 4: micro_compact 后仍超过 CONTEXT_CHAR_LIMIT 才触发 LLM 状态摘要压缩
        did_compact_history = False
        if estimate_messages_chars(messages) > self.config.context_char_limit:
            did_compact_history, compact_path = compact_history(
                messages,
                self.config,
                model=model,
                current_user_prompt=current_user_prompt,
                pinned_constraints=pinned_constraints,
                source_messages=pre_micro_messages if micro_count > 0 else None,
            )
            if did_compact_history:
                ran_steps.append("compact_history")
                if compact_path is not None:
                    transcript_paths.append(compact_path)

        preserved = _merge_constraints(
            pinned_constraints,
            _extract_directives_from_messages(
                messages,
                max_directive_chars=self.config.max_directive_chars,
            )
            if (snipped > 0 or did_compact_history)
            else (),
            max_preserved_directives=self.config.max_preserved_directives,
        )

        return CompactionReport(
            ran_steps=tuple(ran_steps),
            offloaded_tool_results=offloaded,
            snipped_messages=snipped,
            micro_compacted_results=micro_count,
            compacted_history=did_compact_history,
            transcript_paths=tuple(transcript_paths),
            preserved_constraints=tuple(preserved),
            chars_before=chars_before,
            chars_after=estimate_messages_chars(messages),
        )
