"""BasaltHarness 的上下文管理接口，负责维护活跃消息并构建模型输入。"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from basalt_harness.protocols import Model
from basalt_harness.types import Message, ModelResponse, TokenUsage


def _stringify_value(value: Any) -> str:
    """将结构化字段安全转换为文本，供字符与 Token 粗估使用。"""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _message_char_count(message: Message) -> int:
    """统计单条消息核心内容字段的字符数。"""
    total = 0
    content = message.get("content")
    if content is not None:
        total += len(_stringify_value(content))
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        total += len(_stringify_value(tool_calls))
    return total


def estimate_message_tokens(message: Message) -> int:
    """零外部依赖的单条消息 Token 粗估（按约 4 个字符 1 个 Token 估算）。"""
    chars = _message_char_count(message)
    if chars == 0:
        return 0
    return max(1, chars // 4)


def estimate_messages_chars(messages: Sequence[Message]) -> int:
    """统计消息序列核心内容字段的总字符数。"""
    return sum(_message_char_count(msg) for msg in messages)


def estimate_messages_tokens(messages: Sequence[Message]) -> int:
    """零外部依赖的轻量 Token 粗估（按约 4 个字符 1 个 Token 估算）。"""
    total_chars = estimate_messages_chars(messages)
    if total_chars == 0:
        return 0
    return max(1, total_chars // 4)


@dataclass(frozen=True, slots=True)
class ContextStats:
    """当前上下文规模、预算与最近一次真实 Prompt Token 的只读快照。"""

    message_count: int
    total_chars: int
    estimated_tokens: int
    last_prompt_tokens: int | None = None
    token_budget: int | None = None

    @property
    def usage_ratio(self) -> float | None:
        """返回当前上下文占用预算的比例；未配置预算时返回 None。"""
        if self.token_budget is None:
            return None
        current = max(self.estimated_tokens, self.last_prompt_tokens or 0)
        return current / self.token_budget


class ContextTransform(Protocol):
    """上下文加工变换协议：接收浅拷贝的消息列表与统计快照，返回加工后的新列表。"""

    def __call__(self, messages: list[Message], stats: ContextStats, /) -> list[Message]:
        """对即将发给模型的上下文消息列表执行裁剪、折叠、压缩或注入。"""
        ...


class ContextPreparer(Protocol):
    """上下文压缩器协议：在每轮调模型前原地推进活跃历史上下文。"""

    def prepare(
        self,
        messages: list[Message],
        *,
        model: Model | None = None,
        current_user_prompt: str | None = None,
        pinned_constraints: Sequence[str] = (),
    ) -> Any:
        """对活跃 `messages` 执行必要的转存、裁剪或摘要压缩。"""
        ...


class ContextManager:
    """管理活跃消息、置顶约束和上下文预算统计。

    `prepare()` 允许已配置的压缩器原地更新消息列表。
    `build_messages()` 按顺序对消息字典的浅拷贝应用变换，生成本轮模型输入。
    """

    def __init__(
        self,
        *,
        system_prompt: str | None = None,
        messages: list[Message] | None = None,
        transforms: Sequence[ContextTransform] = (),
        token_budget: int | None = None,
        compactor: ContextPreparer | None = None,
        pinned_constraints: Sequence[str] = (),
    ) -> None:
        if token_budget is not None and token_budget <= 0:
            raise ValueError("token_budget must be positive or None")

        if messages is not None:
            self._messages = messages
        elif system_prompt:
            self._messages = [{"role": "system", "content": system_prompt}]
        else:
            self._messages = []

        self._transforms: list[ContextTransform] = list(transforms)
        self._token_budget = token_budget
        self._compactor = compactor
        self._pinned_constraints: list[str] = []
        self._last_prompt_tokens: int | None = None
        for item in pinned_constraints:
            self.pin_constraint(item)

    @property
    def messages(self) -> list[Message]:
        """返回活跃消息列表的引用。"""
        return self._messages

    @property
    def transforms(self) -> tuple[ContextTransform, ...]:
        """返回已挂载的上下文加工器只读元组。"""
        return tuple(self._transforms)

    @property
    def token_budget(self) -> int | None:
        """返回配置的 Token 预算上限。"""
        return self._token_budget

    @property
    def compactor(self) -> ContextPreparer | None:
        """返回配置的上下文压缩器。"""
        return self._compactor

    @property
    def pinned_constraints(self) -> tuple[str, ...]:
        """返回 P0 永不丢失置顶约束的只读元组。"""
        return tuple(self._pinned_constraints)

    def pin_constraint(self, constraint: str) -> None:
        """登记一条 P0 置顶约束（去重保序，不向消息字典写入非标准字段）。"""
        cleaned = constraint.strip()
        if not cleaned:
            raise ValueError("constraint must be non-empty")
        if cleaned not in self._pinned_constraints:
            self._pinned_constraints.append(cleaned)

    def unpin_constraint(self, constraint: str, *, prefix: bool = False) -> bool:
        """移除已登记的 P0 置顶约束（默认精确匹配，prefix=True 时按前缀移除），有移除时返回 True。"""
        cleaned = constraint.strip()
        if not cleaned:
            return False
        if not prefix:
            try:
                self._pinned_constraints.remove(cleaned)
            except ValueError:
                return False
            return True
        before = len(self._pinned_constraints)
        self._pinned_constraints = [
            item for item in self._pinned_constraints if not item.startswith(cleaned)
        ]
        return len(self._pinned_constraints) < before

    def add_message(self, message: Message) -> None:
        """向活跃消息列表追加一条消息。"""
        self._messages.append(message)

    def add_user(self, content: str) -> None:
        """追加一条 user 消息。"""
        self._messages.append({"role": "user", "content": content})

    def add_assistant(self, response: ModelResponse) -> None:
        """将模型标准化响应转换为 assistant 消息并写入历史。"""
        self._messages.append(response.to_assistant_message())

    def add_tool(self, tool_call_id: str, content: str) -> None:
        """追加一条 tool 观察消息。"""
        self._messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": content,
            }
        )

    def add_transform(self, transform: ContextTransform) -> None:
        """向编译管线末尾追加一个上下文加工器。"""
        self._transforms.append(transform)

    def record_usage(self, usage: TokenUsage | None) -> None:
        """记录最近一次模型返回的真实 prompt_tokens，辅助预算判断。"""
        if usage is not None:
            self._last_prompt_tokens = usage.prompt_tokens

    def stats(self) -> ContextStats:
        """计算活跃消息的规模与预算占用快照。"""
        total_chars = estimate_messages_chars(self._messages)
        estimated = 0 if total_chars == 0 else max(1, total_chars // 4)
        return ContextStats(
            message_count=len(self._messages),
            total_chars=total_chars,
            estimated_tokens=estimated,
            last_prompt_tokens=self._last_prompt_tokens,
            token_budget=self._token_budget,
        )

    def prepare(
        self,
        *,
        model: Model | None = None,
        current_user_prompt: str | None = None,
    ) -> Any:
        """调用内置压缩器原地推进活跃历史上下文（无压缩器时直接返回 None）。"""
        if self._compactor is None:
            return None
        return self._compactor.prepare(
            self._messages,
            model=model,
            current_user_prompt=current_user_prompt,
            pinned_constraints=self.pinned_constraints,
        )

    def _missing_pinned_constraints(self, messages: Sequence[Message]) -> list[str]:
        """筛选尚未出现在 system 消息或压缩/归档约束块中的活跃 P0 置顶约束。"""
        if not self._pinned_constraints:
            return []
        existing_texts: list[str] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            if role == "system" or (
                role == "user"
                and (content.startswith("[Compacted]") or content.startswith("[Archived "))
            ):
                existing_texts.append(content)
        return [
            item
            for item in self._pinned_constraints
            if not any(item in text for text in existing_texts)
        ]

    def build_messages(self) -> list[Message]:
        """浅拷贝活跃消息字典，动态注入未呈现的置顶约束，依次应用变换并返回本轮模型输入。"""
        working: list[Message] = [dict(msg) for msg in self._messages]

        missing_pinned = self._missing_pinned_constraints(working)
        if missing_pinned:
            pinned_block = "## Pinned Constraints (Must Follow)\n" + "\n".join(
                f"- {item}" for item in missing_pinned
            )
            first_system_idx = next(
                (idx for idx, msg in enumerate(working) if msg.get("role") == "system"),
                None,
            )
            if first_system_idx is not None:
                existing_content = working[first_system_idx].get("content")
                existing_text = existing_content if isinstance(existing_content, str) else ""
                updated_content = (
                    f"{existing_text}\n\n{pinned_block}" if existing_text.strip() else pinned_block
                )
                working[first_system_idx] = {
                    **working[first_system_idx],
                    "content": updated_content,
                }
            else:
                working.insert(0, {"role": "system", "content": pinned_block})

        if not self._transforms:
            return working

        snapshot = self.stats()
        for transform in self._transforms:
            working = transform(working, snapshot)
        return working
