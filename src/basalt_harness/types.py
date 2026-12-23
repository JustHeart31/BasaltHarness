"""模型层、工具层与 Agent 主循环共享的核心数据结构。"""

import json
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

Message: TypeAlias = dict[str, Any]
StopReason: TypeAlias = Literal["completed", "max_steps"]


@dataclass(frozen=True, slots=True)
class ToolSchema:
    """暴露给大模型的工具 JSON-Schema 描述。"""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_tool(self) -> dict[str, Any]:
        """转换为 OpenAI Chat Completions 接口所需的 tool 定义结构。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class ToolCall:
    """从模型回复中解析出的标准化工具调用请求。"""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    # 当模型输出非法 JSON 参数时记录错误说明，便于作为观察结果反馈给模型自纠
    parse_error: str | None = None

    def to_openai_dict(self) -> dict[str, Any]:
        """序列化回 OpenAI assistant 消息中的 tool_calls 条目。"""
        if self.parse_error is not None:
            # 绝不将非法 JSON 原样回放给严格兼容接口，改为合法 JSON 包装以便模型结合 tool 错误自纠
            serialized_arguments = (
                json.dumps({"_invalid_arguments": self.raw_arguments}, ensure_ascii=False)
                if self.raw_arguments
                else "{}"
            )
        elif self.raw_arguments.strip():
            serialized_arguments = self.raw_arguments
        else:
            serialized_arguments = json.dumps(self.arguments, ensure_ascii=False)
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": serialized_arguments,
            },
        }


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """单次或累计的模型 Token 用量统计。"""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def add(self, other: "TokenUsage") -> "TokenUsage":
        """累加两次 TokenUsage 统计并返回新的只读快照。"""
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Model 层返回的标准化响应结构。"""

    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning_content: str | None = None
    usage: TokenUsage | None = None
    elapsed_seconds: float | None = None

    def to_assistant_message(self) -> Message:
        """转换为标准 assistant 消息字典，追加到全局对话历史。"""
        msg: Message = {
            "role": "assistant",
            "content": self.content,
        }
        # 仅在存在工具调用时写入 tool_calls，避免部分兼容接口报错
        if self.tool_calls:
            msg["tool_calls"] = [call.to_openai_dict() for call in self.tool_calls]
        return msg


@dataclass(frozen=True, slots=True)
class AgentResult:
    """单次 `BasaltAgent.run()` 执行完成后的返回结果。"""

    content: str
    steps: int
    stop_reason: StopReason
    messages: list[Message]
    elapsed_seconds: float = 0.0
    thinking_seconds: float = 0.0
    usage: TokenUsage | None = None
    # 本次运行中模型请求的工具调用总数，包含失败和被 Hook 拒绝的请求。
    tool_call_count: int = 0
