"""工具注册与统一调用分发器。"""

from collections.abc import Sequence

from basalt_harness.hooks import HookRegistry, PostToolContext, PreToolContext
from basalt_harness.protocols import Tool
from basalt_harness.tools.bash import is_bash_nonzero_exit
from basalt_harness.types import ToolCall, ToolSchema


class ToolHandler:
    """集中管理已注册工具，负责 Schema 导出、Hook 调度与工具调用统一分发。"""

    def __init__(
        self,
        tools: Sequence[Tool] = (),
        *,
        hooks: HookRegistry | None = None,
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.hooks = hooks
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        """注册单个工具实例；拒绝空名称或重复名称。"""
        name = tool.schema.name.strip()
        if not name:
            raise ValueError("Tool name must be non-empty")
        if name in self._tools:
            raise ValueError(f"Duplicate tool name: {name}")
        self._tools[name] = tool

    def get(self, name: str) -> Tool | None:
        """按工具名查找已注册的工具实例。"""
        return self._tools.get(name)

    @property
    def names(self) -> tuple[str, ...]:
        """按注册顺序返回已注册的工具名称列表。"""
        return tuple(self._tools.keys())

    @property
    def schemas(self) -> tuple[ToolSchema, ...]:
        """按注册顺序返回所有工具的 Schema，用于提供给模型。"""
        return tuple(tool.schema for tool in self._tools.values())

    def handle(self, call: ToolCall, *, hooks: HookRegistry | None = None) -> str:
        """分发并执行单次工具调用，依次触发 PreToolHook 与 PostToolHook。"""
        output, _ = self.handle_with_status(call, hooks=hooks)
        return output

    def handle_with_status(
        self, call: ToolCall, *, hooks: HookRegistry | None = None
    ) -> tuple[str, bool]:
        """分发并执行单次工具调用，返回 `(规范化输出, 是否错误)`。"""
        active_hooks = hooks if hooks is not None else self.hooks
        is_error = False

        if call.parse_error is not None:
            output = f"Error: {call.parse_error}"
            is_error = True
        else:
            tool = self._tools.get(call.name)
            if tool is None:
                available = ", ".join(sorted(self._tools)) or "(none)"
                output = f"Error: unknown tool '{call.name}'. Available tools: {available}."
                is_error = True
            else:
                decision = (
                    active_hooks.run_pre_tool(PreToolContext(call=call))
                    if active_hooks is not None
                    else None
                )
                if decision is not None and not decision.allow:
                    reason = decision.reason or f"Tool '{call.name}' blocked by pre-tool hook."
                    output = f"Error: {reason}"
                    is_error = True
                else:
                    try:
                        output = tool.execute(call.arguments)
                    except Exception as exc:  # 捕获工具意外异常，避免单步失败直接中断主循环
                        output = f"Error executing tool '{call.name}': {exc}"
                        is_error = True
                    else:
                        is_error = output.startswith("Error:") or (
                            call.name == "bash" and is_bash_nonzero_exit(output)
                        )

        if active_hooks is not None:
            output = active_hooks.run_post_tool(
                PostToolContext(call=call, output=output, is_error=is_error)
            )
        return output, is_error
