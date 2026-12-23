"""BasaltHarness 主循环，负责调度上下文管理器、模型、工具和 Hook。"""

import time
from collections.abc import Sequence

from basalt_harness.context import ContextManager, ContextPreparer
from basalt_harness.events import (
    AgentEvent,
    EventHandler,
    ModelCallCompletedEvent,
    ModelCallStartedEvent,
    RunCompletedEvent,
    RunStartedEvent,
    StepStartedEvent,
    StopHookContinuedEvent,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)
from basalt_harness.hooks import HookRegistry, StopContext
from basalt_harness.memory.manager import MemoryManager
from basalt_harness.protocols import Model, Tool
from basalt_harness.skills import SkillLoader
from basalt_harness.tools.handler import ToolHandler
from basalt_harness.types import AgentResult, Message, StopReason, TokenUsage

DEFAULT_MAX_STEPS = 50
DEFAULT_SYSTEM_PROMPT = (
    "You are Basalt, a concise and reliable assistant. "
    "Use the available tools to inspect or modify files, run commands, or track work as needed.\n"
    "Reuse current information from the conversation and prior tool results. "
    "Answer directly once you have enough evidence and have completed the requested work.\n"
    "For code questions, read the relevant source directly when its location is known. "
    "Otherwise start with a targeted file or symbol search. "
    "Avoid routine pwd, ls and find sequences that collect overlapping information.\n"
    "Batch independent tool calls in one response. "
    "When a call depends on an earlier result, wait for that result before requesting it.\n"
    "Delegate broad or unfamiliar exploration to a `research` subagent and pass already-known "
    "findings in `context` so it does not re-fetch them. When file paths are already known and "
    "you plan to edit them directly, read them yourself or reuse the subagent's factual report "
    "instead of re-reading every file it already checked."
)


class BasaltAgent:
    """使用 `ContextManager` 构建每轮模型输入并调度工具的 Agent Loop。

    终止条件：当模型返回结果不再包含任何工具调用时触发 StopHook，允许停止则自然结束；
    同时提供 `max_steps` 上限作为不可绕过的防死循环安全护栏。
    """

    def __init__(
        self,
        model: Model,
        tools: Sequence[Tool] = (),
        *,
        tool_handler: ToolHandler | None = None,
        hooks: HookRegistry | None = None,
        skill_loader: SkillLoader | None = None,
        memory_manager: MemoryManager | None = None,
        event_handler: EventHandler | None = None,
        context_manager: ContextManager | None = None,
        compactor: ContextPreparer | None = None,
        system_prompt: str | None = DEFAULT_SYSTEM_PROMPT,
        messages: list[Message] | None = None,
        max_steps: int | None = DEFAULT_MAX_STEPS,
    ) -> None:
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive or None")
        if tool_handler is not None and tools:
            raise ValueError("Cannot specify both 'tools' and 'tool_handler'")
        if (
            tool_handler is not None
            and hooks is not None
            and tool_handler.hooks is not None
            and tool_handler.hooks is not hooks
        ):
            raise ValueError("Cannot specify hooks on both 'tool_handler' and 'BasaltAgent'")
        if context_manager is not None and messages is not None:
            raise ValueError("Cannot specify both 'messages' and 'context_manager'")
        if context_manager is not None and compactor is not None:
            raise ValueError("Cannot specify both 'compactor' and 'context_manager'")

        self.model = model
        self.max_steps = max_steps
        self.tool_handler = (
            tool_handler if tool_handler is not None else ToolHandler(tools, hooks=hooks)
        )
        self.hooks = hooks if hooks is not None else self.tool_handler.hooks
        self.skill_loader = skill_loader
        self.memory_manager = memory_manager
        self.event_handler = event_handler

        # 支持直接注入外部 ContextManager，或复用外部 messages / 按配置拼装初始系统提示词
        if context_manager is not None:
            self.context_manager = context_manager
        else:
            combined_prompt: str | None = None
            pinned: tuple[str, ...] = ()
            if messages is None:
                prompt_parts: list[str] = []
                if system_prompt:
                    prompt_parts.append(system_prompt)
                if skill_loader is not None:
                    skills_section = skill_loader.render_prompt_section()
                    if skills_section:
                        prompt_parts.append(skills_section)
                if memory_manager is not None:
                    memory_section = memory_manager.render_prompt_section()
                    if memory_section:
                        prompt_parts.append(memory_section)
                    pinned = memory_manager.pinned_constraints()
                if prompt_parts:
                    combined_prompt = "\n\n".join(prompt_parts)
            self.context_manager = ContextManager(
                system_prompt=combined_prompt,
                messages=messages,
                compactor=compactor,
                pinned_constraints=pinned,
            )

    @property
    def messages(self) -> list[Message]:
        """返回 ContextManager 持有的消息列表，启用压缩器时内容可能被原地更新。"""
        return self.context_manager.messages

    def run(self, prompt: str, *, on_event: EventHandler | None = None) -> AgentResult:
        """将用户输入追加到上下文账本，循环执行直至满足停止条件。"""
        active_handler = on_event if on_event is not None else self.event_handler

        def emit(event: AgentEvent) -> None:
            if active_handler is not None:
                active_handler(event)

        pending_user_snapshot: list[Message] | None = [
            dict(msg) for msg in self.context_manager.messages
        ]
        self.context_manager.add_user(prompt)
        try:
            emit(RunStartedEvent(prompt=prompt))

            run_start = time.perf_counter()
            thinking_seconds = 0.0
            total_usage: TokenUsage | None = None
            steps = 0
            tool_call_count = 0
            last_content = ""
            while True:
                if self.max_steps is not None and steps >= self.max_steps:
                    if self.hooks is not None:
                        self.hooks.run_stop(
                            StopContext(
                                content=last_content,
                                steps=steps,
                                stop_reason="max_steps",
                                messages=tuple(self.context_manager.messages),
                            )
                        )
                    result = AgentResult(
                        content=last_content,
                        steps=steps,
                        stop_reason="max_steps",
                        tool_call_count=tool_call_count,
                        messages=self.context_manager.messages,
                        elapsed_seconds=time.perf_counter() - run_start,
                        thinking_seconds=thinking_seconds,
                        usage=total_usage,
                    )
                    emit(RunCompletedEvent(result=result))
                    return result

                steps += 1
                emit(StepStartedEvent(step=steps, max_steps=self.max_steps))
                emit(ModelCallStartedEvent(step=steps))
                model_start = time.perf_counter()
                self.context_manager.prepare(model=self.model, current_user_prompt=prompt)
                model_messages = self.context_manager.build_messages()
                response = self.model.generate(model_messages, tools=self.tool_handler.schemas)
                tool_call_count += len(response.tool_calls)
                model_elapsed = (
                    response.elapsed_seconds
                    if response.elapsed_seconds is not None
                    else (time.perf_counter() - model_start)
                )
                thinking_seconds += model_elapsed
                self.context_manager.record_usage(response.usage)
                if response.usage is not None:
                    total_usage = (
                        response.usage if total_usage is None else total_usage.add(response.usage)
                    )
                emit(
                    ModelCallCompletedEvent(
                        step=steps,
                        response=response,
                        elapsed_seconds=model_elapsed,
                    )
                )
                self.context_manager.add_assistant(response)
                pending_user_snapshot = None
                last_content = response.content or ""

                # 终止条件：LLM 不再发起工具调用，并经由 StopHook 确认允许停止
                if not response.tool_calls:
                    final_stop_reason: StopReason = "completed"
                    if self.hooks is not None:
                        stop_decision = self.hooks.run_stop(
                            StopContext(
                                content=last_content,
                                steps=steps,
                                stop_reason="completed",
                                messages=tuple(self.context_manager.messages),
                            )
                        )
                        if not stop_decision.allow_stop:
                            if self.max_steps is not None and steps >= self.max_steps:
                                # 已达 max_steps 硬护栏：不再追加悬空 user 反馈，也不二次触发 run_stop(max_steps)
                                final_stop_reason = "max_steps"
                            else:
                                feedback = stop_decision.feedback or ""
                                emit(StopHookContinuedEvent(step=steps, feedback=feedback))
                                pending_user_snapshot = [
                                    dict(msg) for msg in self.context_manager.messages
                                ]
                                self.context_manager.add_user(feedback)
                                continue
                    result = AgentResult(
                        content=last_content,
                        steps=steps,
                        stop_reason=final_stop_reason,
                        tool_call_count=tool_call_count,
                        messages=self.context_manager.messages,
                        elapsed_seconds=time.perf_counter() - run_start,
                        thinking_seconds=thinking_seconds,
                        usage=total_usage,
                    )
                    emit(RunCompletedEvent(result=result))
                    return result

                # 工具循环必须事务安全：一旦中断，为所有未落账的 tool_call 补齐合成错误消息，
                # 防止留下孤立的 assistant(tool_calls) 永久毒化后续对话（HTTP 400）。
                completed_tool_calls = 0
                try:
                    for call in response.tool_calls:
                        emit(ToolCallStartedEvent(step=steps, call=call))
                        tool_start = time.perf_counter()
                        output, is_error = self.tool_handler.handle_with_status(
                            call, hooks=self.hooks
                        )
                        tool_elapsed = time.perf_counter() - tool_start
                        self.context_manager.add_tool(call.id, output)
                        completed_tool_calls += 1
                        emit(
                            ToolCallCompletedEvent(
                                step=steps,
                                call=call,
                                output=output,
                                elapsed_seconds=tool_elapsed,
                                is_error=is_error,
                            )
                        )
                except BaseException:
                    for remaining_call in response.tool_calls[completed_tool_calls:]:
                        self.context_manager.add_tool(
                            remaining_call.id,
                            "Error: tool execution interrupted.",
                        )
                    raise
        except BaseException:
            # 若刚写入的 user 消息尚未获得 assistant 回复便中断，回滚以避免堆积连续 user 消息
            if pending_user_snapshot is not None:
                self.context_manager.messages[:] = pending_user_snapshot
            raise
