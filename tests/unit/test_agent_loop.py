"""BasaltAgent 主循环的离线单元测试。"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from basalt_harness import (
    AgentEvent,
    BasaltAgent,
    BashTool,
    CompactionConfig,
    ContextCompactor,
    ContextManager,
    ContextStats,
    HookRegistry,
    ModelCallCompletedEvent,
    ModelCallStartedEvent,
    ModelError,
    ModelResponse,
    OutputFormatPostToolHook,
    PermissionPreToolHook,
    PostToolContext,
    RunCompletedEvent,
    RunStartedEvent,
    SkillLoader,
    StepStartedEvent,
    StopContext,
    StopDecision,
    StopHookContinuedEvent,
    TodoStopHook,
    TodoStore,
    TokenUsage,
    ToolCall,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
    ToolSchema,
    create_default_tool_handler,
    resolve_skill_slash_command,
)
from basalt_harness.types import Message


class FakeModel:
    """脚本化假模型：按预设序列返回响应，并记录每轮收到的 messages 与 tools 快照。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[Message], list[ToolSchema]]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        # 保存拷贝，避免后续追加消息影响历史快照断言
        snapshot = [dict(msg) for msg in messages]
        self.calls.append((snapshot, list(tools)))
        if not self._responses:
            raise AssertionError("FakeModel 预设响应已耗尽")
        return self._responses.pop(0)


def test_stops_immediately_when_no_tool_calls() -> None:
    """模型未返回工具调用时，应立即在 1 步后正常结束。"""
    model = FakeModel([ModelResponse(content="direct answer", tool_calls=())])
    agent = BasaltAgent(model=model, tools=[BashTool()])

    result = agent.run("hi")

    assert result.stop_reason == "completed"
    assert result.steps == 1
    assert result.tool_call_count == 0
    assert result.content == "direct answer"
    assert [msg["role"] for msg in agent.messages] == ["system", "user", "assistant"]
    assert len(model.calls) == 1
    assert [t.name for t in model.calls[0][1]] == ["bash"]


def test_tool_guidance_only_applies_to_default_prompt() -> None:
    """默认提示引导定向检索与批量请求，调用者自定义的提示保持原样。"""
    model = FakeModel([ModelResponse(content="ok"), ModelResponse(content="ok")])
    BasaltAgent(model=model).run("Explain the main loop")
    BasaltAgent(model=model, system_prompt="Custom rules").run("Explain the main loop")

    default = model.calls[0][0][0]["content"]
    assert "targeted file or symbol search" in default
    assert "Batch independent tool calls in one response" in default
    assert "reuse the subagent's factual report" in default
    assert model.calls[1][0][0] == {"role": "system", "content": "Custom rules"}


def test_executes_bash_tool_until_model_stops_calling_tools(tmp_path: Path) -> None:
    """模型调用 bash 后应将观察结果写入 messages，直到不再调用工具为止。"""
    model = FakeModel(
        [
            ModelResponse(
                content=None,
                tool_calls=(
                    ToolCall(
                        id="call_1",
                        name="bash",
                        arguments={"command": "echo basalt_ready"},
                        raw_arguments='{"command": "echo basalt_ready"}',
                    ),
                ),
            ),
            ModelResponse(content="Command printed basalt_ready.", tool_calls=()),
        ]
    )
    agent = BasaltAgent(model=model, tools=[BashTool(cwd=tmp_path)])

    result = agent.run("run echo")

    assert result.stop_reason == "completed"
    assert result.steps == 2
    assert result.content == "Command printed basalt_ready."
    assert [msg["role"] for msg in agent.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    tool_msg = agent.messages[3]
    assert tool_msg["tool_call_id"] == "call_1"
    assert "exit_code: 0" in tool_msg["content"]
    assert "basalt_ready" in tool_msg["content"]
    assert len(model.calls[1][0]) == 4


def test_preserves_global_messages_across_consecutive_runs() -> None:
    """连续调用 run() 时，应复用同一份全局 messages 保留多轮上下文。"""
    model = FakeModel(
        [
            ModelResponse(content="first reply"),
            ModelResponse(content="second reply"),
        ]
    )
    shared_messages: list[dict[str, Any]] = []
    agent = BasaltAgent(model=model, tools=[BashTool()], messages=shared_messages)

    first = agent.run("turn one")
    second = agent.run("turn two")

    assert first.content == "first reply"
    assert second.content == "second reply"
    assert len(shared_messages) == 4
    assert [msg["content"] for msg in model.calls[1][0]] == [
        "turn one",
        "first reply",
        "turn two",
    ]


def test_handles_multiple_tool_calls_in_one_turn() -> None:
    """单轮回复包含多个工具调用时，应按顺序执行并全部写入 tool 消息。"""
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "echo one"},
                        raw_arguments='{"command": "echo one"}',
                    ),
                    ToolCall(
                        id="c2",
                        name="bash",
                        arguments={"command": "echo two"},
                        raw_arguments='{"command": "echo two"}',
                    ),
                )
            ),
            ModelResponse(content="both done"),
        ]
    )
    agent = BasaltAgent(model=model, tools=[BashTool()], system_prompt=None)

    result = agent.run("run two commands")

    assert result.steps == 2
    assert result.tool_call_count == 2
    assert result.content == "both done"
    assert [msg["role"] for msg in agent.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    assert "one" in agent.messages[2]["content"]
    assert "two" in agent.messages[3]["content"]


def test_recovers_from_unknown_tool_and_parse_error() -> None:
    """遇到未知工具或参数 JSON 解析错误时，应将错误作为观察反馈给模型。"""
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="bad_json",
                        name="bash",
                        raw_arguments="{not valid",
                        parse_error="invalid JSON arguments: Expecting property name",
                    ),
                    ToolCall(
                        id="missing_tool",
                        name="read_file",
                        arguments={"path": "README.md"},
                        raw_arguments='{"path": "README.md"}',
                    ),
                )
            ),
            ModelResponse(content="recovered cleanly"),
        ]
    )
    agent = BasaltAgent(model=model, tools=[BashTool()], system_prompt=None)

    result = agent.run("try bad calls")

    assert result.stop_reason == "completed"
    assert result.tool_call_count == 2
    assert result.content == "recovered cleanly"
    assert "invalid JSON arguments" in agent.messages[2]["content"]
    assert "unknown tool 'read_file'" in agent.messages[3]["content"]


def test_enforces_max_steps_guardrail_and_validates_config() -> None:
    """应拦截非法初始化参数，并在达到 max_steps 时安全停机。"""
    looping_call = ModelResponse(
        content="still working",
        tool_calls=(
            ToolCall(
                id="c1",
                name="bash",
                arguments={"command": "echo loop"},
                raw_arguments='{"command": "echo loop"}',
            ),
        ),
    )
    model = FakeModel([looping_call, looping_call])
    agent = BasaltAgent(model=model, tools=[BashTool()], max_steps=2, system_prompt=None)

    result = agent.run("loop forever")

    assert result.stop_reason == "max_steps"
    assert result.steps == 2
    assert result.tool_call_count == 2
    assert result.content == "still working"
    assert BasaltAgent(model=model).max_steps == 50

    with pytest.raises(ValueError, match="max_steps"):
        BasaltAgent(model=model, max_steps=0)

    with pytest.raises(ValueError, match="Duplicate tool name"):
        BasaltAgent(model=model, tools=[BashTool(), BashTool()])


def test_default_tool_handler_file_workflow_in_agent_loop(tmp_path: Path) -> None:
    """通过 create_default_tool_handler 在主循环中完成 write -> edit -> read 闭环。"""
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c_write",
                        name="write_file",
                        arguments={"path": "notes/todo.txt", "content": "alpha\nbeta\n"},
                        raw_arguments='{"path": "notes/todo.txt", "content": "alpha\\nbeta\\n"}',
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c_edit",
                        name="edit_file",
                        arguments={
                            "path": "notes/todo.txt",
                            "old_text": "beta",
                            "new_text": "gamma",
                        },
                        raw_arguments='{"path": "notes/todo.txt", "old_text": "beta", "new_text": "gamma"}',
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c_read",
                        name="read_file",
                        arguments={"path": "notes/todo.txt"},
                        raw_arguments='{"path": "notes/todo.txt"}',
                    ),
                )
            ),
            ModelResponse(content="updated file verified"),
        ]
    )
    handler = create_default_tool_handler(workspace=tmp_path)
    agent = BasaltAgent(model=model, tool_handler=handler, system_prompt=None)

    result = agent.run("create, edit, and verify todo.txt")

    assert result.stop_reason == "completed"
    assert result.steps == 4
    assert result.content == "updated file verified"
    assert [t.name for t in model.calls[0][1]] == [
        "bash",
        "read_file",
        "list_dir",
        "search_files",
        "write_file",
        "edit_file",
        "todo_write",
    ]
    assert "2: gamma" in agent.messages[-2]["content"]
    assert (tmp_path / "notes/todo.txt").read_text(encoding="utf-8") == "alpha\ngamma\n"


def test_hooks_enforce_permissions_normalize_output_and_control_stop(tmp_path: Path) -> None:
    """PreHook 权限拦截、PostHook 格式清洗与 StopHook 打回续跑应协同工作。"""
    stop_attempts = 0

    def require_verification(ctx: StopContext) -> StopDecision:
        nonlocal stop_attempts
        stop_attempts += 1
        if stop_attempts == 1:
            return StopDecision.continue_with("Please confirm the safe command output.")
        return StopDecision.stop()

    hooks = HookRegistry(
        pre_tool=[PermissionPreToolHook(denied_tools=frozenset({"write_file"}))],
        post_tool=[OutputFormatPostToolHook()],
        stop=[require_verification],
    )
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c_denied",
                        name="write_file",
                        arguments={"path": "a.txt", "content": "x"},
                        raw_arguments='{"path": "a.txt", "content": "x"}',
                    ),
                )
            ),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c_ansi",
                        name="bash",
                        arguments={"command": r"printf '\033[32mgreen\033[0m\r\n'"},
                        raw_arguments=r'{"command": "printf \'\033[32mgreen\033[0m\r\n\'"}',
                    ),
                )
            ),
            ModelResponse(content="initial summary"),
            ModelResponse(content="verified final answer"),
        ]
    )
    handler = create_default_tool_handler(workspace=tmp_path, hooks=hooks)
    agent = BasaltAgent(model=model, tool_handler=handler, system_prompt=None)

    result = agent.run("test hooks")

    assert result.stop_reason == "completed"
    assert result.steps == 4
    assert result.tool_call_count == 2
    assert result.content == "verified final answer"
    assert not (tmp_path / "a.txt").exists()
    assert "Permission denied" in agent.messages[2]["content"]
    assert "\x1b" not in agent.messages[4]["content"]
    assert "\r\n" not in agent.messages[4]["content"]
    assert "green" in agent.messages[4]["content"]
    assert agent.messages[6] == {
        "role": "user",
        "content": "Please confirm the safe command output.",
    }
    assert stop_attempts == 2


def test_stop_hook_cannot_bypass_max_steps_guardrail() -> None:
    """P1-16: StopHook 即使始终要求继续，也不能绕过 max_steps，且不留悬空 user 消息或不二次触发。"""
    seen_stop_reasons: list[tuple[int, str]] = []

    def always_continue(ctx: StopContext) -> StopDecision:
        seen_stop_reasons.append((ctx.steps, ctx.stop_reason))
        return StopDecision.continue_with("keep going")

    hooks = HookRegistry(stop=[always_continue])
    model = FakeModel(
        [
            ModelResponse(content="step 1 done"),
            ModelResponse(content="step 2 done"),
        ]
    )
    events: list[AgentEvent] = []
    agent = BasaltAgent(
        model=model,
        hooks=hooks,
        max_steps=2,
        event_handler=events.append,
        system_prompt=None,
    )

    result = agent.run("try stopping")

    assert result.stop_reason == "max_steps"
    assert result.steps == 2
    assert result.content == "step 2 done"
    assert seen_stop_reasons == [(1, "completed"), (2, "completed")]
    # 历史末尾必须是 assistant 回复，不得残留悬空 user 反馈
    assert agent.messages[-1] == {"role": "assistant", "content": "step 2 done"}
    # 仅第 1 步允许续跑，第 2 步已达上限不得发射 StopHookContinuedEvent
    continue_events = [e for e in events if isinstance(e, StopHookContinuedEvent)]
    assert [e.step for e in continue_events] == [1]


def test_todo_write_and_todo_stop_hook_enforce_task_completion(tmp_path: Path) -> None:
    """TodoWriteTool 与 TodoStopHook 联动应在存在未完成任务时打回模型，直到全部完成。"""
    store = TodoStore()
    hooks = HookRegistry(stop=[TodoStopHook(store)])
    handler = create_default_tool_handler(workspace=tmp_path, hooks=hooks, todo_store=store)

    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="t1",
                        name="todo_write",
                        arguments={
                            "todos": [
                                {"id": "1", "content": "create file", "status": "completed"},
                                {"id": "2", "content": "verify output", "status": "in_progress"},
                            ]
                        },
                        raw_arguments=(
                            '{"todos": [{"id": "1", "content": "create file", "status": "completed"}, '
                            '{"id": "2", "content": "verify output", "status": "in_progress"}]}'
                        ),
                    ),
                )
            ),
            # 尝试提前结束，应被 TodoStopHook 打回
            ModelResponse(content="I am done early."),
            # 根据反馈将所有任务标为 completed
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="t2",
                        name="todo_write",
                        arguments={
                            "todos": [
                                {"id": "1", "content": "create file", "status": "completed"},
                                {"id": "2", "content": "verify output", "status": "completed"},
                            ]
                        },
                        raw_arguments=(
                            '{"todos": [{"id": "1", "content": "create file", "status": "completed"}, '
                            '{"id": "2", "content": "verify output", "status": "completed"}]}'
                        ),
                    ),
                )
            ),
            ModelResponse(content="All tasks completed."),
        ]
    )
    agent = BasaltAgent(model=model, tool_handler=handler, system_prompt=None)

    result = agent.run("finish two tasks")

    assert result.stop_reason == "completed"
    assert result.steps == 4
    assert result.content == "All tasks completed."
    assert store.is_all_completed()
    assert "Todos (1/2 completed):" in agent.messages[2]["content"]
    assert "unfinished todo items" in agent.messages[4]["content"]
    assert "2: verify output" in agent.messages[4]["content"]
    assert "Todos (2/2 completed):" in agent.messages[6]["content"]


def test_progressive_skill_loading_in_agent_loop(tmp_path: Path) -> None:
    """System Prompt 仅暴露技能元数据，模型按需通过 load_skill 读取工作区外技能正文。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    skills_dir = tmp_path / "external_skills"
    skills_dir.mkdir()
    skill_file = skills_dir / "release-check" / "SKILL.md"
    skill_file.parent.mkdir()
    skill_file.write_text(
        "---\n"
        "id: release-check\n"
        "description: 发布前检查清单\n"
        "---\n"
        "STEP_1: RUN_CHECK_SCRIPT\n"
        "STEP_2: VERIFY_CLEAN_DIFF\n",
        encoding="utf-8",
    )

    loader = SkillLoader(directories=[skills_dir])
    handler = create_default_tool_handler(workspace=workspace, skill_loader=loader)
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="s1",
                        name="load_skill",
                        arguments={"skill_id": "release-check"},
                        raw_arguments='{"skill_id": "release-check"}',
                    ),
                )
            ),
            ModelResponse(content="Followed STEP_1 and STEP_2."),
        ]
    )
    agent = BasaltAgent(model=model, tool_handler=handler, skill_loader=loader)

    result = agent.run("prepare release")

    assert result.stop_reason == "completed"
    assert result.steps == 2
    assert result.content == "Followed STEP_1 and STEP_2."

    # 第一轮传给模型的 system 消息只含元数据索引，不包含正文细节
    first_system_msg = model.calls[0][0][0]["content"]
    assert "release-check" in first_system_msg
    assert "发布前检查清单" in first_system_msg
    assert str(skill_file.resolve()) in first_system_msg
    assert "STEP_1: RUN_CHECK_SCRIPT" not in first_system_msg
    assert "load_skill" in [t.name for t in model.calls[0][1]]

    # 调 load_skill 后，第二轮历史中已包含完整技能正文
    assert "STEP_1: RUN_CHECK_SCRIPT" in agent.messages[3]["content"]
    assert "STEP_2: VERIFY_CLEAN_DIFF" in agent.messages[3]["content"]


def test_slash_skill_command_expands_into_single_turn_agent_run(tmp_path: Path) -> None:
    """/skills 不消耗模型调用，/<skill_id> 直接展开正文并在 1 步内送达模型。"""
    skills_dir = tmp_path / "skills"
    skills_dir.mkdir()
    (skills_dir / "lint-check.md").write_text(
        "---\nid: lint-check\ndescription: 检查代码风格\n---\nRUN_RUFF_AND_MYPY\n",
        encoding="utf-8",
    )
    loader = SkillLoader(directories=[skills_dir])
    model = FakeModel([ModelResponse(content="Checked with RUN_RUFF_AND_MYPY.")])
    agent = BasaltAgent(model=model, skill_loader=loader)

    # /skills 仅本地响应，不调用模型
    list_res = resolve_skill_slash_command("/skills", loader)
    assert list_res.action == "local_reply"
    assert model.calls == []

    # /<skill_id> 直接展开正文送入模型，无需再多跑一轮 load_skill 工具调用
    run_res = resolve_skill_slash_command("/lint-check check src/", loader)
    assert run_res.action == "run_prompt"
    result = agent.run(run_res.text)

    assert result.steps == 1
    assert result.stop_reason == "completed"
    assert "RUN_RUFF_AND_MYPY" in model.calls[0][0][-1]["content"]
    assert "check src/" in model.calls[0][0][-1]["content"]


def test_emits_structured_events_and_aggregates_metrics(tmp_path: Path) -> None:
    """主循环应按确定顺序发射运行事件，并累加思考耗时与 TokenUsage。"""
    stop_calls = 0

    def nudge_once(ctx: StopContext) -> StopDecision:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            return StopDecision.continue_with("Double-check output.")
        return StopDecision.stop()

    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "echo ok"},
                        raw_arguments='{"command": "echo ok"}',
                    ),
                ),
                usage=TokenUsage(100, 20, 120),
                elapsed_seconds=1.5,
            ),
            ModelResponse(
                content="draft",
                usage=TokenUsage(80, 10, 90),
                elapsed_seconds=0.5,
            ),
            ModelResponse(
                content="verified",
                usage=TokenUsage(90, 15, 105),
                elapsed_seconds=0.25,
            ),
        ]
    )
    hooks = HookRegistry(stop=[nudge_once])
    events: list[AgentEvent] = []
    agent = BasaltAgent(
        model=model,
        tools=[BashTool(cwd=tmp_path)],
        hooks=hooks,
        system_prompt=None,
    )

    result = agent.run("check events", on_event=events.append)

    assert result.stop_reason == "completed"
    assert result.steps == 3
    assert result.tool_call_count == 1
    assert result.thinking_seconds == pytest.approx(2.25)
    assert result.elapsed_seconds >= 0.0
    assert result.usage == TokenUsage(270, 45, 315)
    assert [type(e) for e in events] == [
        RunStartedEvent,
        StepStartedEvent,
        ModelCallStartedEvent,
        ModelCallCompletedEvent,
        ToolCallStartedEvent,
        ToolCallCompletedEvent,
        StepStartedEvent,
        ModelCallStartedEvent,
        ModelCallCompletedEvent,
        StopHookContinuedEvent,
        StepStartedEvent,
        ModelCallStartedEvent,
        ModelCallCompletedEvent,
        RunCompletedEvent,
    ]
    tool_done = events[5]
    assert isinstance(tool_done, ToolCallCompletedEvent)
    assert not tool_done.is_error


def test_emits_run_completed_event_on_max_steps() -> None:
    """触发 max_steps 停机时仍应发射 RunCompletedEvent 并记录累计统计。"""
    looping_call = ModelResponse(
        content="partial",
        tool_calls=(
            ToolCall(
                id="c1",
                name="bash",
                arguments={"command": "echo hi"},
                raw_arguments='{"command": "echo hi"}',
            ),
        ),
        usage=TokenUsage(10, 5, 15),
        elapsed_seconds=0.4,
    )
    model = FakeModel([looping_call])
    events: list[AgentEvent] = []
    agent = BasaltAgent(
        model=model,
        tools=[BashTool()],
        max_steps=1,
        event_handler=events.append,
        system_prompt=None,
    )

    result = agent.run("hit limit")

    assert result.stop_reason == "max_steps"
    assert result.thinking_seconds == pytest.approx(0.4)
    assert result.usage == TokenUsage(10, 5, 15)
    assert isinstance(events[-1], RunCompletedEvent)
    assert events[-1].result == result


def test_agent_uses_context_manager_pipeline_and_records_usage() -> None:
    """BasaltAgent 应将加工后的消息视图传给模型，同时保留原始历史并同步 usage。"""

    def inject_runtime_note(messages: list[Message], stats: ContextStats) -> list[Message]:
        return [*messages, {"role": "system", "content": f"budget_ratio={stats.usage_ratio}"}]

    ctx = ContextManager(
        system_prompt="base sys",
        transforms=[inject_runtime_note],
        token_budget=100,
    )
    model = FakeModel(
        [
            ModelResponse(
                content="checked",
                usage=TokenUsage(prompt_tokens=42, completion_tokens=8, total_tokens=50),
            )
        ]
    )
    agent = BasaltAgent(model=model, context_manager=ctx)

    result = agent.run("hello")

    assert result.content == "checked"
    # 模型收到了经由 transform 加工后的尾部系统提示
    assert model.calls[0][0][-1]["content"].startswith("budget_ratio=")
    # 原始历史账本未被 transform 污染
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant"]
    assert ctx.stats().last_prompt_tokens == 42
    assert ctx.stats().usage_ratio == pytest.approx(0.42)

    with pytest.raises(ValueError, match="Cannot specify both 'messages' and 'context_manager'"):
        BasaltAgent(model=model, messages=[], context_manager=ctx)


def test_agent_loop_with_compactor_offloads_large_tool_output_and_reads_back(
    tmp_path: Path,
) -> None:
    """挂载 ContextCompactor 后，主循环应自动转存超长工具输出并支持模型读回完整内容。"""
    large_file = tmp_path / "big.txt"
    secret_tail = "TAIL_MARKER_999"
    large_content = ("A" * 35_000) + "\n" + secret_tail
    large_file.write_text(large_content, encoding="utf-8")

    compactor = ContextCompactor(
        CompactionConfig(
            transcript_dir=tmp_path / ".transcripts",
            tool_result_max_chars=30_000,
            tool_result_offload_min_chars=25_000,
            tool_result_preview_chars=200,
        )
    )

    class _HugeReadTool:
        @property
        def schema(self) -> ToolSchema:
            return ToolSchema(
                name="huge_read",
                description="Return huge file text.",
                parameters={"type": "object"},
            )

        def execute(self, arguments: dict[str, Any]) -> str:
            return large_file.read_text(encoding="utf-8")

    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="huge_read", arguments={}),),
            ),
            ModelResponse(content="Saw offloaded preview."),
        ]
    )
    agent = BasaltAgent(
        model=model,
        tools=[_HugeReadTool()],
        compactor=compactor,
        system_prompt=None,
    )

    result = agent.run("inspect big file")

    assert result.content == "Saw offloaded preview."
    # 第二轮模型收到的工具结果已被 Step1 替换为路径 + 预览
    second_turn_tool_msg = model.calls[1][0][2]["content"]
    assert "[Tool result offloaded to " in second_turn_tool_msg
    assert secret_tail not in second_turn_tool_msg
    # 完整原文已在 .transcripts/ 落盘可回溯
    saved_files = list((tmp_path / ".transcripts").glob("tool_result_*.txt"))
    assert len(saved_files) == 1
    assert saved_files[0].read_text(encoding="utf-8") == large_content

    with pytest.raises(ValueError, match="Cannot specify both 'compactor' and 'context_manager'"):
        BasaltAgent(
            model=model,
            context_manager=ContextManager(),
            compactor=compactor,
        )


def test_agent_loop_preserves_pinned_constraints_through_history_compaction(
    tmp_path: Path,
) -> None:
    """BasaltAgent 触发 Step 4 摘要压缩后，模型收到的上下文仍应硬保留 P0 置顶约束。"""
    compactor = ContextCompactor(
        CompactionConfig(
            transcript_dir=tmp_path / ".transcripts",
            context_char_limit=220,
        )
    )
    ctx = ContextManager(
        system_prompt="base sys",
        compactor=compactor,
        pinned_constraints=("NEVER_EDIT_PUBLIC_SIGNATURE",),
    )
    ctx.add_user("earlier rule: keep offline tests")
    ctx.add_message({"role": "assistant", "content": "historical work " + ("X" * 240)})

    model = FakeModel(
        [
            # 第 1 次调用由 Step 4 摘要生成消耗（摘要故意不含约束）
            ModelResponse(content="- Completed initial analysis."),
            # 第 2 次调用为实际主循环回答
            ModelResponse(content="Done following constraints."),
        ]
    )
    agent = BasaltAgent(model=model, context_manager=ctx)

    result = agent.run("finish refactor")

    assert result.content == "Done following constraints."
    assert len(model.calls) == 2
    final_turn_messages = model.calls[1][0]
    assert final_turn_messages[0] == {"role": "system", "content": "base sys"}
    compacted_msg = final_turn_messages[1]["content"]
    assert "NEVER_EDIT_PUBLIC_SIGNATURE" in compacted_msg
    assert "earlier rule: keep offline tests" in compacted_msg
    assert "## Current User Request\nfinish refactor" in compacted_msg


def test_run_rolls_back_dangling_user_message_on_model_failure_and_interrupt() -> None:
    """首步 model.generate() 抛出 ModelError 或 KeyboardInterrupt 时应回滚悬空 user 消息。"""
    outcomes: list[ModelResponse | BaseException] = [
        ModelError("temporary network failure"),
        ModelResponse(content="first reply"),
        KeyboardInterrupt(),
        ModelResponse(content="second reply"),
    ]

    class _FlakyModel:
        def __init__(self) -> None:
            self.calls: list[list[Message]] = []

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            del tools
            self.calls.append([dict(msg) for msg in messages])
            outcome = outcomes.pop(0)
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    shared_messages: list[Message] = [{"role": "system", "content": "sys"}]
    model = _FlakyModel()
    agent = BasaltAgent(model=model, messages=shared_messages)

    with pytest.raises(ModelError, match="temporary network failure"):
        agent.run("turn 1")
    # 共享列表对象保持原地回滚，不留悬空 user
    assert agent.messages is shared_messages
    assert [m["role"] for m in shared_messages] == ["system"]

    res1 = agent.run("turn 1")
    assert res1.content == "first reply"
    assert [m["role"] for m in shared_messages] == ["system", "user", "assistant"]

    with pytest.raises(KeyboardInterrupt):
        agent.run("turn 2")
    assert [m["role"] for m in shared_messages] == ["system", "user", "assistant"]

    res2 = agent.run("turn 2")
    assert res2.content == "second reply"
    assert [m["role"] for m in shared_messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [m["role"] for m in model.calls[-1]] == ["system", "user", "assistant", "user"]


def test_run_synthesizes_tool_errors_when_interrupted_mid_tool_loop() -> None:
    """工具循环中途遭遇 KeyboardInterrupt 时，应为所有未完成 tool_call 补齐错误消息。"""

    class _InterruptingTool:
        @property
        def schema(self) -> ToolSchema:
            return ToolSchema(
                name="demo",
                description="demo tool",
                parameters={"type": "object", "properties": {"step": {"type": "string"}}},
            )

        def execute(self, arguments: dict[str, Any]) -> str:
            if arguments.get("step") == "second":
                raise KeyboardInterrupt()
            return f"ok:{arguments.get('step')}"

    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="demo",
                        arguments={"step": "first"},
                        raw_arguments='{"step": "first"}',
                    ),
                    ToolCall(
                        id="c2",
                        name="demo",
                        arguments={"step": "second"},
                        raw_arguments='{"step": "second"}',
                    ),
                    ToolCall(
                        id="c3",
                        name="demo",
                        arguments={"step": "third"},
                        raw_arguments='{"step": "third"}',
                    ),
                )
            ),
            ModelResponse(content="recovered after interrupt"),
        ]
    )
    agent = BasaltAgent(model=model, tools=[_InterruptingTool()], system_prompt=None)

    with pytest.raises(KeyboardInterrupt):
        agent.run("run three tools")

    assert [m["role"] for m in agent.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
    ]
    assert agent.messages[2] == {"role": "tool", "tool_call_id": "c1", "content": "ok:first"}
    assert agent.messages[3] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": "Error: tool execution interrupted.",
    }
    assert agent.messages[4] == {
        "role": "tool",
        "tool_call_id": "c3",
        "content": "Error: tool execution interrupted.",
    }

    # 后续会话轮次仍可正常继续，不存在孤立 assistant(tool_calls)
    follow_up = agent.run("continue")
    assert follow_up.content == "recovered after interrupt"
    assert [m["role"] for m in model.calls[1][0]] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "user",
    ]


def test_run_isolates_post_tool_hook_exception_without_orphaning_tool_calls() -> None:
    """PostToolHook 抛出异常时应被隔离并附带错误提示，不中断工具循环也不遗留孤立 tool_calls。"""

    class _OkTool:
        @property
        def schema(self) -> ToolSchema:
            return ToolSchema(name="ok", description="ok", parameters={"type": "object"})

        def execute(self, arguments: dict[str, Any]) -> str:
            del arguments
            return "ok"

    def crashing_post_hook(ctx: PostToolContext) -> None:
        del ctx
        raise RuntimeError("post hook boom")

    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="c1", name="ok", arguments={}, raw_arguments="{}"),
                    ToolCall(id="c2", name="ok", arguments={}, raw_arguments="{}"),
                )
            ),
            ModelResponse(content="completed after hook error"),
        ]
    )
    agent = BasaltAgent(
        model=model,
        tools=[_OkTool()],
        hooks=HookRegistry(post_tool=[crashing_post_hook]),
        system_prompt=None,
    )

    result = agent.run("trigger post hook error")

    assert result.stop_reason == "completed"
    assert result.content == "completed after hook error"
    assert [m["role"] for m in agent.messages] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    assert agent.messages[2]["tool_call_id"] == "c1"
    assert "ok" in agent.messages[2]["content"]
    assert "[post-tool hook error: post hook boom]" in agent.messages[2]["content"]
    assert agent.messages[3]["tool_call_id"] == "c2"
    assert "[post-tool hook error: post hook boom]" in agent.messages[3]["content"]


def test_run_synthesizes_tool_errors_when_tool_loop_raises_unexpected_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当工具循环中出现逃逸异常时，必须为当前及剩余 tool_call 补齐错误消息。"""
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="c1", name="bash", arguments={}, raw_arguments="{}"),
                    ToolCall(id="c2", name="bash", arguments={}, raw_arguments="{}"),
                )
            )
        ]
    )
    agent = BasaltAgent(model=model, tools=[BashTool()], system_prompt=None)

    def crashing_handle(*args: Any, **kwargs: Any) -> tuple[str, bool]:
        del args, kwargs
        raise RuntimeError("handler boom")

    monkeypatch.setattr(agent.tool_handler, "handle_with_status", crashing_handle)

    with pytest.raises(RuntimeError, match="handler boom"):
        agent.run("trigger unexpected tool loop crash")

    assert [m["role"] for m in agent.messages] == ["user", "assistant", "tool", "tool"]
    assert agent.messages[2] == {
        "role": "tool",
        "tool_call_id": "c1",
        "content": "Error: tool execution interrupted.",
    }
    assert agent.messages[3] == {
        "role": "tool",
        "tool_call_id": "c2",
        "content": "Error: tool execution interrupted.",
    }


def test_malformed_tool_call_replays_valid_json_arguments_in_history() -> None:
    """畸形 JSON 参数工具调用写入历史时应序列化为合法 JSON，避免下一轮触发 HTTP 400。"""
    model = FakeModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="bad_1",
                        name="bash",
                        raw_arguments='{"command": "echo hi"',
                        parse_error="invalid JSON arguments: Expecting ',' delimiter",
                    ),
                )
            ),
            ModelResponse(content="fixed"),
        ]
    )
    agent = BasaltAgent(model=model, tools=[BashTool()], system_prompt=None)

    result = agent.run("run command")

    assert result.content == "fixed"
    replayed_assistant = model.calls[1][0][1]
    replayed_args = replayed_assistant["tool_calls"][0]["function"]["arguments"]
    assert json.loads(replayed_args) == {"_invalid_arguments": '{"command": "echo hi"'}
    assert "invalid JSON arguments" in model.calls[1][0][2]["content"]


def test_todo_stop_hook_max_bounces_terminates_when_max_steps_is_none() -> None:
    """P1-16: max_steps=None 时，TodoStopHook.max_bounces 应防止未完成待办导致死循环。"""
    from basalt_harness import TodoItem

    store = TodoStore()
    store.replace([TodoItem(id="1", content="never finished", status="pending")])
    hooks = HookRegistry(stop=[TodoStopHook(store, max_bounces=2)])
    model = FakeModel(
        [
            ModelResponse(content="attempt 1"),
            ModelResponse(content="attempt 2"),
            ModelResponse(content="attempt 3"),
        ]
    )
    agent = BasaltAgent(model=model, hooks=hooks, max_steps=None, system_prompt=None)

    result = agent.run("do task")

    assert result.stop_reason == "completed"
    assert result.steps == 3
    assert result.content == "attempt 3"
    assert agent.messages[-1] == {"role": "assistant", "content": "attempt 3"}
