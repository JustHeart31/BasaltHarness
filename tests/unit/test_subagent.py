"""同步 Subagent 委派机制（隔离上下文、独立待办、Hook 继承、防递归与过程留痕）离线测试。"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from basalt_harness import (
    BasaltAgent,
    HookRegistry,
    MarkdownMemoryStore,
    MemoryManager,
    ModelError,
    ModelResponse,
    OutputFormatPostToolHook,
    PermissionPreToolHook,
    RunSubagentTool,
    SubagentProfile,
    SubagentRunner,
    TodoItem,
    TodoStore,
    TokenUsage,
    ToolCall,
    cli,
    create_default_subagent_profiles,
    create_default_tool_handler,
)
from basalt_harness.display import summarize_tool_call
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import Message, ToolSchema


class _StubModel:
    """确定性离线 Fake 模型：按预设队列返回响应并记录调用参数。"""

    def __init__(self, responses: list[ModelResponse], *, name: str = "stub-model") -> None:
        self.model = name
        self._responses = list(responses)
        self.calls: list[list[Message]] = []
        self.tool_names: list[list[str]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        self.calls.append([dict(m) for m in messages])
        self.tool_names.append([t.name for t in tools])
        return self._responses.pop(0)


class _ErrorModel:
    """模拟模型接口故障的 Fake 模型。"""

    model = "broken-model"

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        raise ModelError("upstream timeout")


def test_default_profiles_validation_and_research_read_only_boundary(tmp_path: Path) -> None:
    """验证默认档位校验，且 research 子 Agent 严格只读（不含写文件、bash 与写记忆）。"""
    with pytest.raises(ValueError, match="non-empty"):
        SubagentProfile(name=" ", description="d", system_prompt="s")
    with pytest.raises(ValueError, match="positive"):
        SubagentProfile(name="p", description="d", system_prompt="s", max_steps=0)

    profiles = create_default_subagent_profiles()
    assert set(profiles) == {"research", "worker"}

    with pytest.raises(ValueError, match="at least 1"):
        SubagentRunner(model=_StubModel([]), max_depth=0)
    with pytest.raises(ValueError, match="non-negative"):
        SubagentRunner(model=_StubModel([]), current_depth=-1)
    with pytest.raises(ValueError, match="not be empty"):
        SubagentRunner(model=_StubModel([]), profiles={})
    with pytest.raises(ValueError, match="does not match"):
        SubagentRunner(model=_StubModel([]), profiles={"wrong": profiles["research"]})

    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    memory = MemoryManager(store=store)
    model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="w1",
                        name="write_file",
                        arguments={"path": "nope.txt", "content": "bad"},
                    ),
                    ToolCall(id="b1", name="bash", arguments={"command": "echo hi"}),
                    ToolCall(
                        id="m1",
                        name="memory_save",
                        arguments={"title": "t", "content": "c"},
                    ),
                )
            ),
            ModelResponse(content="Read-only verified."),
        ]
    )
    runner = SubagentRunner(model=model, workspace=tmp_path, memory_manager=memory)
    result = runner.run("Try forbidden writes", profile="research")

    assert result.content == "Read-only verified."
    exposed = set(model.tool_names[0])
    assert "read_file" in exposed
    assert {"memory_search", "memory_read", "memory_read_extension"} <= exposed
    assert "write_file" not in exposed
    assert "edit_file" not in exposed
    assert "bash" not in exposed
    assert "memory_save" not in exposed
    assert "memory_delete" not in exposed
    assert "todo_write" not in exposed
    assert "run_subagent" not in exposed
    assert not (tmp_path / "nope.txt").exists()


def test_subagent_strict_context_isolation_and_transcript_archiving(tmp_path: Path) -> None:
    """验证主循环仅接收子 Agent 最终摘要，不混入中间工具记录，且过程完整留痕。"""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    secret_detail = "RAW_INTERMEDIATE_TRACE_LINE_987654321"
    (workspace / "alpha.txt").write_text(f"alpha header\n{secret_detail}\n", encoding="utf-8")
    (workspace / "beta.txt").write_text("beta summary fact\n", encoding="utf-8")
    transcript_dir = workspace / ".transcripts"

    parent_model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="sub1",
                        name="run_subagent",
                        arguments={
                            "task": "Read alpha.txt and beta.txt and summarize facts.",
                            "profile": "research",
                            "context": "Focus on high-level facts only.",
                        },
                    ),
                )
            ),
            ModelResponse(content="Main answer based on subagent summary."),
        ],
        name="parent-model",
    )
    sub_model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="r1", name="read_file", arguments={"path": "alpha.txt"}),
                    ToolCall(id="r2", name="read_file", arguments={"path": "beta.txt"}),
                ),
                usage=TokenUsage(120, 20, 140),
            ),
            ModelResponse(
                content="Summary: alpha and beta are present.",
                usage=TokenUsage(180, 30, 210),
            ),
        ],
        name="sub-research-model",
    )
    profiles = create_default_subagent_profiles()
    profiles["research"] = SubagentProfile(
        name="research",
        description=profiles["research"].description,
        system_prompt=profiles["research"].system_prompt,
        allowed_tools=profiles["research"].allowed_tools,
        max_steps=profiles["research"].max_steps,
        enable_todo=False,
        read_only_memory=True,
        model=sub_model,
    )
    runner = SubagentRunner(
        model=parent_model,
        workspace=workspace,
        profiles=profiles,
        transcript_dir=transcript_dir,
    )
    # 构造阶段不提前创建留痕目录
    assert not transcript_dir.exists()

    parent_handler = create_default_tool_handler(workspace=workspace, subagent_runner=runner)
    parent_agent = BasaltAgent(model=parent_model, tool_handler=parent_handler)
    parent_result = parent_agent.run("Investigate the two files.")

    assert parent_result.content == "Main answer based on subagent summary."
    # 主上下文不得包含子 Agent 的原始文件内容或中间 read_file 记录
    joined_parent = "\n".join(str(m.get("content") or "") for m in parent_agent.messages)
    assert "Summary: alpha and beta are present." in joined_parent
    assert "subagent: research" in joined_parent
    assert secret_detail not in joined_parent
    assert "alpha header" not in joined_parent
    assert "beta summary fact" not in joined_parent

    # 独立模型确实被调用且未看到主对话内容
    assert len(sub_model.calls) == 2
    sub_prompt = str(sub_model.calls[0][-1]["content"])
    assert "Focus on high-level facts only." in sub_prompt
    assert "Investigate the two files." not in sub_prompt

    # 留痕 JSON 完整落盘
    files = list(transcript_dir.glob("subagent_research_*.json"))
    assert len(files) == 1
    payload = json.loads(files[0].read_text(encoding="utf-8"))
    assert payload["profile"] == "research"
    assert payload["stop_reason"] == "completed"
    assert payload["steps"] == 2
    assert payload["tool_call_count"] == 2
    assert payload["usage"] == {"prompt_tokens": 300, "completion_tokens": 50, "total_tokens": 350}
    assert payload["content"] == "Summary: alpha and beta are present."
    assert any(secret_detail in str(m.get("content") or "") for m in payload["messages"])


def test_worker_subagent_isolates_todos_and_inherits_safety_hooks(tmp_path: Path) -> None:
    """worker 子 Agent 应使用独立 TodoStore，且危险命令仍被父级安全 Hook 拦截。"""
    parent_todos = TodoStore()
    parent_todos.replace([TodoItem(id="p1", content="Parent task", status="in_progress")])
    hooks = HookRegistry(
        pre_tool=[PermissionPreToolHook()],
        post_tool=[OutputFormatPostToolHook()],
    )

    sub_model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="t1",
                        name="todo_write",
                        arguments={
                            "todos": [
                                {"id": "s1", "content": "Child task", "status": "in_progress"}
                            ]
                        },
                    ),
                    ToolCall(id="b1", name="bash", arguments={"command": "rm -rf /"}),
                )
            ),
            # 此时子 Todo 未完成，TodoStopHook 应要求续跑
            ModelResponse(content="Trying to stop early."),
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="t2",
                        name="todo_write",
                        arguments={
                            "todos": [{"id": "s1", "content": "Child task", "status": "completed"}]
                        },
                    ),
                )
            ),
            ModelResponse(content="Worker done."),
        ]
    )
    runner = SubagentRunner(
        model=sub_model,
        workspace=tmp_path,
        pre_tool_hooks=hooks.pre_tool_hooks,
        post_tool_hooks=hooks.post_tool_hooks,
    )
    result = runner.run("Run worker subtask", profile="worker")

    assert result.content == "Worker done."
    assert result.stop_reason == "completed"
    # 危险 bash 被继承的 PermissionPreToolHook 拦截
    assert any("blocked safety pattern" in str(m.get("content") or "") for m in result.messages)
    # 父级 TodoStore 未受子 Agent 影响
    assert [(item.id, item.status) for item in parent_todos.items] == [("p1", "in_progress")]


def test_subagent_recursion_guard_max_steps_truncation_and_tool_errors(tmp_path: Path) -> None:
    """验证防递归套娃、max_steps 优雅返回、超长截断、工具报错与 CLI --no-subagent。"""
    # 1. 深度超限直接抛错
    deep_runner = SubagentRunner(model=_StubModel([]), max_depth=1, current_depth=1)
    with pytest.raises(ValueError, match="recursion depth limit"):
        deep_runner.run("nested task")

    # 2. 即使通过 extra_tools 塞入 run_subagent，默认 max_depth=1 也必须剥离
    probe_model = _StubModel([ModelResponse(content="no recursion")])
    normal_runner = SubagentRunner(model=probe_model, workspace=tmp_path)
    extra_tool = RunSubagentTool(runner=normal_runner)
    guarded_runner = SubagentRunner(
        model=probe_model,
        workspace=tmp_path,
        extra_tools=[extra_tool],
        max_depth=1,
    )
    guarded_runner.run("check tools", profile="worker")
    assert "run_subagent" not in probe_model.tool_names[0]

    # 3. 达到 max_steps 时返回 partial result 而不是抛异常
    loop_model = _StubModel(
        [
            ModelResponse(
                content="Partial step 1",
                tool_calls=(ToolCall(id="r1", name="read_file", arguments={"path": "x.txt"}),),
            ),
            ModelResponse(
                content="Partial step 2",
                tool_calls=(ToolCall(id="r2", name="read_file", arguments={"path": "x.txt"}),),
            ),
        ]
    )
    step_runner = SubagentRunner(model=loop_model, workspace=tmp_path)
    tool = RunSubagentTool(runner=step_runner, max_output_chars=120)
    out = tool.execute({"task": "keep looping", "max_steps": 2})
    assert "status=max_steps" in out
    assert "reached max_steps=2" in out

    # 4. 超长输出截断
    long_runner = SubagentRunner(model=_StubModel([ModelResponse(content="A" * 500)]))
    long_tool = RunSubagentTool(runner=long_runner, max_output_chars=100)
    truncated = long_tool.execute({"task": "produce long text"})
    assert "[truncated " in truncated

    # 5. 参数校验与 ModelError 兜底
    assert "Error:" in long_tool.execute({"task": ""})
    assert "Error:" in long_tool.execute({"task": "ok", "max_steps": True})
    assert "Error:" in long_tool.execute({"task": "ok", "profile": "unknown"})
    err_tool = RunSubagentTool(runner=SubagentRunner(model=_ErrorModel()))
    assert "upstream timeout" in err_tool.execute({"task": "boom"})

    # 6. 终端工具摘要格式
    assert (
        summarize_tool_call(
            ToolCall(
                id="s1",
                name="run_subagent",
                arguments={"profile": "research", "task": "analyze memory"},
            )
        )
        == "Subagent(research: analyze memory)"
    )
    assert (
        summarize_tool_call(
            ToolCall(id="s2", name="run_subagent", arguments={"task": "quick check"})
        )
        == "Subagent(research: quick check)"
    )


def test_cli_registers_subagent_by_default_and_supports_no_subagent_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI 默认注册 run_subagent 工具，指定 --no-subagent 时移除。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "proj"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    default_model = _StubModel([ModelResponse(content="with subagent")])
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: default_model),
    )
    assert cli.main(["--cwd", str(workspace), "--quiet", "hello"]) == 0
    assert capsys.readouterr().out == "with subagent\n"
    assert "run_subagent" in default_model.tool_names[0]

    disabled_model = _StubModel([ModelResponse(content="without subagent")])
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: disabled_model),
    )
    assert cli.main(["--cwd", str(workspace), "--no-subagent", "--quiet", "hello"]) == 0
    assert capsys.readouterr().out == "without subagent\n"
    assert "run_subagent" not in disabled_model.tool_names[0]


def test_subagent_prompts_and_schema_encourage_scoped_delegation_and_reuse() -> None:
    """research 提示词与 run_subagent schema 应约束职责边界、引导目录探测并鼓励复用调研结果。"""
    profiles = create_default_subagent_profiles()
    research_prompt = profiles["research"].system_prompt
    assert "do not load unrelated skills or memories" in research_prompt
    assert "list_dir or search_files" in research_prompt
    assert profiles["research"].allowed_tools is not None
    assert {"read_file", "list_dir", "search_files"}.issubset(profiles["research"].allowed_tools)
    assert "write_file" not in profiles["research"].allowed_tools
    assert "bash" not in profiles["research"].allowed_tools

    runner = SubagentRunner(model=_StubModel([]), profiles=profiles)
    schema = RunSubagentTool(runner=runner).schema
    assert "reuse its factual report" in schema.description
    context_prop = schema.parameters["properties"]["context"]["description"]
    assert "already-known findings" in context_prop


def test_subagent_max_steps_empty_content_triggers_wrapup_and_fallback(tmp_path: Path) -> None:
    """触达 max_steps 且最后一步正文为空时，应执行无工具收尾摘要；模型异常时回退最近助手文本。"""
    # 1. 最后一步无正文 -> 触发第 3 次 tools=() 收尾总结调用，并累加 usage
    wrapup_model = _StubModel(
        [
            ModelResponse(
                content=None,
                tool_calls=(ToolCall(id="c1", name="list_dir", arguments={}),),
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            ),
            ModelResponse(
                content="Synthesized findings from step 1.",
                usage=TokenUsage(prompt_tokens=150, completion_tokens=40, total_tokens=190),
            ),
        ]
    )
    runner = SubagentRunner(
        model=wrapup_model,
        workspace=tmp_path,
        transcript_dir=tmp_path / ".transcripts",
    )
    res = runner.run("inspect workspace", profile="research", max_steps=1)
    assert res.stop_reason == "max_steps"
    assert res.content == "Synthesized findings from step 1."
    assert wrapup_model.tool_names[-1] == []
    assert res.usage == TokenUsage(prompt_tokens=250, completion_tokens=60, total_tokens=310)
    assert res.transcript_path is not None
    archived = json.loads(res.transcript_path.read_text(encoding="utf-8"))
    assert archived["content"] == "Synthesized findings from step 1."

    # 2. 收尾调用抛 ModelError 时，回退提取历史中最近一条非空 assistant 文本
    class _FailOnWrapupModel:
        def __init__(self) -> None:
            self._idx = 0

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            self._idx += 1
            if self._idx == 1:
                return ModelResponse(
                    content="Earlier partial clue in core.py",
                    tool_calls=(ToolCall(id="c1", name="list_dir", arguments={}),),
                )
            if self._idx == 2:
                return ModelResponse(
                    content=None,
                    tool_calls=(ToolCall(id="c2", name="list_dir", arguments={}),),
                )
            raise ModelError("wrapup timeout")

    fallback_runner = SubagentRunner(model=_FailOnWrapupModel(), workspace=tmp_path)
    fallback_res = fallback_runner.run("inspect", profile="research", max_steps=2)
    assert fallback_res.stop_reason == "max_steps"
    assert fallback_res.content == "Earlier partial clue in core.py"


def test_nested_subagent_auto_attaches_guarded_child_and_blocks_extra_bypass(
    tmp_path: Path,
) -> None:
    """P1-15: max_depth > 1 应自动注入深度递增的子 run_subagent，且禁止 extra_tools 绕过深度限制。"""
    nested_profile = SubagentProfile(
        name="planner",
        description="Planner allowed to delegate.",
        system_prompt="Plan and delegate.",
        allowed_tools=frozenset({"read_file", "run_subagent"}),
        max_steps=4,
    )
    # 深度 0 (第 1 层子 Agent) 调 run_subagent -> 深度 1 (第 2 层子 Agent) 不可再看到 run_subagent
    model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="sub_lvl2",
                        name="run_subagent",
                        arguments={"task": "level 2 task", "profile": "planner"},
                    ),
                )
            ),
            ModelResponse(content="level 2 done"),
            ModelResponse(content="level 1 done"),
        ]
    )
    # 故意传入一个深度 0 的未受限 RunSubagentTool 作为 extra_tools，验证不会被拿来绕过 max_depth
    unguarded_runner = SubagentRunner(
        model=_StubModel([]),
        workspace=tmp_path,
        profiles={"planner": nested_profile},
        max_depth=2,
        current_depth=0,
    )
    runner = SubagentRunner(
        model=model,
        workspace=tmp_path,
        profiles={"planner": nested_profile},
        extra_tools=[RunSubagentTool(runner=unguarded_runner)],
        max_depth=2,
        current_depth=0,
    )

    result = runner.run("level 1 task", profile="planner")
    assert result.content == "level 1 done"
    assert "run_subagent" in model.tool_names[0]
    assert "run_subagent" not in model.tool_names[1]


def test_subagent_max_steps_wrapup_triggers_with_narration_and_handles_transcript_oserror(
    tmp_path: Path,
) -> None:
    """P1-15: 最后一步带旁白文本+tool_calls 触达 max_steps 时应触发收尾摘要；写留痕 OSError 不丢失结果。"""
    # 1. 带旁白的 tool_calls 触达 max_steps -> 触发无工具收尾总结替换临时旁白
    model = _StubModel(
        [
            ModelResponse(
                content="Let me inspect files first...",
                tool_calls=(ToolCall(id="c1", name="list_dir", arguments={}),),
                usage=TokenUsage(50, 10, 60),
            ),
            ModelResponse(
                content="Final synthesized report from findings.",
                usage=TokenUsage(80, 20, 100),
            ),
        ]
    )
    # 将 transcript_dir 指向已存在的普通文件，强制 mkdir/write 触发 OSError
    blocked_dir = tmp_path / "not_a_dir"
    blocked_dir.write_text("file blocking dir creation", encoding="utf-8")

    runner = SubagentRunner(model=model, workspace=tmp_path, transcript_dir=blocked_dir)
    res = runner.run("inspect", profile="research", max_steps=1)
    assert res.stop_reason == "max_steps"
    assert res.content == "Final synthesized report from findings."
    assert model.tool_names[-1] == []
    assert res.usage == TokenUsage(130, 30, 160)
    assert res.transcript_path is None

    # 2. 收尾调用抛非 ModelError 的任意异常（如 RuntimeError）时，回退最近非空旁白文本
    class _CrashWrapupModel:
        def __init__(self) -> None:
            self._calls = 0

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            del messages, tools
            self._calls += 1
            if self._calls == 1:
                return ModelResponse(
                    content="Partial narration before crash",
                    tool_calls=(ToolCall(id="c1", name="list_dir", arguments={}),),
                )
            raise RuntimeError("unexpected wrapup failure")

    fallback_res = SubagentRunner(model=_CrashWrapupModel(), workspace=tmp_path).run(
        "inspect", profile="research", max_steps=1
    )
    assert fallback_res.stop_reason == "max_steps"
    assert fallback_res.content == "Partial narration before crash"
