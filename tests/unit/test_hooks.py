"""HookRegistry、PermissionPreToolHook、OutputFormatPostToolHook 与 StopHook 离线单测。"""

from typing import Any

import pytest

from basalt_harness import (
    BasaltAgent,
    HookRegistry,
    ModelResponse,
    OutputFormatPostToolHook,
    PermissionPreToolHook,
    PostToolContext,
    PostToolDecision,
    PreToolContext,
    PreToolDecision,
    StopContext,
    StopDecision,
    ToolCall,
    ToolHandler,
    ToolSchema,
)
from basalt_harness.types import Message


class _EchoTool:
    """用于 Hook 测试的简单回显工具。"""

    def __init__(self, name: str = "echo", response: str = "") -> None:
        self._name = name
        self._response = response
        self.calls: list[dict[str, Any]] = []

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(name=self._name, description="Echo tool", parameters={"type": "object"})

    def execute(self, arguments: dict[str, Any]) -> str:
        self.calls.append(arguments)
        return self._response or f"ok:{arguments.get('text', '')}"


class _DummyModel:
    """极简桩模型，用于校验构造函数冲突检查。"""

    def generate(self, messages: Any, tools: Any = ()) -> ModelResponse:
        return ModelResponse(content="ok")


def test_hook_registry_pre_tool_order_short_circuit_and_fail_closed() -> None:
    """PreToolHook 应按顺序执行并在拒绝时短路，异常时采用 fail-closed 拦截。"""
    trace: list[str] = []

    def first_allow(ctx: PreToolContext) -> PreToolDecision:
        trace.append(f"first:{ctx.call.name}")
        return PreToolDecision.permit()

    def second_deny(ctx: PreToolContext) -> PreToolDecision:
        trace.append("second_deny")
        return PreToolDecision.deny("blocked by second")

    def third_unreachable(ctx: PreToolContext) -> PreToolDecision:
        trace.append("third_unreachable")
        return PreToolDecision.permit()

    registry = HookRegistry(pre_tool=[first_allow, second_deny, third_unreachable])
    decision = registry.run_pre_tool(PreToolContext(call=ToolCall(id="1", name="echo")))

    assert not decision.allow
    assert decision.reason == "blocked by second"
    assert trace == ["first:echo", "second_deny"]

    def crashing_hook(ctx: PreToolContext) -> PreToolDecision:
        raise RuntimeError("checker exploded")

    crash_registry = HookRegistry()
    crash_registry.add_pre_tool(crashing_hook)
    crash_decision = crash_registry.run_pre_tool(PreToolContext(call=ToolCall(id="2", name="echo")))
    assert not crash_decision.allow
    assert crash_decision.reason is not None
    assert "checker exploded" in crash_decision.reason


def test_hook_registry_post_tool_chaining_and_stop_hook_behavior() -> None:
    """PostToolHook 应支持链式改写；StopHook 在 max_steps 下只通知不阻止停机。"""

    def append_a(ctx: PostToolContext) -> PostToolDecision:
        return PostToolDecision(output=f"{ctx.output}|A")

    def skip_none(ctx: PostToolContext) -> None:
        return None

    def append_b(ctx: PostToolContext) -> PostToolDecision:
        return PostToolDecision(output=f"{ctx.output}|B(err={ctx.is_error})")

    registry = HookRegistry()
    registry.add_post_tool(append_a)
    registry.add_post_tool(skip_none)
    registry.add_post_tool(append_b)

    final_output = registry.run_post_tool(
        PostToolContext(call=ToolCall(id="1", name="echo"), output="raw", is_error=False)
    )
    assert final_output == "raw|A|B(err=False)"

    seen_reasons: list[str] = []

    def blank_reject_stop(ctx: StopContext) -> StopDecision:
        seen_reasons.append(ctx.stop_reason)
        return StopDecision.continue_with("   ")

    registry.add_stop(blank_reject_stop)
    msgs: tuple[Message, ...] = ({"role": "user", "content": "hi"},)

    completed_decision = registry.run_stop(
        StopContext(content="done", steps=1, stop_reason="completed", messages=msgs)
    )
    assert not completed_decision.allow_stop
    assert completed_decision.feedback is not None
    assert "continue" in completed_decision.feedback

    max_steps_decision = registry.run_stop(
        StopContext(content="partial", steps=5, stop_reason="max_steps", messages=msgs)
    )
    assert max_steps_decision.allow_stop
    assert seen_reasons == ["completed", "max_steps"]


def test_permission_pre_tool_hook_rules_and_confirmation() -> None:
    """PermissionPreToolHook 应正确检查黑名单、白名单、高危 bash 与人工确认。"""
    confirm_calls: list[str] = []

    def confirm_read(call: ToolCall) -> bool:
        if call.arguments.get("path") == "secret.txt":
            return False
        confirm_calls.append(call.name)
        return True

    hook = PermissionPreToolHook(
        allowed_tools=frozenset({"bash", "read_file", "write_file"}),
        denied_tools=frozenset({"write_file"}),
        require_confirmation_tools=frozenset({"read_file"}),
        confirm_callback=confirm_read,
    )

    # 黑名单优先拦截
    denied_res = hook(PreToolContext(call=ToolCall(id="1", name="write_file")))
    assert not denied_res.allow
    assert denied_res.reason is not None
    assert "disabled" in denied_res.reason

    # 不在白名单拦截
    not_allowed_res = hook(PreToolContext(call=ToolCall(id="2", name="edit_file")))
    assert not not_allowed_res.allow
    assert not_allowed_res.reason is not None
    assert "not allowed" in not_allowed_res.reason

    # 高危 bash 命令拦截，普通命令放行
    danger_res = hook(
        PreToolContext(call=ToolCall(id="3", name="bash", arguments={"command": "rm -rf /"}))
    )
    assert not danger_res.allow
    assert danger_res.reason is not None
    assert "blocked safety pattern" in danger_res.reason

    safe_bash_res = hook(
        PreToolContext(call=ToolCall(id="4", name="bash", arguments={"command": "ls -la"}))
    )
    assert safe_bash_res.allow

    # 确认回调放行与拒绝
    read_ok = hook(
        PreToolContext(call=ToolCall(id="5", name="read_file", arguments={"path": "notes.txt"}))
    )
    assert read_ok.allow
    read_reject = hook(
        PreToolContext(call=ToolCall(id="6", name="read_file", arguments={"path": "secret.txt"}))
    )
    assert not read_reject.allow
    assert confirm_calls == ["read_file"]

    # 未配置确认回调时 fail-closed 拒绝
    no_cb_hook = PermissionPreToolHook(require_confirmation_tools=frozenset({"bash"}))
    no_cb_res = no_cb_hook(
        PreToolContext(call=ToolCall(id="7", name="bash", arguments={"command": "echo hi"}))
    )
    assert not no_cb_res.allow
    assert no_cb_res.reason is not None
    assert "no confirm_callback" in no_cb_res.reason


def test_output_format_post_tool_hook_normalization() -> None:
    """OutputFormatPostToolHook 应清洗 ANSI、统一换行、兜底空输出、前缀并截断。"""
    hook = OutputFormatPostToolHook(max_chars=50, prefix_tool_name=True)

    # 清理 ANSI 与 \r\n 并添加工具名前缀
    res = hook(
        PostToolContext(
            call=ToolCall(id="1", name="bash"),
            output="\x1b[31merror\x1b[0m\r\nline2",
        )
    )
    assert res is not None
    assert res.output == "[tool:bash]\nerror\nline2"

    # 空白输出兜底
    empty_res = hook(PostToolContext(call=ToolCall(id="2", name="bash"), output="   \r\n  "))
    assert empty_res is not None
    assert empty_res.output == "[tool:bash]\n(no output)"

    # 无需改动时返回 None
    plain_hook = OutputFormatPostToolHook()
    assert plain_hook(PostToolContext(call=ToolCall(id="3", name="echo"), output="clean")) is None

    # 超长截断
    long_res = plain_hook(PostToolContext(call=ToolCall(id="4", name="echo"), output="x" * 13_000))
    assert long_res is not None
    assert long_res.output is not None
    assert "truncated" in long_res.output

    with pytest.raises(ValueError, match="max_chars"):
        OutputFormatPostToolHook(max_chars=0)


def test_tool_handler_skips_execution_on_pre_hook_deny_and_checks_agent_conflict() -> None:
    """PreHook 拦截时不得执行底层工具；Agent 不允许在 handler 与自身同时传入不同 hooks。"""
    tool = _EchoTool()
    hooks_a = HookRegistry(pre_tool=[PermissionPreToolHook(denied_tools=frozenset({"echo"}))])
    hooks_b = HookRegistry()
    handler = ToolHandler([tool], hooks=hooks_a)

    out = handler.handle(ToolCall(id="1", name="echo", arguments={"text": "hi"}))
    assert "Error: Permission denied" in out
    assert tool.calls == []

    with pytest.raises(ValueError, match="Cannot specify hooks on both"):
        BasaltAgent(model=_DummyModel(), tool_handler=handler, hooks=hooks_b)


def test_permission_pre_tool_hook_blocks_normalized_destructive_bash_variants() -> None:
    """验证 P0-7：词法与参数归一化高危 Bash 拦截覆盖常见绕过变体且不误杀正常命令。"""
    hook = PermissionPreToolHook()

    destructive_commands = (
        "rm -r -f /",
        "rm -f -r /",
        "rm --recursive --force /",
        "rm -rf /*",
        'rm -rf "/"',
        "rm -rf '/*'",
        "rm -rf -- /",
        "rm -rf ///",
        "sudo rm -r -f /",
        "FOO=1 env -i /bin/rm --recursive --force /",
        "dd of=/dev/sda if=/dev/zero",
        "dd of=/dev/nvme0n1 bs=4M",
        "poweroff",
        "halt",
        "init 0",
        "telinit 6",
        "systemctl poweroff",
        "systemctl --force reboot",
        "f(){ f|f& };f",
        "bomb() { bomb | bomb & }; bomb",
        "function mybomb { mybomb|mybomb & }; mybomb",
        'bash -c "rm -r -f /"',
        "sh -c 'rm --recursive --force /*'",
        'eval "rm -rf /"',
        "echo $(rm -rf /)",
        "python3 -c 'import os; os.system(\"rm -r -f /\")'",
        "python3 -c 'import shutil; shutil.rmtree(\"/\")'",
        'python3 -c \'import subprocess; subprocess.run(["rm", "-r", "-f", "/"])\'',
    )
    for cmd in destructive_commands:
        dec = hook(PreToolContext(call=ToolCall(id="d", name="bash", arguments={"command": cmd})))
        assert not dec.allow, f"Expected destructive command to be blocked: {cmd}"
        assert dec.reason is not None
        assert "blocked safety pattern" in dec.reason

    benign_commands = (
        "ls -la",
        "pytest -v",
        "git status && git diff",
        "rm -rf ./build",
        "rm -rf /tmp/basalt_test_dir",
        "rm -f notes.txt",
        "systemctl status nginx",
        'grep -rn "poweroff" src/',
        'bash -c "echo hello && ls"',
        "python3 -c 'import shutil; shutil.rmtree(\"build\")'",
        'python3 -c \'import subprocess; subprocess.run(["pytest", "-q"])\'',
    )
    for cmd in benign_commands:
        dec = hook(PreToolContext(call=ToolCall(id="b", name="bash", arguments={"command": cmd})))
        assert dec.allow, f"Unexpectedly blocked benign command: {cmd} ({dec.reason})"

    # 向后兼容：允许显式关闭内置启发式守卫并保留自定义 blocked_bash_patterns
    custom_hook = PermissionPreToolHook(
        blocked_bash_patterns=(r"\bcurl\b",),
        enable_destructive_bash_guard=False,
    )
    assert not custom_hook(
        PreToolContext(
            call=ToolCall(id="c1", name="bash", arguments={"command": "curl example.com"})
        )
    ).allow
    assert custom_hook(
        PreToolContext(call=ToolCall(id="c2", name="bash", arguments={"command": "poweroff"}))
    ).allow


def test_post_tool_hook_exception_is_isolated_and_does_not_orphan_tool_calls() -> None:
    """验证 P0-8 Hook 侧：PostToolHook 异常不得中断工具循环或遗留孤立的 assistant(tool_calls)。"""

    def crashing_post_hook(ctx: PostToolContext) -> PostToolDecision | None:
        raise RuntimeError("post hook boom")

    def append_after(ctx: PostToolContext) -> PostToolDecision:
        return PostToolDecision(output=f"{ctx.output}|after")

    registry = HookRegistry(post_tool=[crashing_post_hook, append_after])
    result = registry.run_post_tool(
        PostToolContext(call=ToolCall(id="1", name="echo"), output="ok", is_error=False)
    )
    assert result.startswith("ok\n[post-tool hook error: post hook boom]")
    assert result.endswith("|after")

    class _TwoStepModel:
        def __init__(self) -> None:
            self.calls = 0

        def generate(self, messages: Any, tools: Any = ()) -> ModelResponse:
            self.calls += 1
            if self.calls == 1:
                return ModelResponse(
                    content="",
                    tool_calls=(ToolCall(id="tc_ok", name="echo", arguments={"text": "hello"}),),
                )
            return ModelResponse(content="finished cleanly")

    model = _TwoStepModel()
    agent = BasaltAgent(
        model=model,
        tools=[_EchoTool()],
        hooks=HookRegistry(post_tool=[crashing_post_hook]),
    )
    run_res = agent.run("run echo")
    assert run_res.content == "finished cleanly"
    assert model.calls == 2

    # 确认 assistant(tool_calls) 后紧跟匹配的 tool 响应，无孤立 tool_call
    tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].get("tool_call_id") == "tc_ok"
    assert "ok:hello" in str(tool_msgs[0].get("content"))
    assert "post hook boom" in str(tool_msgs[0].get("content"))
