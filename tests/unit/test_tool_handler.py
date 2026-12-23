"""ToolHandler 注册、分发与异常兜底的离线单元测试。"""

from pathlib import Path
from typing import Any

import pytest

from basalt_harness import (
    BasaltAgent,
    ModelResponse,
    ToolCall,
    ToolHandler,
    ToolSchema,
    create_default_tool_handler,
)
from basalt_harness.types import Message


class _EchoTool:
    """最小自定义测试工具。"""

    def __init__(self, name: str = "echo") -> None:
        self._schema = ToolSchema(
            name=name,
            description="Echo input text.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        )

    @property
    def schema(self) -> ToolSchema:
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        return f"echo:{arguments['text']}"


class _BoomTool:
    """始终抛出异常的测试工具。"""

    @property
    def schema(self) -> ToolSchema:
        return ToolSchema(name="boom", description="Always fails.", parameters={"type": "object"})

    def execute(self, arguments: dict[str, Any]) -> str:
        raise RuntimeError("unexpected failure")


class _StubModel:
    """极简桩模型，用于验证 BasaltAgent 与 ToolHandler 集成。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.received_tool_names: list[list[str]] = []

    def generate(
        self,
        messages: list[Message] | tuple[Message, ...] | Any,
        tools: Any = (),
    ) -> ModelResponse:
        self.received_tool_names.append([t.name for t in tools])
        return self._responses.pop(0)


def test_registers_and_exposes_names_schemas_and_lookup() -> None:
    """应按注册顺序导出名称与 Schema，并支持按名查找。"""
    echo = _EchoTool("alpha")
    boom = _BoomTool()
    handler = ToolHandler([echo])
    handler.register(boom)

    assert handler.names == ("alpha", "boom")
    assert [s.name for s in handler.schemas] == ["alpha", "boom"]
    assert handler.get("alpha") is echo
    assert handler.get("missing") is None


def test_rejects_empty_or_duplicate_tool_names() -> None:
    """空工具名或重复注册同名工具时应抛出 ValueError。"""
    with pytest.raises(ValueError, match="non-empty"):
        ToolHandler([_EchoTool("   ")])

    with pytest.raises(ValueError, match="Duplicate tool name"):
        ToolHandler([_EchoTool("dup"), _EchoTool("dup")])


def test_handles_dispatch_parse_error_unknown_tool_and_exception() -> None:
    """handle() 应正常分发调用，并将各类异常转化为 Error 文本观察。"""
    handler = ToolHandler([_EchoTool(), _BoomTool()])

    ok = handler.handle(ToolCall(id="1", name="echo", arguments={"text": "hi"}))
    assert ok == "echo:hi"

    parse_err = handler.handle(
        ToolCall(id="2", name="echo", parse_error="invalid JSON arguments: bad")
    )
    assert parse_err == "Error: invalid JSON arguments: bad"

    unknown = handler.handle(ToolCall(id="3", name="nope"))
    assert "unknown tool 'nope'" in unknown
    assert "boom, echo" in unknown

    crashed = handler.handle(ToolCall(id="4", name="boom"))
    assert crashed == "Error executing tool 'boom': unexpected failure"


def test_create_default_tool_handler_registers_core_tools(tmp_path: Path) -> None:
    """默认工厂应注册 bash 与文件操作三件套并绑定工作区。"""
    handler = create_default_tool_handler(workspace=tmp_path)

    assert handler.names == (
        "bash",
        "read_file",
        "list_dir",
        "search_files",
        "write_file",
        "edit_file",
        "todo_write",
    )
    out = handler.handle(
        ToolCall(
            id="w1",
            name="write_file",
            arguments={"path": "note.txt", "content": "hello"},
        )
    )
    assert "Wrote 5 chars" in out
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "hello"


def test_agent_accepts_external_tool_handler_and_rejects_conflict() -> None:
    """BasaltAgent 支持直接传入外部 ToolHandler，并拒绝与 tools 同时指定。"""
    handler = ToolHandler([_EchoTool()])
    model = _StubModel(
        [
            ModelResponse(tool_calls=(ToolCall(id="c1", name="echo", arguments={"text": "ok"}),)),
            ModelResponse(content="done"),
        ]
    )
    agent = BasaltAgent(model=model, tool_handler=handler, system_prompt=None)

    result = agent.run("ping")

    assert result.content == "done"
    assert model.received_tool_names == [["echo"], ["echo"]]
    assert agent.messages[2]["content"] == "echo:ok"

    with pytest.raises(ValueError, match="Cannot specify both"):
        BasaltAgent(model=model, tools=[_EchoTool()], tool_handler=handler)


def test_handle_with_status_marks_bash_nonzero_exit_as_error() -> None:
    """bash 返回非零 exit_code 时，ToolHandler 与 PostToolHook 均应收到 is_error=True。"""
    from basalt_harness.hooks import HookRegistry, PostToolContext

    class _FakeBash:
        def __init__(self, output: str) -> None:
            self._output = output
            self._schema = ToolSchema(
                name="bash",
                description="fake bash",
                parameters={"type": "object"},
            )

        @property
        def schema(self) -> ToolSchema:
            return self._schema

        def execute(self, arguments: dict[str, Any]) -> str:
            return self._output

    seen_flags: list[bool] = []

    def _record_post(ctx: PostToolContext) -> None:
        seen_flags.append(ctx.is_error)

    hooks = HookRegistry(post_tool=[_record_post])

    fail_handler = ToolHandler(
        [_FakeBash("exit_code: 1\nstderr:\nNo module named pytest")], hooks=hooks
    )
    _, fail_is_error = fail_handler.handle_with_status(ToolCall(id="b1", name="bash"))
    assert fail_is_error is True

    # stdout 里包含字面 exit_code: 1，但首行退出码为 0，不应误判
    ok_handler = ToolHandler(
        [_FakeBash("exit_code: 0\nstdout:\nexit_code: 1")],
        hooks=hooks,
    )
    _, ok_is_error = ok_handler.handle_with_status(ToolCall(id="b2", name="bash"))
    assert ok_is_error is False

    # 非 bash 工具输出包含 exit_code: 1 不应被 bash 规则误标
    echo_handler = ToolHandler([_EchoTool()], hooks=hooks)
    _, echo_is_error = echo_handler.handle_with_status(
        ToolCall(id="e1", name="echo", arguments={"text": "exit_code: 1"})
    )
    assert echo_is_error is False
    assert seen_flags == [True, False, False]


def test_compactor_ceiling_allows_large_tool_result_to_offload_losslessly(tmp_path: Path) -> None:
    """放宽工具与 PostToolHook 截断上限后，超大单条输出应直达 Step 1 无损落盘而非在 12k 被硬截断。"""
    from basalt_harness import (
        CompactionConfig,
        ContextCompactor,
        HookRegistry,
        OutputFormatPostToolHook,
        ToolCall,
    )

    big_log = tmp_path / "big.log"
    big_content = "\n".join(f"line {i:04d} " + ("X" * 80) for i in range(600))
    big_log.write_text(big_content, encoding="utf-8")
    assert len(big_content) > 45_000

    config = CompactionConfig(transcript_dir=tmp_path / ".transcripts")
    ceiling = config.tool_result_max_chars * 4
    hooks = HookRegistry(post_tool=[OutputFormatPostToolHook(max_chars=ceiling)])
    handler = create_default_tool_handler(
        workspace=tmp_path,
        hooks=hooks,
        max_tool_output_chars=ceiling,
    )

    out, is_error = handler.handle_with_status(
        ToolCall(
            id="r1",
            name="read_file",
            arguments={"path": "big.log", "start_line": 1, "end_line": 600},
        )
    )
    assert is_error is False
    assert "... [truncated " not in out
    assert len(out) > config.tool_result_max_chars

    messages: list[Message] = [
        {"role": "user", "content": "read big.log"},
        {"role": "tool", "tool_call_id": "r1", "content": out},
    ]
    report = ContextCompactor(config).prepare(messages)
    assert report.offloaded_tool_results == 1
    assert len(report.transcript_paths) == 1
    assert report.transcript_paths[0].is_file()
    assert "[Tool result offloaded to " in str(messages[-1]["content"])
