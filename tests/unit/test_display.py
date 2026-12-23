"""终端展示层（display.py）与 CLI 显示选项/交互指令的离线单元测试。"""

import io
import os
import threading
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from basalt_harness import cli
from basalt_harness.display import (
    DisplayConfig,
    Style,
    TerminalDisplay,
    _LiveSpinner,
    format_duration,
    format_tokens,
    render_markdown,
    resolve_color_enabled,
    summarize_tool_call,
)
from basalt_harness.events import (
    ModelCallCompletedEvent,
    ModelCallStartedEvent,
    RunCompletedEvent,
    StopHookContinuedEvent,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import (
    AgentResult,
    Message,
    ModelResponse,
    TokenUsage,
    ToolCall,
    ToolSchema,
)


class _FakeTTYStream(io.StringIO):
    """支持模拟 TTY 与线程安全读写的内存文本流。"""

    def __init__(self, *, tty: bool = True) -> None:
        super().__init__()
        self._tty = tty
        self._lock = threading.Lock()

    def isatty(self) -> bool:
        return self._tty

    def write(self, s: str) -> int:
        with self._lock:
            return super().write(s)

    def getvalue(self) -> str:
        with self._lock:
            return super().getvalue()


def test_resolve_color_enabled_respects_modes_and_env() -> None:
    """resolve_color_enabled 应遵守 --color 模式、NO_COLOR、FORCE_COLOR、TERM 与 TTY。"""
    tty_stream = _FakeTTYStream(tty=True)
    pipe_stream = _FakeTTYStream(tty=False)

    assert resolve_color_enabled("always", stream=pipe_stream, environ={}) is True
    assert resolve_color_enabled("never", stream=tty_stream, environ={"FORCE_COLOR": "1"}) is False
    assert resolve_color_enabled("auto", stream=tty_stream, environ={"NO_COLOR": "1"}) is False
    assert resolve_color_enabled("auto", stream=pipe_stream, environ={"FORCE_COLOR": "1"}) is True
    assert resolve_color_enabled("auto", stream=pipe_stream, environ={"FORCE_COLOR": "0"}) is False
    assert resolve_color_enabled("auto", stream=tty_stream, environ={"TERM": "dumb"}) is False
    assert resolve_color_enabled("auto", stream=tty_stream, environ={}) is True
    assert resolve_color_enabled("auto", stream=pipe_stream, environ={}) is False


def test_formatting_and_tool_summary_helpers() -> None:
    """时长、Token 摘要与工具标题格式化应输出紧凑且易读的结果。"""
    assert format_duration(0.423) == "0.42s"
    assert format_duration(3.44) == "3.4s"
    assert format_duration(72.34) == "1m 12.3s"

    assert format_tokens(TokenUsage(980, 64, 1044)) == "↑980 ↓64 tok"
    assert format_tokens(TokenUsage(1250, 1_500_000, 1_501_250)) == "↑1.2k ↓1.5M tok"
    assert format_tokens(TokenUsage(0, 0, 500)) == "500 tok"

    assert (
        summarize_tool_call(ToolCall(id="1", name="bash", arguments={"command": "pytest -v"}))
        == "Bash(pytest -v)"
    )
    assert (
        summarize_tool_call(
            ToolCall(
                id="2",
                name="read_file",
                arguments={"path": "src/app.py", "start_line": 10, "end_line": 25},
            )
        )
        == "Read(src/app.py:10-25)"
    )
    assert (
        summarize_tool_call(
            ToolCall(
                id="3",
                name="todo_write",
                arguments={"todos": [{"id": "1"}, {"id": "2"}]},
            )
        )
        == "TodoUpdate(2 items)"
    )
    assert (
        summarize_tool_call(
            ToolCall(id="4", name="load_skill", arguments={"skill_id": "release-check"})
        )
        == "LoadSkill(release-check)"
    )


def test_render_markdown_handles_color_and_plain_modes() -> None:
    """render_markdown 启用颜色时渲染代码块/标题/行内样式，禁用时原样透传。"""
    raw = "# Title\n- item with `code` and **bold**\n```python\nx = 1\n```\n"
    assert render_markdown(raw, Style(enabled=False)) == raw

    colored = render_markdown(raw, Style(enabled=True))
    assert "\x1b[" in colored
    assert "╭─ python" in colored
    assert "│ \x1b[0mx = 1" in colored
    assert "╰─" in colored
    assert "•" in colored


def test_terminal_display_renders_thinking_tools_todos_and_footer() -> None:
    """TerminalDisplay 应渲染思考耗时、折叠/展开推理、工具预览、Todo 清单与结尾元信息。"""
    stream = _FakeTTYStream(tty=False)
    config = DisplayConfig(color_mode="always", show_thinking=False, verbose=False)
    display = TerminalDisplay(config, stream=stream, is_tty=False)

    display(ModelCallStartedEvent(step=1))
    display(
        ModelCallCompletedEvent(
            step=1,
            response=ModelResponse(
                content="Let me run the tests.",
                reasoning_content="Need to execute pytest first.",
                tool_calls=(
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "pytest"},
                        raw_arguments='{"command": "pytest"}',
                    ),
                    ToolCall(id="c2", name="todo_write", arguments={"todos": []}),
                ),
            ),
            elapsed_seconds=1.8,
        )
    )
    display(
        ToolCallStartedEvent(
            step=1,
            call=ToolCall(id="c1", name="bash", arguments={"command": "pytest"}),
        )
    )
    display(
        ToolCallCompletedEvent(
            step=1,
            call=ToolCall(id="c1", name="bash", arguments={"command": "pytest"}),
            output="exit_code: 0\nline 1\nline 2\nline 3\nline 4",
            elapsed_seconds=0.45,
            is_error=False,
        )
    )
    display(
        ToolCallCompletedEvent(
            step=1,
            call=ToolCall(id="c2", name="todo_write", arguments={"todos": []}),
            output="Todos (1/2 completed):\n[x] 1: done task\n[>] 2: active task\n[ ] 3: next task",
            elapsed_seconds=0.01,
            is_error=False,
        )
    )
    display(StopHookContinuedEvent(step=1, feedback="Finish remaining todos."))
    display(
        RunCompletedEvent(
            result=AgentResult(
                content="All done with **basalt**.",
                steps=2,
                tool_call_count=2,
                stop_reason="completed",
                messages=[],
                elapsed_seconds=2.5,
                thinking_seconds=2.0,
                usage=TokenUsage(980, 64, 1044),
            )
        )
    )

    out = stream.getvalue()
    assert "Step 1 · Model 1.8s · 2 tool calls (reasoning hidden · /thinking)" in out
    assert "Need to execute pytest first." not in out
    assert "Bash(pytest)" in out
    assert "0.45s" in out
    assert "(+2 more lines · /verbose)" in out
    assert "done task" in out
    assert "active task" in out
    assert "Continuing: Finish remaining todos." in out
    assert "✓ completed" in out
    assert "2 steps · 2 tool calls · 2.5s (model 2.0s)" in out
    assert "↑980 ↓64 tok" in out


def test_terminal_display_shows_reasoning_and_errors_and_quiet_mode() -> None:
    """开启 show_thinking、工具报错/非零退出码以及 quiet 模式应符合预期。"""
    stream = _FakeTTYStream(tty=False)
    display = TerminalDisplay(
        DisplayConfig(color_mode="never", show_thinking=True, verbose=True),
        stream=stream,
        is_tty=False,
    )
    display(
        ModelCallCompletedEvent(
            step=1,
            response=ModelResponse(
                content="ok",
                reasoning_content="line A\nline B",
                tool_calls=(ToolCall(id="b1", name="bash", arguments={"command": "false"}),),
            ),
            elapsed_seconds=0.3,
        )
    )
    display(
        ToolCallCompletedEvent(
            step=1,
            call=ToolCall(id="b1", name="bash", arguments={"command": "false"}),
            output="exit_code: 1\nboom",
            elapsed_seconds=0.1,
            is_error=False,
        )
    )
    display(
        RunCompletedEvent(
            result=AgentResult(
                content="stopped",
                steps=1,
                tool_call_count=1,
                stop_reason="max_steps",
                messages=[],
                elapsed_seconds=0.5,
                thinking_seconds=0.3,
            )
        )
    )
    out = stream.getvalue()
    assert "│ line A" in out
    assert "│ line B" in out
    assert "└ ✗ 0.10s" in out
    assert "⚠ max_steps · 1 step · 1 tool call ·" in out

    quiet_stream = _FakeTTYStream(tty=False)
    quiet_display = TerminalDisplay(DisplayConfig(quiet=True), stream=quiet_stream, is_tty=False)
    quiet_display(ModelCallStartedEvent(step=1))
    quiet_display(
        ModelCallCompletedEvent(step=1, response=ModelResponse(content="hi"), elapsed_seconds=1.0)
    )
    quiet_display(
        RunCompletedEvent(
            result=AgentResult(content="only final", steps=1, stop_reason="completed", messages=[])
        )
    )
    assert quiet_stream.getvalue() == "only final\n"


def test_live_spinner_writes_and_cleans_up_thread() -> None:
    """_LiveSpinner 应在 TTY 流刷新计时帧，并在 stop() 后彻底清行且无残留线程。"""
    stream = _FakeTTYStream(tty=True)
    lock = threading.Lock()
    tick = 0.0

    def fake_clock() -> float:
        nonlocal tick
        tick += 0.1
        return tick

    spinner = _LiveSpinner(
        stream,
        lock,
        Style(enabled=True),
        interval=0.02,
        clock=fake_clock,
    )
    spinner.start("Thinking…")
    time.sleep(0.06)
    spinner.stop()
    # 重复 stop 应保持幂等
    spinner.stop()

    out = stream.getvalue()
    assert "Thinking…" in out
    assert out.endswith("\r\x1b[2K")
    assert spinner._thread is None


def test_cli_single_shot_and_interactive_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """cli.main() 应支持 --quiet/--color/--show-thinking 与交互指令 /help /status /thinking /verbose。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    class FakeModel:
        def __init__(self, responses: list[ModelResponse]) -> None:
            self.model = "fake-reasoner"
            self._responses = list(responses)

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            return self._responses.pop(0)

    # 1. 单次 --quiet 模式：只输出最终内容
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(
            lambda cls, environ: FakeModel(
                [
                    ModelResponse(
                        content="quiet answer",
                        reasoning_content="hidden",
                        usage=TokenUsage(10, 5, 15),
                        elapsed_seconds=0.2,
                    )
                ]
            )
        ),
    )
    exit_code = cli.main(["--cwd", str(tmp_path), "--quiet", "hello"])
    assert exit_code == 0
    assert capsys.readouterr().out == "quiet answer\n"

    # 2. 单次 --color never --show-thinking 模式：展示思考耗时与推理内容
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(
            lambda cls, environ: FakeModel(
                [
                    ModelResponse(
                        content="visible answer",
                        reasoning_content="checked steps",
                        usage=TokenUsage(20, 8, 28),
                        elapsed_seconds=0.5,
                    )
                ]
            )
        ),
    )
    exit_code = cli.main(["--cwd", str(tmp_path), "--color", "never", "--show-thinking", "hi"])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "Step 1 · Model 0.50s · 0 tool calls" in out
    assert "✓ completed · 1 step · 0 tool calls ·" in out
    assert "│ checked steps" in out
    assert "visible answer" in out
    assert "↑20 ↓8 tok" in out

    # 3. 连续两次提问，第一轮批量读取文件，第二轮复用上下文直接回答。
    (tmp_path / "agent.py").write_text("def run(): ...", encoding="utf-8")
    (tmp_path / "cli.py").write_text("agent.run()", encoding="utf-8")
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(
            lambda cls, environ: FakeModel(
                [
                    ModelResponse(
                        tool_calls=(
                            ToolCall(id="a", name="read_file", arguments={"path": "agent.py"}),
                            ToolCall(id="b", name="read_file", arguments={"path": "cli.py"}),
                        ),
                        elapsed_seconds=0.3,
                    ),
                    ModelResponse(
                        content="interactive ok",
                        usage=TokenUsage(30, 12, 42),
                        elapsed_seconds=0.4,
                    ),
                    ModelResponse(content="follow-up", elapsed_seconds=0.1),
                ]
            )
        ),
    )
    inputs = iter(["/help", "/thinking", "/verbose", "explain run", "recap", "/status", "exit"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    exit_code = cli.main(["--cwd", str(tmp_path), "--color", "never"])
    assert exit_code == 0
    interactive_out = capsys.readouterr().out
    assert "Basalt v" in interactive_out
    assert "Available commands:" in interactive_out
    assert "show_thinking: on" in interactive_out
    assert "verbose: on" in interactive_out
    assert "interactive ok" in interactive_out
    assert "Step 1 · Model 0.30s · 2 tool calls" in interactive_out
    assert "Step 2 · Model 0.40s · 0 tool calls" in interactive_out
    assert "✓ completed · 2 steps · 2 tool calls ·" in interactive_out
    assert "Step 1 · Model 0.10s · 0 tool calls" in interactive_out
    assert "✓ completed · 1 step · 0 tool calls ·" in interactive_out
    assert "turns:      2 (3 steps · 2 tool calls)" in interactive_out
    assert "↑30 ↓12 tok" in interactive_out


def test_cli_selects_one_config_without_exporting_secrets(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """用户配置与工作目录配置互斥，已有环境变量优先，文件中的密钥不进入进程环境。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    for key in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_API_BASE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("BASALT_HARNESS_MODEL", "shell-model")
    (project / ".env").write_text(
        "OPENAI_API_KEY=local\nOPENAI_BASE_URL=https://project.invalid/v1\n", encoding="utf-8"
    )
    local = OpenAICompatModel.from_env(cli._model_environment())
    assert local.api_key == "local"
    assert local.base_url == "https://project.invalid/v1"

    config = tmp_path / ".config" / "basalt-harness" / ".env"
    config.parent.mkdir(parents=True)
    config.write_text("OPENAI_API_KEY=user\nBASALT_HARNESS_MODEL=file-model\n", encoding="utf-8")
    user = OpenAICompatModel.from_env(cli._model_environment())
    assert user.api_key == "user"
    assert user.base_url == "https://api.openai.com/v1"
    assert user.model == "shell-model"
    assert "OPENAI_API_KEY" not in os.environ


def test_cli_handles_missing_api_key_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """缺少 API Key 时 CLI 应打印规范错误并返回退出码 1。"""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(Path, "is_file", lambda self: False)

    exit_code = cli.main(["--color", "never", "hello"])
    assert exit_code == 1
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().out


def test_terminal_display_indentation_hierarchy() -> None:
    """输入提示与最终回复保持顶格（0 缩进），思考与工具执行过程按层级缩进。"""
    stream = _FakeTTYStream(tty=False)
    display = TerminalDisplay(
        DisplayConfig(color_mode="never", show_thinking=True, verbose=False),
        stream=stream,
        is_tty=False,
    )

    assert display.format_prompt() == "❯ "
    display(
        ModelCallCompletedEvent(
            step=1,
            response=ModelResponse(
                content="Checking now.",
                reasoning_content="Need to inspect files.",
                tool_calls=(
                    ToolCall(id="c1", name="bash", arguments={"command": "ls"}),
                    ToolCall(id="c2", name="todo_write", arguments={"todos": []}),
                ),
            ),
            elapsed_seconds=0.8,
        )
    )
    display(
        ToolCallStartedEvent(
            step=1,
            call=ToolCall(id="c1", name="bash", arguments={"command": "ls"}),
        )
    )
    display(
        ToolCallCompletedEvent(
            step=1,
            call=ToolCall(id="c1", name="bash", arguments={"command": "ls"}),
            output="exit_code: 0\nREADME.md",
            elapsed_seconds=0.05,
            is_error=False,
        )
    )
    display(
        ToolCallCompletedEvent(
            step=1,
            call=ToolCall(id="c2", name="todo_write", arguments={"todos": []}),
            output="Todos (1/1 completed):\n[x] 1: Inspect files",
            elapsed_seconds=0.01,
            is_error=False,
        )
    )
    display(
        RunCompletedEvent(
            result=AgentResult(
                content="Final answer line.",
                steps=1,
                tool_call_count=2,
                stop_reason="completed",
                messages=[],
                elapsed_seconds=1.0,
                thinking_seconds=0.8,
            )
        )
    )

    lines = stream.getvalue().splitlines()
    assert "    • Step 1 · Model 0.80s · 2 tool calls" in lines
    assert "      │ Need to inspect files." in lines
    assert "    Checking now." in lines
    assert "    ● Bash(ls)" in lines
    assert "      └ ✓ 0.05s" in lines
    assert "        exit_code: 0" in lines
    assert "        README.md" in lines
    assert "        Todos (1/1 completed):" in lines
    assert "        ✓ 1: Inspect files" in lines
    assert "Final answer line." in lines
    assert any(line.startswith("✓ completed · ") for line in lines)


def test_render_error_and_warning_stop_active_spinner() -> None:
    """render_error() 与 render_warning() 在输出前应先停止活跃 TTY Spinner 并清行。"""
    stream = _FakeTTYStream(tty=True)
    display = TerminalDisplay(
        DisplayConfig(color_mode="never", spinner_interval=0.02),
        stream=stream,
        is_tty=True,
    )

    display(ModelCallStartedEvent(step=1))
    spinner = display._spinner
    assert spinner is not None
    assert not spinner._stop_event.is_set()
    display.render_error("request failed")
    assert spinner._stop_event.is_set()
    assert spinner._thread is None
    out_err = stream.getvalue()
    clear_pos = out_err.rfind("\r\x1b[2K")
    err_pos = out_err.rfind("✗ request failed\n")
    assert clear_pos != -1 and err_pos > clear_pos

    display(ModelCallStartedEvent(step=2))
    assert not spinner._stop_event.is_set()
    display.render_warning("Interrupted.")
    assert spinner._stop_event.is_set()
    assert spinner._thread is None
    out_warn = stream.getvalue()
    clear_pos2 = out_warn.rfind("\r\x1b[2K")
    warn_pos = out_warn.rfind("⚠ Interrupted.\n")
    assert clear_pos2 != -1 and warn_pos > clear_pos2


def test_cli_mid_session_remember_pin_and_forget_visibility(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """REPL 中途 /remember --pin 应立即对下一轮模型可见，/forget 后应立即从模型输入移除。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "proj"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    class RecordingModel:
        def __init__(self) -> None:
            self.model = "fake-model"
            self.calls: list[list[Message]] = []

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            del tools
            self.calls.append([dict(m) for m in messages])
            return ModelResponse(content=f"reply {len(self.calls)}")

    model = RecordingModel()
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: model),
    )
    inputs = iter(
        [
            "/remember --pin Always use offline tests",
            "first question",
            "/forget always-use-offline-tests",
            "second question",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    code = cli.main(["--cwd", str(workspace), "--color", "never"])
    assert code == 0
    out = capsys.readouterr().out
    assert "Saved memory 'always-use-offline-tests'" in out
    assert "Deleted memory 'always-use-offline-tests'" in out
    assert len(model.calls) == 2
    assert "Always use offline tests" in str(model.calls[0][0]["content"])
    assert "Always use offline tests" not in str(model.calls[1][0]["content"])


def test_cli_validates_max_steps_cwd_and_startup_errors_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """非法 --max-steps、不存在/非目录 --cwd 与损坏技能目录应干净报错并返回 1，不泄出 Traceback。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    from_env_called = False

    class _SentinelModel:
        model = "fake-model"

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            del messages, tools
            return ModelResponse(content="ok")

    def _from_env(cls: type[OpenAICompatModel], environ: dict[str, str]) -> _SentinelModel:
        nonlocal from_env_called
        del cls, environ
        from_env_called = True
        return _SentinelModel()

    monkeypatch.setattr(OpenAICompatModel, "from_env", classmethod(_from_env))

    # 1. --max-steps <= 0 在加载模型与打印 Banner 前拦截
    assert cli.main(["--color", "never", "--max-steps", "0", "hi"]) == 1
    assert "--max-steps" in capsys.readouterr().out
    assert cli.main(["--color", "never", "--max-steps", "-2", "hi"]) == 1
    assert "--max-steps" in capsys.readouterr().out
    assert not from_env_called

    # 2. 不存在的 --cwd 与指向文件的 --cwd 在加载模型与打印 Banner 前拦截
    missing_dir = tmp_path / "does_not_exist"
    assert cli.main(["--color", "never", "--cwd", str(missing_dir), "hi"]) == 1
    out_missing = capsys.readouterr().out
    assert "does not exist" in out_missing
    assert "Basalt v" not in out_missing

    regular_file = tmp_path / "not_a_dir.txt"
    regular_file.write_text("hi", encoding="utf-8")
    assert cli.main(["--color", "never", "--cwd", str(regular_file), "hi"]) == 1
    out_file = capsys.readouterr().out
    assert "not a directory" in out_file
    assert "Basalt v" not in out_file
    assert not from_env_called

    # 3. 损坏（非 UTF-8）与重复 ID 的 --skills-dir 应干净报错返回 1
    bad_utf8_skills = tmp_path / "bad_utf8_skills"
    bad_utf8_skills.mkdir()
    (bad_utf8_skills / "broken.md").write_bytes(b"\xff\xfe\xfd")
    assert (
        cli.main(["--color", "never", "--cwd", str(tmp_path), "--skills-dir", str(bad_utf8_skills)])
        == 1
    )
    out_utf8 = capsys.readouterr().out
    assert "✗ " in out_utf8
    assert "Basalt v" not in out_utf8

    dup_skills = tmp_path / "dup_skills"
    dup_skills.mkdir()
    (dup_skills / "a.md").write_text(
        "---\nid: dup\ndescription: one\n---\nbody1\n", encoding="utf-8"
    )
    (dup_skills / "b.md").write_text(
        "---\nid: dup\ndescription: two\n---\nbody2\n", encoding="utf-8"
    )
    assert (
        cli.main(["--color", "never", "--cwd", str(tmp_path), "--skills-dir", str(dup_skills)]) == 1
    )
    out_dup = capsys.readouterr().out
    assert "✗ " in out_dup
    assert "Basalt v" not in out_dup
