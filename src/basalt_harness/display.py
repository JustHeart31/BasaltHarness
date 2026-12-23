"""零外部依赖的终端渲染层（Claude Code / Codex CLI 风格）：语义配色、实时思考计时与事件展示。"""

import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO, TypeAlias

from basalt_harness.events import (
    AgentEvent,
    ModelCallCompletedEvent,
    ModelCallStartedEvent,
    RunCompletedEvent,
    RunStartedEvent,
    StepStartedEvent,
    StopHookContinuedEvent,
    ToolCallCompletedEvent,
    ToolCallStartedEvent,
)
from basalt_harness.tools.bash import is_bash_nonzero_exit
from basalt_harness.types import TokenUsage, ToolCall

ColorMode: TypeAlias = Literal["auto", "always", "never"]

_SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_INLINE_MD_RE = re.compile(r"`([^`\n]+)`|\*\*([^*\n]+)\*\*")
_THINKING_PREVIEW_LINES = 8
_PROCESS_INDENT = "    "
_SUB_INDENT = "      "
_DETAIL_INDENT = "        "


def _stream_is_tty(stream: TextIO) -> bool:
    """安全探测输出流是否为交互式 TTY。"""
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except Exception:
        return False


def resolve_color_enabled(
    mode: ColorMode,
    *,
    stream: TextIO,
    environ: Mapping[str, str] | None = None,
    is_tty: bool | None = None,
) -> bool:
    """根据 `--color` 模式、环境变量（`NO_COLOR` / `FORCE_COLOR` / `TERM`）与 TTY 解析是否启用 ANSI 色彩。"""
    if mode == "always":
        return True
    if mode == "never":
        return False

    env = os.environ if environ is None else environ
    if env.get("NO_COLOR", ""):
        return False
    force_color = env.get("FORCE_COLOR", "")
    if force_color and force_color != "0":
        return True
    if env.get("TERM", "") == "dumb":
        return False
    return _stream_is_tty(stream) if is_tty is None else is_tty


@dataclass(frozen=True, slots=True)
class Style:
    """轻量 ANSI SGR 样式封装；禁用色彩时原样透传文本。"""

    enabled: bool = True

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled or not text:
            return text
        return f"\x1b[{code}m{text}\x1b[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def italic(self, text: str) -> str:
        return self._wrap("3", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)

    def blue(self, text: str) -> str:
        return self._wrap("34", text)

    def magenta(self, text: str) -> str:
        return self._wrap("35", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def gray(self, text: str) -> str:
        return self._wrap("90", text)

    def bright_cyan(self, text: str) -> str:
        return self._wrap("96", text)


def format_duration(seconds: float) -> str:
    """将秒数格式化为紧凑易读的耗时文本。"""
    clamped = max(0.0, seconds)
    if clamped < 1.0:
        return f"{clamped:.2f}s"
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    minutes, rem = divmod(clamped, 60.0)
    return f"{int(minutes)}m {rem:.1f}s"


def _quantity(count: int, unit: str) -> str:
    """按数量选择步骤和工具调用的英文单复数。"""
    return f"{count} {unit}{'' if count == 1 else 's'}"


def _format_count(count: int) -> str:
    """将整数计数压缩为紧凑形式（如 `1.2k`、`1.5M`）。"""
    if count < 1000:
        return str(count)
    if count < 1_000_000:
        return f"{count / 1000:.1f}k"
    return f"{count / 1_000_000:.1f}M"


def format_tokens(usage: TokenUsage) -> str:
    """格式化 Token 用量摘要（如 `↑980 ↓64 tok`）。"""
    if usage.prompt_tokens == 0 and usage.completion_tokens == 0 and usage.total_tokens > 0:
        return f"{_format_count(usage.total_tokens)} tok"
    return f"↑{_format_count(usage.prompt_tokens)} ↓{_format_count(usage.completion_tokens)} tok"


def _truncate_text(text: str, max_len: int) -> str:
    """将单行文本压平空白并按上限截断。"""
    collapsed = " ".join(text.split())
    if max_len <= 0 or len(collapsed) <= max_len:
        return collapsed
    if max_len == 1:
        return "…"
    return f"{collapsed[: max_len - 1]}…"


def summarize_tool_call(call: ToolCall, *, max_len: int = 72) -> str:
    """生成 Claude Code 风格的紧凑工具调用标题，如 `Bash(pytest -v)`、`Read(src/a.py:1-50)`。"""
    args = call.arguments
    name = call.name

    if name == "bash":
        command = args.get("command")
        detail = str(command) if isinstance(command, str) else call.raw_arguments
        label = "Bash"
    elif name == "read_file":
        path = str(args.get("path") or "")
        start = args.get("start_line")
        end = args.get("end_line")
        line_spec = ""
        if isinstance(start, int) and isinstance(end, int):
            line_spec = f":{start}-{end}"
        elif isinstance(start, int):
            line_spec = f":{start}+"
        elif isinstance(end, int):
            line_spec = f":1-{end}"
        detail = f"{path}{line_spec}"
        label = "Read"
    elif name == "list_dir":
        detail = str(args.get("path") or ".")
        label = "ListDir"
    elif name == "search_files":
        pattern = str(args.get("pattern") or "")
        path = str(args.get("path") or "")
        detail = f"{pattern} in {path}" if (path and path != ".") else pattern
        label = "Search"
    elif name == "write_file":
        detail = str(args.get("path") or "")
        label = "Write"
    elif name == "edit_file":
        detail = str(args.get("path") or "")
        label = "Edit"
    elif name == "todo_write":
        todos = args.get("todos")
        if isinstance(todos, list):
            unit = "item" if len(todos) == 1 else "items"
            detail = f"{len(todos)} {unit}"
        else:
            detail = "update"
        label = "TodoUpdate"
    elif name == "load_skill":
        detail = str(args.get("skill_id") or "")
        label = "LoadSkill"
    elif name == "memory_search":
        detail = str(args.get("query") or "")
        label = "MemorySearch"
    elif name == "memory_read":
        detail = str(args.get("memory_id") or "")
        label = "MemoryRead"
    elif name == "memory_read_extension":
        mem_id = str(args.get("memory_id") or "")
        ext = str(args.get("extension") or "")
        detail = f"{mem_id}/{ext}" if (mem_id and ext) else (mem_id or ext)
        label = "MemoryExt"
    elif name == "memory_save":
        detail = str(args.get("memory_id") or args.get("title") or "")
        label = "MemorySave"
    elif name == "memory_delete":
        detail = str(args.get("memory_id") or "")
        label = "MemoryDelete"
    elif name == "run_subagent":
        profile = str(args.get("profile") or "research")
        task = str(args.get("task") or "")
        detail = f"{profile}: {task}" if task else profile
        label = "Subagent"
    else:
        label = name
        detail = ", ".join(f"{k}={v!r}" for k, v in args.items()) if args else call.raw_arguments

    cleaned_detail = _truncate_text(detail, max(12, max_len - len(label) - 2))
    if cleaned_detail:
        return f"{label}({cleaned_detail})"
    return f"{label}()"


def _render_inline_markdown(line: str, style: Style) -> str:
    """渲染单行内的行内代码与加粗标记。"""
    if not style.enabled:
        return line

    def _replace(match: re.Match[str]) -> str:
        code_text = match.group(1)
        if code_text is not None:
            return style.cyan(code_text)
        bold_text = match.group(2)
        return style.bold(bold_text)

    return _INLINE_MD_RE.sub(_replace, line)


def render_markdown(text: str, style: Style) -> str:
    """将常见 Markdown 块（标题、代码块、引用、列表与行内样式）渲染为清爽终端文本。"""
    if not style.enabled or not text:
        return text

    lines = text.splitlines()
    rendered: list[str] = []
    in_code_block = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code_block:
                lang = stripped[3:].strip()
                header = f"  ╭─ {lang}" if lang else "  ╭─"
                rendered.append(style.dim(header))
                in_code_block = True
            else:
                rendered.append(style.dim("  ╰─"))
                in_code_block = False
            continue

        if in_code_block:
            rendered.append(f"{style.dim('  │ ')}{line}")
            continue

        if line.lstrip().startswith("#"):
            hashes_removed = line.lstrip()
            if hashes_removed.startswith(("# ", "## ", "### ", "#### ", "##### ", "###### ")):
                rendered.append(style.bold(style.cyan(line)))
                continue

        if line.startswith("> "):
            rendered.append(f"{style.dim('│ ')}{_render_inline_markdown(line[2:], style)}")
            continue
        if line == ">":
            rendered.append(style.dim("│"))
            continue

        bullet_match = re.match(r"^(\s*)[-*]\s+(.*)$", line)
        if bullet_match:
            indent, body = bullet_match.groups()
            rendered.append(f"{indent}{style.cyan('•')} {_render_inline_markdown(body, style)}")
            continue

        rendered.append(_render_inline_markdown(line, style))

    if in_code_block:
        rendered.append(style.dim("  ╰─"))

    trailing_newline = "\n" if text.endswith("\n") else ""
    return "\n".join(rendered) + trailing_newline


class _LiveSpinner:
    """在 TTY 终端同一行刷新 Braille 旋转动画与实时耗时的轻量后台线程。"""

    def __init__(
        self,
        stream: TextIO,
        write_lock: threading.Lock,
        style: Style,
        *,
        interval: float = 0.1,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._stream = stream
        self._write_lock = write_lock
        self._style = style
        self._interval = max(0.02, interval)
        self._clock = clock
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._label = ""
        self._indent = _PROCESS_INDENT
        self._started_at = 0.0

    def start(self, label: str, *, indent: str = _PROCESS_INDENT) -> None:
        """停止旧动画并启动新的实时计时动画。"""
        self.stop()
        self._label = label
        self._indent = indent
        self._started_at = self._clock()
        self._stop_event.clear()
        self._draw(0)
        thread = threading.Thread(target=self._run, name="basalt-spinner", daemon=True)
        self._thread = thread
        thread.start()

    def _draw(self, frame_idx: int) -> None:
        frame = _SPINNER_FRAMES[frame_idx % len(_SPINNER_FRAMES)]
        elapsed = format_duration(self._clock() - self._started_at)
        line = (
            f"\r\x1b[2K{self._indent}{self._style.yellow(frame)} "
            f"{self._style.dim(f'{self._label} {elapsed}')}"
        )
        with self._write_lock:
            if self._stop_event.is_set():
                return
            self._stream.write(line)
            self._stream.flush()

    def _run(self) -> None:
        idx = 1
        while not self._stop_event.wait(self._interval):
            self._draw(idx)
            idx += 1

    def stop(self) -> None:
        """幂等地结束动画线程并清除当前整行残留。"""
        thread = self._thread
        if thread is None and self._stop_event.is_set():
            return
        self._stop_event.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=0.3)
        self._thread = None
        with self._write_lock:
            self._stream.write("\r\x1b[2K")
            self._stream.flush()


@dataclass(slots=True)
class DisplayConfig:
    """CLI 终端展示行为与视觉开关配置。"""

    color_mode: ColorMode = "auto"
    verbose: bool = False
    show_thinking: bool = False
    quiet: bool = False
    preview_lines: int = 3
    preview_line_width: int = 100
    enable_spinner: bool = True
    spinner_interval: float = 0.1


def _shorten_workspace(workspace: Path) -> str:
    """尽量将工作区路径折叠为 `~/...` 紧凑展示。"""
    resolved = workspace.expanduser().resolve()
    try:
        rel = resolved.relative_to(Path.home().resolve())
    except ValueError:
        return str(resolved)
    return "~" if str(rel) == "." else f"~/{rel}"


class TerminalDisplay:
    """订阅 `AgentEvent` 并以 Claude Code / Codex CLI 风格渲染到终端的展示器。"""

    def __init__(
        self,
        config: DisplayConfig | None = None,
        *,
        stream: TextIO | None = None,
        is_tty: bool | None = None,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config if config is not None else DisplayConfig()
        self._stream: TextIO = sys.stdout if stream is None else stream
        self._is_tty = _stream_is_tty(self._stream) if is_tty is None else is_tty
        self._environ = environ
        self._clock = clock
        self._write_lock = threading.Lock()
        self._spinner: _LiveSpinner | None = None

    @property
    def color_enabled(self) -> bool:
        """当前终端是否启用 ANSI 颜色。"""
        return resolve_color_enabled(
            self.config.color_mode,
            stream=self._stream,
            environ=self._environ,
            is_tty=self._is_tty,
        )

    @property
    def style(self) -> Style:
        """返回与当前色彩开关一致的 `Style` 实例。"""
        return Style(enabled=self.color_enabled)

    def _write(self, text: str) -> None:
        with self._write_lock:
            self._stream.write(text)
            self._stream.flush()

    def _write_line(self, line: str = "") -> None:
        self._write(f"{line}\n")

    def _start_spinner(self, label: str, *, indent: str = _PROCESS_INDENT) -> None:
        if self.config.quiet or not self.config.enable_spinner or not self._is_tty:
            return
        if self._spinner is None:
            self._spinner = _LiveSpinner(
                self._stream,
                self._write_lock,
                self.style,
                interval=self.config.spinner_interval,
                clock=self._clock,
            )
        self._spinner.start(label, indent=indent)

    def stop_spinner(self) -> None:
        """停止可能仍在运行的实时计时 Spinner 并清行。"""
        if self._spinner is not None:
            self._spinner.stop()

    def format_prompt(self) -> str:
        """生成交互输入提示符；TTY 下用 `\\x01/\\x02` 包裹转义序列避免 readline 光标错位。"""
        if not self.color_enabled:
            return "❯ "
        if self._is_tty:
            return "\x01\x1b[1;36m\x02❯\x01\x1b[0m\x02 "
        return "\x1b[1;36m❯\x1b[0m "

    def render_banner(
        self,
        model_name: str,
        workspace: Path,
        skill_count: int,
        tool_count: int,
        memory_count: int = 0,
    ) -> None:
        """渲染紧凑的交互模式启动面板。"""
        if self.config.quiet:
            return
        from basalt_harness import __version__

        style = self.style
        cwd_text = _shorten_workspace(workspace)
        line1 = f"Basalt v{__version__} · {model_name}"
        line2 = (
            f"cwd: {cwd_text} · {tool_count} tools · {skill_count} skills · {memory_count} memories"
        )
        line3 = "/help · /skills · /memory · /status · /thinking · /verbose · exit"
        inner_width = max(len(line1), len(line2), len(line3)) + 2

        top = f"╭{'─' * inner_width}╮"
        bottom = f"╰{'─' * inner_width}╯"
        self._write_line(style.dim(top))
        self._write_line(
            f"{style.dim('│')} {style.bold(style.cyan(f'Basalt v{__version__}'))}"
            f"{style.dim(' · ')}{style.bold(model_name)}"
            f"{' ' * (inner_width - len(line1) - 1)}{style.dim('│')}"
        )
        self._write_line(
            f"{style.dim('│')} {style.dim(line2)}"
            f"{' ' * (inner_width - len(line2) - 1)}{style.dim('│')}"
        )
        self._write_line(
            f"{style.dim('│')} {style.gray(line3)}"
            f"{' ' * (inner_width - len(line3) - 1)}{style.dim('│')}"
        )
        self._write_line(style.dim(bottom))

    def render_skill_badge(self, skill_id: str) -> None:
        """渲染激活技能提示标签。"""
        if self.config.quiet:
            return
        style = self.style
        self._write_line(f"{_PROCESS_INDENT}{style.magenta('◈ skill:')} {style.bold(skill_id)}")

    def render_info(self, text: str) -> None:
        """输出普通信息文本（例如本地命令响应）。"""
        self._write_line(text)

    def render_warning(self, text: str) -> None:
        """输出警告提示（先停止可能仍在运行的实时旋转动画）。"""
        self.stop_spinner()
        self._write_line(self.style.yellow(f"⚠ {text}"))

    def render_error(self, text: str) -> None:
        """输出错误提示（先停止可能仍在运行的实时旋转动画）。"""
        self.stop_spinner()
        self._write_line(self.style.red(f"✗ {text}"))

    def render_help(self) -> None:
        """渲染内置交互指令帮助。"""
        style = self.style
        commands = (
            ("/help", "显示本帮助信息"),
            ("/skills", "查看可用技能（支持 /<skill_id> [任务] 直接触发）"),
            ("/memory", "查看或搜索长期记忆（支持 search / show / ext）"),
            ("/remember", "保存一条长期记忆（支持 --user / --pin / --kind）"),
            ("/forget", "删除指定 ID 的长期记忆（支持 --user / --workspace）"),
            ("/diff", "查看当前会话相对基线快照的文件变更与 diff"),
            ("/snapshot", "手动创建当前工作区检查点快照（可选标签）"),
            ("/rollback", "回滚工作区到最近或指定 ID 的快照"),
            ("/status", "查看当前模型、工作区、累计耗时与 Token 统计"),
            ("/thinking", "切换是否展开模型推理过程（reasoning）"),
            ("/verbose", "切换是否完整展开工具输出"),
            ("/clear", "清屏（仅清终端视图，保留对话记忆）"),
            ("exit / quit", "退出交互模式"),
        )
        self._write_line(style.bold("Available commands:"))
        for cmd, desc in commands:
            self._write_line(f"  {style.cyan(f'{cmd:<14}')} {style.dim(desc)}")

    def render_status(
        self,
        *,
        model_name: str,
        workspace: Path,
        turns: int,
        total_steps: int,
        total_elapsed: float,
        total_thinking: float,
        total_usage: TokenUsage | None,
        todo_summary: str,
        total_tool_calls: int = 0,
    ) -> None:
        """渲染会话运行状态面板。"""
        style = self.style
        thinking_flag = "on" if self.config.show_thinking else "off"
        verbose_flag = "on" if self.config.verbose else "off"
        usage_text = format_tokens(total_usage) if total_usage is not None else "n/a"

        self._write_line(style.bold("Session status:"))
        self._write_line(f"  {style.dim('model:')}      {model_name}")
        self._write_line(f"  {style.dim('workspace:')}  {_shorten_workspace(workspace)}")
        self._write_line(
            f"  {style.dim('turns:')}      {turns} "
            f"({_quantity(total_steps, 'step')} · {_quantity(total_tool_calls, 'tool call')})"
        )
        self._write_line(
            f"  {style.dim('time:')}       {format_duration(total_elapsed)} "
            f"(model {format_duration(total_thinking)})"
        )
        self._write_line(f"  {style.dim('tokens:')}     {usage_text}")
        self._write_line(
            f"  {style.dim('display:')}    color={self.config.color_mode} "
            f"thinking={thinking_flag} verbose={verbose_flag}"
        )
        if todo_summary and todo_summary != "(no todos)":
            self._write_line(f"  {style.dim('todos:')}")
            self._render_todo_lines(todo_summary)

    def clear_screen(self) -> None:
        """清屏（仅在交互式 TTY 中发送 ANSI 清屏序列）。"""
        if self._is_tty:
            self._write("\x1b[2J\x1b[H")

    def __call__(self, event: AgentEvent) -> None:
        """处理来自 `BasaltAgent.run()` 的结构化运行事件。"""
        if self.config.quiet:
            if isinstance(event, RunCompletedEvent):
                self._write_line(event.result.content)
            return

        if isinstance(event, (RunStartedEvent, StepStartedEvent)):
            return

        if isinstance(event, ModelCallStartedEvent):
            self._start_spinner(f"Step {event.step} · Model…", indent=_PROCESS_INDENT)
            return

        if isinstance(event, ModelCallCompletedEvent):
            self._on_model_completed(event)
            return

        if isinstance(event, ToolCallStartedEvent):
            style = self.style
            summary = summarize_tool_call(event.call)
            self._write_line(
                f"{_PROCESS_INDENT}{style.blue('●')} {style.bold(style.cyan(summary))}"
            )
            self._start_spinner(f"Running {event.call.name}…", indent=_SUB_INDENT)
            return

        if isinstance(event, ToolCallCompletedEvent):
            self._on_tool_completed(event)
            return

        if isinstance(event, StopHookContinuedEvent):
            first_line = _truncate_text(
                event.feedback.splitlines()[0] if event.feedback else "", 80
            )
            self._write_line(self.style.yellow(f"{_PROCESS_INDENT}↻ Continuing: {first_line}"))
            return

        if isinstance(event, RunCompletedEvent):
            self._on_run_completed(event)

    def _on_model_completed(self, event: ModelCallCompletedEvent) -> None:
        self.stop_spinner()
        style = self.style
        duration = format_duration(event.elapsed_seconds)
        has_reasoning = bool(event.response.reasoning_content)
        show_reasoning = self.config.show_thinking or self.config.verbose

        hint = " (reasoning hidden · /thinking)" if (has_reasoning and not show_reasoning) else ""
        calls = _quantity(len(event.response.tool_calls), "tool call")
        self._write_line(
            style.dim(f"{_PROCESS_INDENT}• Step {event.step} · Model {duration} · {calls}{hint}")
        )

        if has_reasoning and show_reasoning and event.response.reasoning_content is not None:
            reasoning_lines = event.response.reasoning_content.strip().splitlines()
            limit = len(reasoning_lines) if self.config.verbose else _THINKING_PREVIEW_LINES
            for line in reasoning_lines[:limit]:
                self._write_line(style.dim(style.italic(f"{_SUB_INDENT}│ {line}")))
            if len(reasoning_lines) > limit:
                hidden = len(reasoning_lines) - limit
                self._write_line(style.dim(f"{_SUB_INDENT}│ … (+{hidden} more lines · /verbose)"))

        if (
            event.response.tool_calls
            and event.response.content is not None
            and event.response.content.strip()
        ):
            for line in render_markdown(event.response.content.strip(), style).splitlines():
                self._write_line(f"{_PROCESS_INDENT}{line}")

    def _render_todo_lines(self, output: str, *, indent: str = "    ") -> None:
        style = self.style
        lines = output.splitlines()
        for idx, line in enumerate(lines):
            if idx == 0 and line.startswith("Todos ("):
                self._write_line(f"{indent}{style.dim(line)}")
                continue
            if line.startswith("[x] "):
                self._write_line(f"{indent}{style.green('✓')} {style.dim(line[4:])}")
            elif line.startswith("[>] "):
                self._write_line(f"{indent}{style.yellow('▸')} {line[4:]}")
            elif line.startswith("[ ] "):
                self._write_line(f"{indent}{style.dim('○ ' + line[4:])}")
            else:
                self._write_line(f"{indent}{style.dim(line)}")

    def _on_tool_completed(self, event: ToolCallCompletedEvent) -> None:
        self.stop_spinner()
        style = self.style
        duration = format_duration(event.elapsed_seconds)
        failed = event.is_error or (
            event.call.name == "bash" and is_bash_nonzero_exit(event.output)
        )
        icon = style.red("✗") if failed else style.green("✓")
        self._write_line(f"{_SUB_INDENT}{style.dim('└')} {icon} {style.dim(duration)}")

        if event.call.name == "todo_write" and not failed:
            self._render_todo_lines(event.output, indent=_DETAIL_INDENT)
            return

        raw_lines = event.output.splitlines()
        if not raw_lines:
            return
        if self.config.verbose:
            for line in raw_lines:
                rendered = style.red(line) if failed else style.gray(line)
                self._write_line(f"{_DETAIL_INDENT}{rendered}")
            return

        limit = max(1, self.config.preview_lines)
        for line in raw_lines[:limit]:
            preview = _truncate_text(line, self.config.preview_line_width)
            rendered = style.red(preview) if failed else style.gray(preview)
            self._write_line(f"{_DETAIL_INDENT}{rendered}")
        if len(raw_lines) > limit:
            hidden = len(raw_lines) - limit
            self._write_line(style.dim(f"{_DETAIL_INDENT}… (+{hidden} more lines · /verbose)"))

    def _on_run_completed(self, event: RunCompletedEvent) -> None:
        self.stop_spinner()
        style = self.style
        result = event.result

        self._write_line()
        if result.content:
            rendered_body = render_markdown(result.content, style)
            self._write_line(rendered_body.rstrip("\n"))

        if result.stop_reason == "completed":
            status = style.green("✓ completed")
        else:
            status = style.yellow("⚠ max_steps")

        meta_parts = [
            _quantity(result.steps, "step"),
            _quantity(result.tool_call_count, "tool call"),
            f"{format_duration(result.elapsed_seconds)} "
            f"(model {format_duration(result.thinking_seconds)})",
        ]
        if result.usage is not None:
            meta_parts.append(format_tokens(result.usage))
        footer = " · ".join(meta_parts)
        self._write_line(f"{status}{style.dim(f' · {footer}')}")
