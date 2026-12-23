"""可扩展的 Agent Hook 机制：PreToolHook、PostToolHook、StopHook 及内置检查器。"""

import ast
import re
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from basalt_harness.types import Message, StopReason, ToolCall

DEFAULT_BLOCKED_BASH_PATTERNS: tuple[str, ...] = (
    r"\brm\s+-[^\n]*(?:rf|fr)[^\n]*\s+/(?:\s|$)",
    r"\bmkfs(?:\.[a-z0-9_+-]+)?\b",
    r"\bdd\s+if=",
    r":\(\)\s*\{",
    r"\b(?:shutdown|reboot)\b",
)

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_DEFAULT_STOP_FEEDBACK = "Please continue and complete the remaining checks before stopping."

# 通用 Fork Bomb 检测（不依赖函数名是否为 `:`）
_FORK_BOMB_RE = re.compile(
    r"(?:^|[;\n|&])\s*(?:function\s+)?(?P<fn>[A-Za-z_:][A-Za-z0-9_:-]*)\s*(?:\(\s*\))?\s*\{\s*"
    r"[^}]*(?<![A-Za-z0-9_-])(?P=fn)\s*(?:\|\s*(?P=fn)[^}]*&|&[^}]*(?<![A-Za-z0-9_-])(?P=fn)\s*&)[^}]*\}",
    re.DOTALL,
)
_ENV_ASSIGN_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_COMMAND_SUB_RE = re.compile(r"\$\(([^()]+)\)|`([^`]+)`")
_PYTHON_CMD_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
_SHELL_CMD_NAMES: frozenset[str] = frozenset({"sh", "bash", "dash", "zsh", "ksh", "ash"})
_WRAPPER_CMD_NAMES: frozenset[str] = frozenset(
    {"sudo", "doas", "env", "command", "builtin", "nohup", "nice", "ionice", "time", "exec"}
)
_WRAPPERS_WITH_OPT_ARG: dict[str, frozenset[str]] = {
    "sudo": frozenset({"-u", "-g", "-h", "-p", "-C", "-T", "-r", "-t", "-U", "-D"}),
    "doas": frozenset({"-u", "-C"}),
    "env": frozenset({"-u", "-C", "-S"}),
    "nice": frozenset({"-n"}),
    "ionice": frozenset({"-c", "-n", "-p", "-P", "-u"}),
}
_POWER_CMD_NAMES: frozenset[str] = frozenset({"shutdown", "reboot", "poweroff", "halt"})
_SYSTEMCTL_POWER_ACTIONS: frozenset[str] = frozenset(
    {"poweroff", "reboot", "halt", "kexec", "suspend", "hibernate"}
)
_CATASTROPHIC_RM_TARGETS: frozenset[str] = frozenset(
    {"/", "/*", "/.", "/..", "/.*", "~", "~/", "$HOME", "${HOME}"}
)
_SEGMENT_SEPARATORS: frozenset[str] = frozenset({";", "&&", "||", "|", "&", "\n", "(", ")"})
_MAX_INDIRECTION_DEPTH = 3


def _tokenize_bash_segments(command: str) -> list[list[str]]:
    """使用 POSIX shlex 将复合命令按分隔符拆分为独立命令段；引号未闭合时降级切分。"""
    try:
        lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|()")
        lexer.whitespace_split = True
        lexer.commenters = "#"
        tokens = list(lexer)
    except ValueError:
        segments: list[list[str]] = []
        for raw_seg in re.split(r"[;&|\n()]+", command):
            parts = [part.strip("\"'") for part in raw_seg.split() if part.strip("\"'")]
            if parts:
                segments.append(parts)
        return segments

    segments = []
    current: list[str] = []
    for token in tokens:
        if token in _SEGMENT_SEPARATORS or (len(token) >= 2 and all(ch in ";|&()" for ch in token)):
            if current:
                segments.append(current)
                current = []
            continue
        current.append(token)
    if current:
        segments.append(current)
    return segments


def _strip_command_wrappers(tokens: list[str]) -> list[str]:
    """剥离前导环境变量赋值与 `sudo`/`env`/`command` 等包装器，定位真实子命令。"""
    idx = 0
    total = len(tokens)
    while idx < total:
        token = tokens[idx]
        if _ENV_ASSIGN_TOKEN_RE.match(token):
            idx += 1
            continue
        base = token.rsplit("/", 1)[-1].lower()
        if base not in _WRAPPER_CMD_NAMES:
            break
        idx += 1
        opts_with_arg = _WRAPPERS_WITH_OPT_ARG.get(base, frozenset())
        while idx < total:
            arg = tokens[idx]
            if arg == "--":
                idx += 1
                break
            if base == "env" and _ENV_ASSIGN_TOKEN_RE.match(arg):
                idx += 1
                continue
            if arg.startswith("-") and len(arg) > 1:
                idx += 1
                if arg in opts_with_arg and idx < total:
                    idx += 1
                continue
            break
    return tokens[idx:]


def _normalize_rm_target(target: str) -> str:
    """归一化 `rm` 目标路径（压缩连续斜杠，便于识别 `///`、`//*` 等变体）。"""
    cleaned = target.strip()
    if cleaned.startswith("/"):
        collapsed = re.sub(r"/+", "/", cleaned)
        return collapsed
    return cleaned


def _is_destructive_rm(args: list[str]) -> bool:
    """识别带拆分/长参数或引号的灾难性 `rm` 命令（如 `rm -r -f /`、`rm --recursive --force /*`）。"""
    has_recursive = False
    has_no_preserve_root = False
    parsing_flags = True
    targets: list[str] = []

    for arg in args:
        if parsing_flags and arg == "--":
            parsing_flags = False
            continue
        if parsing_flags and arg.startswith("--"):
            if arg == "--recursive":
                has_recursive = True
            elif arg == "--no-preserve-root":
                has_no_preserve_root = True
            continue
        if parsing_flags and arg.startswith("-") and len(arg) > 1:
            flags = arg[1:]
            if "r" in flags or "R" in flags:
                has_recursive = True
            continue
        targets.append(arg)

    if not (has_recursive or has_no_preserve_root):
        return False

    for target in targets:
        normalized = _normalize_rm_target(target)
        if normalized in _CATASTROPHIC_RM_TARGETS:
            return True
    return False


def _extract_flag_script_arg(args: list[str], flag_char: str) -> str | None:
    """提取 `-c <script>` / `-lc <script>` 等选项后紧跟的脚本字符串参数。"""
    for idx, arg in enumerate(args):
        if arg == "--":
            break
        if arg == f"-{flag_char}" or (
            arg.startswith("-") and not arg.startswith("--") and arg.endswith(flag_char)
        ):
            if idx + 1 < len(args):
                return args[idx + 1]
            return None
    return None


def _detect_destructive_python_code(code: str, *, depth: int) -> str | None:
    """通过 AST 静态检查 `python -c` 中明显的灾难性删除或壳命令间接调用。"""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name: str | None = None
        if isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        elif isinstance(node.func, ast.Name):
            func_name = node.func.id

        if func_name == "rmtree":
            path_node: ast.expr | None = node.args[0] if node.args else None
            if path_node is None:
                for kw in node.keywords:
                    if kw.arg == "path":
                        path_node = kw.value
                        break
            target_str: str | None = None
            if isinstance(path_node, ast.Constant) and isinstance(path_node.value, str):
                target_str = path_node.value
            elif (
                isinstance(path_node, ast.Call)
                and path_node.args
                and isinstance(path_node.args[0], ast.Constant)
                and isinstance(path_node.args[0].value, str)
            ):
                target_str = path_node.args[0].value
            if (
                target_str is not None
                and _normalize_rm_target(target_str) in _CATASTROPHIC_RM_TARGETS
            ):
                return "destructive python shutil.rmtree on root path"

        if (
            func_name in {"system", "popen", "run", "call", "check_call", "check_output", "Popen"}
            and node.args
        ):
            first_arg = node.args[0]
            if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                nested = _detect_destructive_bash(first_arg.value, depth=depth + 1)
                if nested is not None:
                    return f"destructive python command indirection ({nested})"
            elif isinstance(first_arg, (ast.List, ast.Tuple)) and all(
                isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                for elt in first_arg.elts
            ):
                cmd_parts = [
                    str(elt.value)
                    for elt in first_arg.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
                if cmd_parts:
                    nested = _detect_destructive_bash(shlex.join(cmd_parts), depth=depth + 1)
                    if nested is not None:
                        return f"destructive python subprocess indirection ({nested})"
    return None


def _detect_destructive_bash(command: str, *, depth: int = 0) -> str | None:
    """基于词法拆分与参数归一化的高危 Bash 命令检测（纵深防御，非 OS 沙箱）。"""
    if depth > _MAX_INDIRECTION_DEPTH or not command.strip():
        return None

    if _FORK_BOMB_RE.search(command):
        return "fork bomb pattern"

    for sub_match in _COMMAND_SUB_RE.finditer(command):
        inner_sub = sub_match.group(1) or sub_match.group(2)
        if inner_sub:
            nested = _detect_destructive_bash(inner_sub, depth=depth + 1)
            if nested is not None:
                return f"command substitution ({nested})"

    for segment in _tokenize_bash_segments(command):
        effective = _strip_command_wrappers(segment)
        if not effective:
            continue
        cmd = effective[0].rsplit("/", 1)[-1].lower()
        args = effective[1:]

        if cmd == "rm" and _is_destructive_rm(args):
            return "destructive rm targeting root"

        if cmd == "mkfs" or cmd.startswith("mkfs."):
            return "filesystem format (mkfs)"

        if cmd == "dd" and any(arg.lower().startswith(("if=", "of=")) for arg in args):
            return "raw block/file copy (dd)"

        if cmd in _POWER_CMD_NAMES:
            return f"system power command ({cmd})"

        if cmd in {"init", "telinit"}:
            positional = [arg for arg in args if not arg.startswith("-")]
            if positional and positional[0] in {"0", "6"}:
                return f"system runlevel change ({cmd} {positional[0]})"

        if cmd == "systemctl":
            positional = [arg.lower() for arg in args if not arg.startswith("-")]
            if positional and positional[0] in _SYSTEMCTL_POWER_ACTIONS:
                return f"systemctl {positional[0]}"

        if cmd in _SHELL_CMD_NAMES:
            inner_cmd = _extract_flag_script_arg(args, "c")
            if inner_cmd is not None:
                nested = _detect_destructive_bash(inner_cmd, depth=depth + 1)
                if nested is not None:
                    return f"shell indirection ({nested})"

        if cmd == "eval" and args:
            nested = _detect_destructive_bash(" ".join(args), depth=depth + 1)
            if nested is not None:
                return f"eval indirection ({nested})"

        if _PYTHON_CMD_RE.match(cmd):
            py_code = _extract_flag_script_arg(args, "c")
            if py_code is not None:
                nested_py = _detect_destructive_python_code(py_code, depth=depth)
                if nested_py is not None:
                    return nested_py

    return None


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免输出格式检查后仍撑爆上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


@dataclass(frozen=True, slots=True)
class PreToolContext:
    """工具执行前 Hook 的只读上下文。"""

    call: ToolCall


@dataclass(frozen=True, slots=True)
class PreToolDecision:
    """工具执行前 Hook 的检查决策。"""

    allow: bool = True
    reason: str | None = None

    @classmethod
    def permit(cls) -> "PreToolDecision":
        """构造放行决策。"""
        return cls(allow=True, reason=None)

    @classmethod
    def deny(cls, reason: str) -> "PreToolDecision":
        """构造拒绝决策并附带原因说明。"""
        return cls(allow=False, reason=reason)


@dataclass(frozen=True, slots=True)
class PostToolContext:
    """工具执行后 Hook 的上下文。"""

    call: ToolCall
    output: str
    is_error: bool = False


@dataclass(frozen=True, slots=True)
class PostToolDecision:
    """工具执行后 Hook 的输出改写决策；`output=None` 表示保持原样。"""

    output: str | None = None


@dataclass(frozen=True, slots=True)
class StopContext:
    """Agent 准备停止时的只读上下文。"""

    content: str
    steps: int
    stop_reason: StopReason
    messages: Sequence[Message]


@dataclass(frozen=True, slots=True)
class StopDecision:
    """StopHook 返回的控制决策；`allow_stop=False` 可要求模型继续执行。"""

    allow_stop: bool = True
    feedback: str | None = None

    @classmethod
    def stop(cls) -> "StopDecision":
        """允许 Agent 正常结束本轮运行。"""
        return cls(allow_stop=True, feedback=None)

    @classmethod
    def continue_with(cls, feedback: str) -> "StopDecision":
        """阻止停止，并注入反馈提示推动模型继续执行。"""
        return cls(allow_stop=False, feedback=feedback)


class PreToolHook(Protocol):
    """工具执行前 Hook 协议：可用于权限校验、危险命令拦截或人工确认。"""

    def __call__(self, context: PreToolContext, /) -> PreToolDecision | None:
        """返回 `PreToolDecision`；返回 `None` 等同于放行。"""
        ...


class PostToolHook(Protocol):
    """工具执行后 Hook 协议：可用于输出格式检查、清洗或脱敏。"""

    def __call__(self, context: PostToolContext, /) -> PostToolDecision | None:
        """返回 `PostToolDecision` 改写输出，或返回 `None` 保持原样。"""
        ...


class StopHook(Protocol):
    """Agent 结束前 Hook 协议：可用于收尾校验或打回续跑。"""

    def __call__(self, context: StopContext, /) -> StopDecision | None:
        """返回 `StopDecision`；返回 `None` 等同于允许停止。"""
        ...


class HookRegistry:
    """集中管理并按顺序调度 PreToolHook、PostToolHook 与 StopHook。"""

    def __init__(
        self,
        *,
        pre_tool: Sequence[PreToolHook] = (),
        post_tool: Sequence[PostToolHook] = (),
        stop: Sequence[StopHook] = (),
    ) -> None:
        self._pre_tool: list[PreToolHook] = list(pre_tool)
        self._post_tool: list[PostToolHook] = list(post_tool)
        self._stop: list[StopHook] = list(stop)

    def add_pre_tool(self, hook: PreToolHook) -> None:
        """追加一个工具执行前 Hook。"""
        self._pre_tool.append(hook)

    def add_post_tool(self, hook: PostToolHook) -> None:
        """追加一个工具执行后 Hook。"""
        self._post_tool.append(hook)

    def add_stop(self, hook: StopHook) -> None:
        """追加一个结束前 Hook。"""
        self._stop.append(hook)

    @property
    def pre_tool_hooks(self) -> tuple[PreToolHook, ...]:
        """返回已注册的 PreToolHook 只读元组。"""
        return tuple(self._pre_tool)

    @property
    def post_tool_hooks(self) -> tuple[PostToolHook, ...]:
        """返回已注册的 PostToolHook 只读元组。"""
        return tuple(self._post_tool)

    @property
    def stop_hooks(self) -> tuple[StopHook, ...]:
        """返回已注册的 StopHook 只读元组。"""
        return tuple(self._stop)

    def run_pre_tool(self, context: PreToolContext) -> PreToolDecision:
        """按顺序执行 PreToolHook；任一拒绝立即短路，异常采用 fail-closed 拦截。"""
        for hook in self._pre_tool:
            try:
                decision = hook(context)
            except Exception as exc:
                return PreToolDecision.deny(f"Pre-tool hook failed: {exc}")
            if decision is not None and not decision.allow:
                reason = decision.reason or f"Tool '{context.call.name}' blocked by pre-tool hook."
                return PreToolDecision.deny(reason)
        return PreToolDecision.permit()

    def run_post_tool(self, context: PostToolContext) -> str:
        """按顺序链式执行 PostToolHook；单个 Hook 异常时隔离错误并继续后续 Hook，避免中断工具循环。"""
        current_output = context.output
        for hook in self._post_tool:
            current_context = PostToolContext(
                call=context.call,
                output=current_output,
                is_error=context.is_error,
            )
            try:
                decision = hook(current_context)
            except Exception as exc:
                error_note = f"[post-tool hook error: {exc}]"
                current_output = f"{current_output}\n{error_note}" if current_output else error_note
                continue
            if decision is not None and decision.output is not None:
                current_output = decision.output
        return current_output

    def run_stop(self, context: StopContext) -> StopDecision:
        """按顺序执行 StopHook；达到 `max_steps` 时仍通知所有 Hook 但禁止阻止停机。"""
        if context.stop_reason == "max_steps":
            for hook in self._stop:
                hook(context)
            return StopDecision.stop()

        for hook in self._stop:
            decision = hook(context)
            if decision is not None and not decision.allow_stop:
                feedback = (decision.feedback or "").strip() or _DEFAULT_STOP_FEEDBACK
                return StopDecision.continue_with(feedback)
        return StopDecision.stop()


@dataclass(slots=True)
class PermissionPreToolHook:
    """基于黑白名单、高危命令拦截与可选确认回调的权限检查 PreHook。

    注意：本类属于应用层纵深防御（defense-in-depth）机制，结合正则黑名单与
    词法/参数归一化高危 Bash 检测，**并非完整的 OS 或容器安全沙箱**。面对不可信
    输入或高风险任务时，请配合操作系统/容器级隔离及 `require_confirmation_tools={"bash"}`
    人工确认机制共同使用。
    """

    allowed_tools: frozenset[str] | None = None
    denied_tools: frozenset[str] = frozenset()
    blocked_bash_patterns: tuple[str, ...] = DEFAULT_BLOCKED_BASH_PATTERNS
    require_confirmation_tools: frozenset[str] = frozenset()
    confirm_callback: Callable[[ToolCall], bool] | None = None
    enable_destructive_bash_guard: bool = True
    _compiled_bash_patterns: tuple[re.Pattern[str], ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled_bash_patterns = tuple(
            re.compile(pattern, re.IGNORECASE) for pattern in self.blocked_bash_patterns
        )

    def __call__(self, context: PreToolContext) -> PreToolDecision:
        """执行多层权限检查；未通过时返回明确的拒绝决策。"""
        call = context.call
        if call.name in self.denied_tools:
            return PreToolDecision.deny(f"Permission denied: tool '{call.name}' is disabled.")

        if self.allowed_tools is not None and call.name not in self.allowed_tools:
            return PreToolDecision.deny(f"Permission denied: tool '{call.name}' is not allowed.")

        if call.name == "bash":
            command = call.arguments.get("command")
            if isinstance(command, str):
                for pattern in self._compiled_bash_patterns:
                    if pattern.search(command):
                        return PreToolDecision.deny(
                            "Permission denied: bash command matched blocked safety pattern."
                        )
                if self.enable_destructive_bash_guard:
                    destructive_reason = _detect_destructive_bash(command)
                    if destructive_reason is not None:
                        return PreToolDecision.deny(
                            "Permission denied: bash command matched blocked safety pattern "
                            f"({destructive_reason})."
                        )

        if call.name in self.require_confirmation_tools:
            if self.confirm_callback is None:
                return PreToolDecision.deny(
                    f"Permission denied: tool '{call.name}' requires confirmation, "
                    "but no confirm_callback is configured."
                )
            if not self.confirm_callback(call):
                return PreToolDecision.deny(
                    f"Permission denied: execution of '{call.name}' was rejected."
                )

        return PreToolDecision.permit()


@dataclass(slots=True)
class OutputFormatPostToolHook:
    """规范化工具返回文本格式（ANSI 清理、换行符统一、非空兜底与长度截断）。"""

    max_chars: int = 12_000
    strip_ansi: bool = True
    normalize_newlines: bool = True
    ensure_non_empty: bool = True
    prefix_tool_name: bool = False

    def __post_init__(self) -> None:
        if self.max_chars <= 0:
            raise ValueError("max_chars must be positive")

    def __call__(self, context: PostToolContext) -> PostToolDecision | None:
        """对工具输出执行格式检查与规范化，内容无变化时返回 None。"""
        normalized = context.output
        if self.strip_ansi:
            normalized = _ANSI_ESCAPE_RE.sub("", normalized)
        if self.normalize_newlines:
            normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        if self.ensure_non_empty and not normalized.strip():
            normalized = "(no output)"

        if self.prefix_tool_name:
            prefix = f"[tool:{context.call.name}]"
            if not normalized.startswith(prefix):
                normalized = f"{prefix}\n{normalized}"

        normalized = _truncate(normalized, self.max_chars)
        if normalized == context.output:
            return None
        return PostToolDecision(output=normalized)
