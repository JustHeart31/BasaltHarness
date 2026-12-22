"""最简 Bash 命令执行工具，内置超时强杀与输出截断保护。"""

import os
import re
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_harness.types import ToolSchema

_BASH_SCHEMA = ToolSchema(
    name="bash",
    description="Execute a shell command via bash and return its exit code, stdout, and stderr.",
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The bash command to execute.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
)


_BASH_EXIT_CODE_RE = re.compile(r"^exit_code:\s*(-?\d+)\b", re.MULTILINE)


def is_bash_nonzero_exit(output: str) -> bool:
    """检测 `bash` 工具输出中的 `exit_code:` 是否为非零退出码。"""
    match = _BASH_EXIT_CODE_RE.search(output)
    if match is None:
        return False
    return int(match.group(1)) != 0


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免长输出撑爆上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _format_output(exit_code: int, stdout: str, stderr: str, max_output_chars: int) -> str:
    """将退出码与标准输出/错误整理为统一文本观察结果。"""
    parts = [f"exit_code: {exit_code}"]
    if stdout:
        parts.append(f"stdout:\n{_truncate(stdout.rstrip(), max_output_chars)}")
    if stderr:
        parts.append(f"stderr:\n{_truncate(stderr.rstrip(), max_output_chars)}")
    if not stdout and not stderr:
        parts.append("(no output)")
    return "\n".join(parts)


@dataclass(slots=True)
class BashTool:
    """在独立子进程中执行单条 bash 命令，并提供超时清理保护。"""

    cwd: Path | None = None
    timeout_seconds: float = 30.0
    max_output_chars: int = 12_000
    _schema: ToolSchema = field(default=_BASH_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 bash 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """执行 `bash -c <command>` 并返回格式化后的退出码与输出。"""
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Error: 'command' must be a non-empty string."

        # 使用独立会话启动子进程，超时时可连同其派生子进程组一并清理
        proc = subprocess.Popen(
            ["bash", "-c", command],
            cwd=str(self.cwd) if self.cwd is not None else None,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=self.timeout_seconds)
            return _format_output(proc.returncode, stdout, stderr, self.max_output_chars)
        except subprocess.TimeoutExpired:
            self._terminate_process_group(proc)
            stdout, stderr = proc.communicate()
            details = _format_output(-1, stdout, stderr, self.max_output_chars)
            return f"Error: command timed out after {self.timeout_seconds}s.\n{details}"

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
        """向整个子进程组发送 SIGKILL，防止后台子进程残留。"""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            proc.kill()
