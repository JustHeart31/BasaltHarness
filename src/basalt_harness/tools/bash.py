"""Bash 命令执行工具，通过统一 EnvironmentManager 与 LocalEnvironment 执行。"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    ExecutionRequest,
    SandboxEnvironmentError,
)
from basalt_harness.sandbox.local import LocalEnvironment
from basalt_harness.sandbox.manager import EnvironmentManager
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

_STATEFUL_BASH_SCHEMA = ToolSchema(
    name="bash",
    description=(
        "Execute a shell command in a persistent bash session and return its exit code, "
        "stdout, and stderr. Working directory (cd) and exported environment variables "
        "persist across calls."
    ),
    parameters=_BASH_SCHEMA.parameters,
)


_BASH_EXIT_CODE_RE = re.compile(r"^exit_code:\s*(-?\d+)\b", re.MULTILINE)


def is_bash_nonzero_exit(output: str) -> bool:
    """检测 `bash` 工具输出中的 `exit_code:` 是否为非零退出码。"""
    match = _BASH_EXIT_CODE_RE.search(output)
    if match is None:
        return False
    return int(match.group(1)) != 0


@dataclass(slots=True)
class BashTool:
    """将单条 bash 命令委托给 EnvironmentManager（默认内置 LocalEnvironment）执行。"""

    cwd: Path | None = None
    timeout_seconds: float = 30.0
    max_output_chars: int = 12_000
    environment_manager: EnvironmentManager | None = None
    environment_name: str | None = None
    _owned_manager: EnvironmentManager | None = field(default=None, init=False, repr=False)
    _schema: ToolSchema = field(default=_BASH_SCHEMA, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")

    @property
    def schema(self) -> ToolSchema:
        """返回 bash 工具的 Schema 定义；底层为有状态会话时显式提示持久化语义。"""
        if self.environment_manager is not None and self.environment_manager.is_stateful(
            self.environment_name
        ):
            return _STATEFUL_BASH_SCHEMA
        return self._schema

    def _resolve_manager(self) -> EnvironmentManager:
        """返回外部注入的环境管理器，或在未注入时惰性创建内置 LocalEnvironment 管理器。"""
        if self.environment_manager is not None:
            return self.environment_manager
        if self._owned_manager is None:
            manager = EnvironmentManager(
                base_config=EnvironmentConfig(
                    workspace=self.cwd,
                    default_timeout=self.timeout_seconds,
                )
            )
            manager.register_factory("local", LocalEnvironment, default=True)
            self._owned_manager = manager
        return self._owned_manager

    def execute(self, arguments: dict[str, Any]) -> str:
        """通过 EnvironmentManager 执行单条命令并返回格式化后的退出码与输出。"""
        command = arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return "Error: 'command' must be a non-empty string."

        manager = self._resolve_manager()
        request = ExecutionRequest(command=command, timeout=self.timeout_seconds)
        try:
            result = manager.execute(request, env_name=self.environment_name)
        except SandboxEnvironmentError as exc:
            return f"Error: {exc}"

        if result.timed_out:
            details = result.format_output(max_output_chars=self.max_output_chars)
            # 去掉 format_output 自带的首行通用超时文案，保留带具体秒数的提示兼容既有契约
            body = details.split("\n", 1)[1] if "\n" in details else details
            return f"Error: command timed out after {self.timeout_seconds}s.\n{body}"
        return result.format_output(max_output_chars=self.max_output_chars)
