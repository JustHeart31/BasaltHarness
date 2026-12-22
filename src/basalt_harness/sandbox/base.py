"""执行环境统一抽象契约：配置、请求、结果与 ExecutionEnvironment 协议。"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Protocol


class SandboxEnvironmentError(RuntimeError):
    """执行环境注册、启动、依赖注入或清理失败时抛出的统一异常。"""


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免长输出撑爆上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _freeze_str_mapping(mapping: Mapping[str, str], *, field_name: str) -> Mapping[str, str]:
    """校验环境变量键值并转换为只读映射，防止运行期意外修改。"""
    cleaned: dict[str, str] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"{field_name} value for '{key}' must be a string")
        cleaned[key] = value
    return MappingProxyType(cleaned)


def _freeze_any_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """复制并冻结扩展元数据字典为只读映射。"""
    return MappingProxyType(dict(mapping))


@dataclass(frozen=True, slots=True)
class EnvironmentConfig:
    """注入到执行环境的依赖与隔离配置（支持跨环境通用字段与后端专属 options）。"""

    workspace: Path | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    default_timeout: float = 30.0
    allow_network: bool = False
    read_only_workspace: bool = False
    setup_commands: tuple[str, ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.default_timeout <= 0:
            raise ValueError("default_timeout must be positive")
        cleaned_commands: list[str] = []
        for cmd in self.setup_commands:
            if not isinstance(cmd, str) or not cmd.strip():
                raise ValueError("setup_commands entries must be non-empty strings")
            cleaned_commands.append(cmd.strip())
        object.__setattr__(self, "env", _freeze_str_mapping(self.env, field_name="env"))
        object.__setattr__(self, "setup_commands", tuple(cleaned_commands))
        object.__setattr__(self, "options", _freeze_any_mapping(self.options))


@dataclass(frozen=True, slots=True)
class ExecutionRequest:
    """发往任意执行环境的统一单次命令执行请求。"""

    command: str
    cwd: str | None = None
    env: Mapping[str, str] = field(default_factory=dict)
    timeout: float | None = None
    stdin: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.command, str) or not self.command.strip():
            raise ValueError("command must be a non-empty string")
        if self.timeout is not None and self.timeout <= 0:
            raise ValueError("timeout must be positive or None")
        object.__setattr__(self, "command", self.command.strip())
        object.__setattr__(self, "env", _freeze_str_mapping(self.env, field_name="env"))


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """所有执行环境统一返回的结构化执行结果。"""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False
    elapsed_seconds: float = 0.0
    environment: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.elapsed_seconds < 0:
            raise ValueError("elapsed_seconds must be non-negative")
        object.__setattr__(self, "metadata", _freeze_any_mapping(self.metadata))

    @property
    def ok(self) -> bool:
        """仅当未超时且退出码为 0 时返回 True。"""
        return self.exit_code == 0 and not self.timed_out

    def format_output(self, *, max_output_chars: int = 12_000) -> str:
        """将统一执行结果格式化为供工具与模型阅读的文本观察结果。"""
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        parts = [f"exit_code: {self.exit_code}"]
        if self.stdout:
            parts.append(f"stdout:\n{_truncate(self.stdout.rstrip(), max_output_chars)}")
        if self.stderr:
            parts.append(f"stderr:\n{_truncate(self.stderr.rstrip(), max_output_chars)}")
        if not self.stdout and not self.stderr:
            parts.append("(no output)")
        body = "\n".join(parts)
        if self.timed_out:
            return f"Error: command timed out.\n{body}"
        return body


def merge_environment_config(
    base: EnvironmentConfig,
    override: EnvironmentConfig | None = None,
) -> EnvironmentConfig:
    """合并基础配置与覆盖配置：标量按 override 优先，映射合并，准备命令去重顺序拼接。"""
    if override is None:
        return base

    merged_env = dict(base.env)
    merged_env.update(override.env)

    merged_options = dict(base.options)
    merged_options.update(override.options)

    merged_setup: list[str] = []
    seen_setup: set[str] = set()
    for cmd in (*base.setup_commands, *override.setup_commands):
        if cmd not in seen_setup:
            seen_setup.add(cmd)
            merged_setup.append(cmd)

    return replace(
        override,
        workspace=override.workspace if override.workspace is not None else base.workspace,
        env=merged_env,
        setup_commands=tuple(merged_setup),
        options=merged_options,
    )


class ExecutionEnvironment(Protocol):
    """统一执行环境协议：供 local / worktree / docker / ssh / bwrap 等后端实现。"""

    @property
    def name(self) -> str:
        """返回该环境的名称标识。"""
        ...

    @property
    def is_started(self) -> bool:
        """返回环境是否已完成启动与初始化。"""
        ...

    def start(self, config: EnvironmentConfig) -> None:
        """按注入的依赖配置启动或准备执行环境。"""
        ...

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在当前环境中执行单条命令并返回统一的 ExecutionResult。"""
        ...

    def close(self) -> None:
        """幂等释放环境占用的进程、容器、临时目录或远程连接。"""
        ...


class EnvironmentFactory(Protocol):
    """按需创建 ExecutionEnvironment 实例的工厂协议。"""

    def __call__(self) -> ExecutionEnvironment:
        """返回一个尚未启动的执行环境实例。"""
        ...
