"""本机隔离执行环境（LocalEnvironment）：进程组超时强杀、环境变量去敏与工作区越界校验。"""

import contextlib
import os
import re
import signal
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
)

# 默认敏感环境变量名称匹配规则（大小写不敏感）
_SENSITIVE_ENV_KEY_RE = re.compile(
    r"(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|CREDENTIAL|AUTH)",
    re.IGNORECASE,
)

# 严格模式下保留的基础系统环境变量白名单
_STRICT_ENV_ALLOWLIST: frozenset[str] = frozenset(
    {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TMPDIR"}
)


def build_sanitized_env(
    base_env: Mapping[str, str] | None = None,
    *,
    inherit_host_env: bool = True,
    host_env: Mapping[str, str] | None = None,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """构造传递给本地子进程的去敏环境变量字典。

    - `inherit_host_env=True`（默认）：继承宿主机非敏感变量，自动剔除匹配敏感规则的键。
    - `inherit_host_env=False`：严格模式，仅保留最小系统白名单中的变量。
    - 随后依次叠加 `base_env` 与 `extra_env`（显式注入的变量优先级最高）。
    """
    source = os.environ if host_env is None else host_env
    result: dict[str, str] = {}

    if inherit_host_env:
        for key, value in source.items():
            if not _SENSITIVE_ENV_KEY_RE.search(key):
                result[key] = value
    else:
        for key in _STRICT_ENV_ALLOWLIST:
            if key in source:
                result[key] = source[key]

    if base_env is not None:
        for key, value in base_env.items():
            result[key] = value
    if extra_env is not None:
        for key, value in extra_env.items():
            result[key] = value
    return result


class LocalEnvironment:
    """基于本机子进程组的 ExecutionEnvironment 实现。"""

    is_stateful: bool = False

    def __init__(
        self,
        *,
        name: str = "local",
        inherit_host_env: bool = True,
        shell: str = "bash",
    ) -> None:
        cleaned_name = name.strip()
        cleaned_shell = shell.strip()
        if not cleaned_name:
            raise ValueError("Environment name must be non-empty.")
        if not cleaned_shell:
            raise ValueError("shell must be non-empty.")

        self._name = cleaned_name
        self._default_inherit_host_env = inherit_host_env
        self._shell = cleaned_shell
        self._started = False
        self._config: EnvironmentConfig | None = None
        self._workspace: Path | None = None
        self._inherit_host_env = inherit_host_env

    @property
    def name(self) -> str:
        """返回环境名称标识。"""
        return self._name

    @property
    def is_started(self) -> bool:
        """返回当前环境是否已启动就绪。"""
        return self._started

    @property
    def workspace(self) -> Path | None:
        """返回启动时锁定的工作区根目录绝对路径。"""
        return self._workspace

    def start(self, config: EnvironmentConfig) -> None:
        """锁定工作区目录并应用环境级隔离配置。"""
        resolved_workspace: Path | None = None
        if config.workspace is not None:
            candidate = config.workspace.expanduser().resolve()
            if not candidate.exists() or not candidate.is_dir():
                raise SandboxEnvironmentError(
                    f"Workspace directory does not exist or is not a directory: {candidate}"
                )
            resolved_workspace = candidate

        inherit_option = config.options.get("inherit_host_env")
        self._inherit_host_env = (
            inherit_option if isinstance(inherit_option, bool) else self._default_inherit_host_env
        )
        self._workspace = resolved_workspace
        self._config = config
        self._started = True

    def _resolve_cwd(self, request_cwd: str | None) -> tuple[Path | None, str | None]:
        """解析单次执行工作目录并执行工作区边界校验，返回 `(resolved_path, error_msg)`。"""
        if request_cwd is None or not request_cwd.strip():
            return self._workspace, None

        raw_cwd = Path(request_cwd.strip())
        if self._workspace is not None:
            candidate = (
                raw_cwd.expanduser().resolve()
                if raw_cwd.is_absolute()
                else (self._workspace / raw_cwd).resolve()
            )
            if not candidate.is_relative_to(self._workspace):
                return (
                    None,
                    f"Permission denied: cwd '{request_cwd}' escapes workspace '{self._workspace}'.",
                )
        else:
            candidate = raw_cwd.expanduser().resolve()

        if not candidate.exists() or not candidate.is_dir():
            return None, f"Working directory does not exist or is not a directory: {candidate}"
        return candidate, None

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在独立子进程组中执行单条命令，带超时强杀与环境变量去敏保护。"""
        if not self._started or self._config is None:
            raise SandboxEnvironmentError(
                f"Environment '{self._name}' must be started before execute()."
            )

        started_at = time.perf_counter()
        resolved_cwd, cwd_error = self._resolve_cwd(request.cwd)
        if cwd_error is not None:
            return ExecutionResult(
                exit_code=1,
                stderr=cwd_error,
                elapsed_seconds=time.perf_counter() - started_at,
                environment=self._name,
            )

        env = build_sanitized_env(
            self._config.env,
            inherit_host_env=self._inherit_host_env,
            extra_env=request.env,
        )
        timeout = request.timeout if request.timeout is not None else self._config.default_timeout

        # 使用独立会话启动子进程，超时时可连同其派生子进程组一并清理
        proc = subprocess.Popen(
            [self._shell, "-c", request.command],
            cwd=str(resolved_cwd) if resolved_cwd is not None else None,
            env=env,
            stdin=subprocess.PIPE if request.stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(input=request.stdin, timeout=timeout)
            return ExecutionResult(
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                elapsed_seconds=time.perf_counter() - started_at,
                environment=self._name,
            )
        except subprocess.TimeoutExpired:
            self._terminate_process_group(proc)
            stdout, stderr = proc.communicate()
            return ExecutionResult(
                exit_code=-1,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                elapsed_seconds=time.perf_counter() - started_at,
                environment=self._name,
            )
        except BaseException:
            # 收到 Ctrl+C 等中断时强杀整个子进程组并回收进程，防止孤儿进程残留
            self._terminate_process_group(proc)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=5.0)
            raise

    @staticmethod
    def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
        """向整个子进程组发送 SIGKILL，防止后台派生子进程残留。"""
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        except OSError:
            with contextlib.suppress(OSError):
                proc.kill()

    def close(self) -> None:
        """幂等重置运行状态。"""
        self._started = False
        self._config = None
        self._workspace = None
