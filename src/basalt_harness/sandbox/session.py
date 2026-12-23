"""有状态终端会话（ShellSession / ShellSessionManager / SessionLocalEnvironment）。

基于纯 Python 标准库（常驻 bash + eval 单引号转义 + 双哨兵 + selectors 非阻塞读写），
在多轮命令之间保留 cwd、环境变量、shell 函数与虚拟环境，并支持防死锁与超时自动自愈。
"""

import codecs
import contextlib
import os
import re
import selectors
import signal
import subprocess
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import IO

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
    merge_environment_config,
)
from basalt_harness.sandbox.local import build_sanitized_env

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_READ_CHUNK_SIZE = 8192
_WRITE_CHUNK_SIZE = 16384
_POLL_INTERVAL_SECONDS = 0.05
_MAX_DRAIN_BYTES = 1_048_576


def _bash_single_quote(text: str) -> str:
    """将任意文本安全包裹为 bash 单引号字面量，防止引号/展开注入与 PS2 挂死。"""
    return "'" + text.replace("'", "'\"'\"'") + "'"


def _resolve_cwd_with_boundary(
    workspace: Path | None,
    request_cwd: str | None,
) -> tuple[Path | None, str | None]:
    """解析请求的工作目录并校验不得跳出 workspace，返回 `(resolved_path, error_msg)`。"""
    if request_cwd is None or not request_cwd.strip():
        return None, None

    raw_cwd = Path(request_cwd.strip())
    if workspace is not None:
        candidate = (
            raw_cwd.expanduser().resolve()
            if raw_cwd.is_absolute()
            else (workspace / raw_cwd).resolve()
        )
        if not candidate.is_relative_to(workspace):
            return (
                None,
                f"Permission denied: cwd '{request_cwd}' escapes workspace '{workspace}'.",
            )
    else:
        candidate = raw_cwd.expanduser().resolve()

    if not candidate.exists() or not candidate.is_dir():
        return None, f"Working directory does not exist or is not a directory: {candidate}"
    return candidate, None


def _build_script(
    *,
    command: str,
    token: str,
    target_cwd: Path | None,
    temp_env: dict[str, str],
    stdin_data: str | None,
) -> str:
    """组装注入常驻 bash 会话的执行脚本，含临时环境变量恢复、可选 stdin 与双哨兵。"""
    lines: list[str] = []
    saved_vars: list[tuple[int, str]] = []

    for idx, (key, value) in enumerate(temp_env.items()):
        lines.append(f'__basalt_had_{idx}="${{{key}+1}}"')
        lines.append(f'__basalt_old_{idx}="${{{key}-}}"')
        lines.append(f"export {key}={_bash_single_quote(value)}")
        saved_vars.append((idx, key))

    eval_cmd = f"eval {_bash_single_quote(command)}"
    if stdin_data is not None:
        eval_cmd = f"{eval_cmd} < <(builtin printf '%s' {_bash_single_quote(stdin_data)})"

    if target_cwd is not None:
        lines.append('__basalt_prev_pwd="$PWD"')
        lines.append(f"if cd -- {_bash_single_quote(str(target_cwd))}; then")
        lines.append(f"  {eval_cmd}")
        lines.append("  __basalt_rc=$?")
        lines.append('  cd -- "$__basalt_prev_pwd" >/dev/null 2>&1 || true')
        lines.append("else")
        lines.append("  __basalt_rc=$?")
        lines.append("fi")
        lines.append("unset __basalt_prev_pwd")
    else:
        lines.append(eval_cmd)
        lines.append("__basalt_rc=$?")

    for idx, key in reversed(saved_vars):
        lines.append(
            f'if [ -n "$__basalt_had_{idx}" ]; then export {key}="$__basalt_old_{idx}"; '
            f"else unset {key}; fi"
        )
        lines.append(f"unset __basalt_had_{idx} __basalt_old_{idx}")

    err_marker = f"__BASALT_ERR_{token}__"
    out_marker = f"__BASALT_OUT_{token}__"
    lines.append(f"builtin printf '{err_marker}\\n' >&2")
    lines.append(f"builtin printf '{out_marker}:%d\\n' \"$__basalt_rc\"")
    return "\n".join(lines) + "\n"


def _drain_fd_after_exit(
    fd: int,
    buf: str,
    decoder: codecs.IncrementalDecoder,
    pattern: re.Pattern[str],
    marker_len: int,
    *,
    already_done: bool,
) -> tuple[str, re.Match[str] | None, bool]:
    """在主 shell 进程退出并终止进程组后非阻塞排空管道残留字节。"""
    if already_done:
        return buf, None, True
    drained = 0
    hit_eof = False
    deadline = time.monotonic() + 0.1
    while drained < _MAX_DRAIN_BYTES:
        try:
            chunk = os.read(fd, _READ_CHUNK_SIZE)
        except BlockingIOError:
            if time.monotonic() >= deadline:
                break
            time.sleep(0.005)
            continue
        except OSError:
            hit_eof = True
            break
        if not chunk:
            hit_eof = True
            break
        drained += len(chunk)
        chunk_str = decoder.decode(chunk)
        buf += chunk_str
        tail_window = len(chunk_str) + marker_len + 64
        match = pattern.search(buf, max(0, len(buf) - tail_window))
        if match is not None:
            return buf[: match.start()], match, False

    final_str = decoder.decode(b"", final=True)
    if final_str:
        buf += final_str
        tail_window = len(final_str) + marker_len + 64
        match = pattern.search(buf, max(0, len(buf) - tail_window))
        if match is not None:
            return buf[: match.start()], match, False
    return buf, None, hit_eof


def _close_stream_quietly(stream: IO[bytes] | None) -> None:
    """安全关闭管道句柄，忽略已关闭或断管错误。"""
    if stream is None:
        return
    with contextlib.suppress(OSError, ValueError):
        stream.close()


def _terminate_process_group(proc: subprocess.Popen[bytes]) -> None:
    """向整个常驻会话进程组发送 SIGKILL，确保后台子进程无残留。"""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()


@dataclass(slots=True)
class _PipeReadResult:
    """单次哨兵读取的结果汇总。"""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    process_exited: bool


class ShellSession:
    """单个有状态常驻 bash 会话，支持跨命令保留目录/变量/函数与超时自愈。"""

    def __init__(
        self,
        session_id: str = "default",
        *,
        inherit_host_env: bool = True,
        shell: str = "bash",
        setup_commands: Sequence[str] = (),
    ) -> None:
        cleaned_id = session_id.strip()
        cleaned_shell = shell.strip()
        if not cleaned_id:
            raise ValueError("session_id must be non-empty.")
        if not cleaned_shell:
            raise ValueError("shell must be non-empty.")
        for cmd in setup_commands:
            if not cmd.strip():
                raise ValueError("setup_commands entries must be non-empty.")

        self._session_id = cleaned_id
        self._default_inherit_host_env = inherit_host_env
        self._shell = cleaned_shell
        self._default_setup_commands: tuple[str, ...] = tuple(setup_commands)
        self._lock = threading.RLock()
        self._config: EnvironmentConfig | None = None
        self._workspace: Path | None = None
        self._inherit_host_env = inherit_host_env
        self._setup_commands: tuple[str, ...] = ()
        self._proc: subprocess.Popen[bytes] | None = None
        self._command_count = 0

    @property
    def session_id(self) -> str:
        """返回会话标识。"""
        return self._session_id

    @property
    def is_alive(self) -> bool:
        """返回底层常驻 bash 进程是否仍存活。"""
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    @property
    def command_count(self) -> int:
        """返回本会话累计执行过的命令数量。"""
        with self._lock:
            return self._command_count

    @property
    def workspace(self) -> Path | None:
        """返回会话启动时锁定的工作区根目录。"""
        with self._lock:
            return self._workspace

    def _spawn_process(self) -> subprocess.Popen[bytes]:
        if self._config is None:
            raise SandboxEnvironmentError(
                f"ShellSession '{self._session_id}' must be started before spawning."
            )
        env = build_sanitized_env(
            self._config.env,
            inherit_host_env=self._inherit_host_env,
        )
        proc = subprocess.Popen(
            [self._shell, "--noprofile", "--norc"],
            cwd=str(self._workspace) if self._workspace is not None else None,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        if proc.stdin is None or proc.stdout is None or proc.stderr is None:
            _terminate_process_group(proc)
            raise SandboxEnvironmentError(
                f"Failed to open pipes for ShellSession '{self._session_id}'."
            )
        os.set_blocking(proc.stdin.fileno(), False)
        os.set_blocking(proc.stdout.fileno(), False)
        os.set_blocking(proc.stderr.fileno(), False)
        return proc

    def _destroy_process(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        _close_stream_quietly(proc.stdin)
        _close_stream_quietly(proc.stdout)
        _close_stream_quietly(proc.stderr)
        _terminate_process_group(proc)
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=1.0)

    def _run_setup_commands(self, proc: subprocess.Popen[bytes]) -> None:
        """在每次新拉起的 bash 进程上依次执行 setup_commands，任一失败即销毁进程并报错。"""
        assert self._config is not None
        for setup_cmd in self._setup_commands:
            token = uuid.uuid4().hex
            script = _build_script(
                command=setup_cmd,
                token=token,
                target_cwd=None,
                temp_env={},
                stdin_data=None,
            )
            try:
                read_result = self._exchange(
                    proc,
                    script.encode("utf-8"),
                    token,
                    self._config.default_timeout,
                )
            except BaseException:
                self._destroy_process()
                raise

            setup_result = ExecutionResult(
                exit_code=read_result.exit_code,
                stdout=read_result.stdout,
                stderr=read_result.stderr,
                timed_out=read_result.timed_out,
                environment=self._session_id,
                metadata={"session_id": self._session_id},
            )
            if not setup_result.ok or read_result.process_exited:
                self._destroy_process()
                details = setup_result.format_output(max_output_chars=1_000)
                raise SandboxEnvironmentError(
                    f"Setup command failed in session '{self._session_id}': {setup_cmd}\n{details}"
                )

    def _start_fresh_process(self) -> subprocess.Popen[bytes]:
        """销毁旧进程、拉起全新常驻 bash 并执行初始化 setup_commands。"""
        self._destroy_process()
        proc = self._spawn_process()
        self._proc = proc
        if self._setup_commands:
            self._run_setup_commands(proc)
        return proc

    def start(self, config: EnvironmentConfig) -> None:
        """锁定工作区并拉起常驻 bash 会话进程（含首次 setup_commands 初始化）。"""
        with self._lock:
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
                inherit_option
                if isinstance(inherit_option, bool)
                else self._default_inherit_host_env
            )
            merged_setup: list[str] = []
            for cmd in (*self._default_setup_commands, *config.setup_commands):
                if cmd not in merged_setup:
                    merged_setup.append(cmd)
            self._setup_commands = tuple(merged_setup)
            self._workspace = resolved_workspace
            self._config = config
            if self._proc is None or self._proc.poll() is not None:
                try:
                    self._start_fresh_process()
                except BaseException:
                    self._destroy_process()
                    self._config = None
                    self._workspace = None
                    self._setup_commands = ()
                    raise

    def _ensure_alive(self) -> subprocess.Popen[bytes]:
        if self._config is None:
            raise SandboxEnvironmentError(
                f"ShellSession '{self._session_id}' must be started before execute()."
            )
        if self._proc is None or self._proc.poll() is not None:
            return self._start_fresh_process()
        return self._proc

    def _exchange(
        self,
        proc: subprocess.Popen[bytes],
        script_bytes: bytes,
        token: str,
        timeout: float,
    ) -> _PipeReadResult:
        """通过 selectors 同时写入 script 并读取 stdout/stderr，直至双哨兵齐全、进程退出或超时。"""
        assert proc.stdin is not None
        assert proc.stdout is not None
        assert proc.stderr is not None

        in_fd = proc.stdin.fileno()
        out_fd = proc.stdout.fileno()
        err_fd = proc.stderr.fileno()

        out_marker = f"__BASALT_OUT_{token}__"
        err_marker = f"__BASALT_ERR_{token}__"
        out_pattern = re.compile(rf"{re.escape(out_marker)}:(-?\d+)\r?\n")
        err_pattern = re.compile(rf"{re.escape(err_marker)}\r?\n")

        out_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        err_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

        out_buf = ""
        err_buf = ""
        out_done = False
        err_done = False
        out_eof = False
        err_eof = False
        shell_exited = False
        write_offset = 0
        write_done = False
        exit_code = 0
        timed_out = False
        deadline = time.monotonic() + timeout

        selector = selectors.DefaultSelector()
        try:
            selector.register(out_fd, selectors.EVENT_READ, data="out")
            selector.register(err_fd, selectors.EVENT_READ, data="err")
            if script_bytes:
                selector.register(in_fd, selectors.EVENT_WRITE, data="in")
            else:
                write_done = True

            while not (out_done and err_done):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if proc.poll() is not None:
                        shell_exited = True
                    else:
                        timed_out = True
                    break

                events = selector.select(timeout=min(remaining, _POLL_INTERVAL_SECONDS))
                if not events:
                    if proc.poll() is not None:
                        shell_exited = True
                        break
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    continue

                for key, _ in events:
                    tag = key.data
                    if tag == "in":
                        end = min(write_offset + _WRITE_CHUNK_SIZE, len(script_bytes))
                        try:
                            written = os.write(in_fd, script_bytes[write_offset:end])
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            with contextlib.suppress(KeyError):
                                selector.unregister(in_fd)
                            write_done = True
                            continue
                        except OSError:
                            with contextlib.suppress(KeyError):
                                selector.unregister(in_fd)
                            write_done = True
                            continue
                        write_offset += written
                        if write_offset >= len(script_bytes):
                            with contextlib.suppress(KeyError):
                                selector.unregister(in_fd)
                            write_done = True
                    elif tag == "out":
                        try:
                            chunk = os.read(out_fd, _READ_CHUNK_SIZE)
                        except BlockingIOError:
                            continue
                        except OSError:
                            chunk = b""
                        if not chunk:
                            final_str = out_decoder.decode(b"", final=True)
                            if final_str:
                                out_buf += final_str
                                tail_window = len(final_str) + len(out_marker) + 64
                                match = out_pattern.search(
                                    out_buf, max(0, len(out_buf) - tail_window)
                                )
                                if match is not None:
                                    exit_code = int(match.group(1))
                                    out_buf = out_buf[: match.start()]
                                    out_done = True
                                    with contextlib.suppress(KeyError):
                                        selector.unregister(out_fd)
                                    continue
                            out_eof = True
                            out_done = True
                            with contextlib.suppress(KeyError):
                                selector.unregister(out_fd)
                            continue
                        chunk_str = out_decoder.decode(chunk)
                        out_buf += chunk_str
                        tail_window = len(chunk_str) + len(out_marker) + 64
                        match = out_pattern.search(out_buf, max(0, len(out_buf) - tail_window))
                        if match is not None:
                            exit_code = int(match.group(1))
                            out_buf = out_buf[: match.start()]
                            out_done = True
                            with contextlib.suppress(KeyError):
                                selector.unregister(out_fd)
                    elif tag == "err":
                        try:
                            chunk = os.read(err_fd, _READ_CHUNK_SIZE)
                        except BlockingIOError:
                            continue
                        except OSError:
                            chunk = b""
                        if not chunk:
                            final_str = err_decoder.decode(b"", final=True)
                            if final_str:
                                err_buf += final_str
                                tail_window = len(final_str) + len(err_marker) + 64
                                match = err_pattern.search(
                                    err_buf, max(0, len(err_buf) - tail_window)
                                )
                                if match is not None:
                                    err_buf = err_buf[: match.start()]
                                    err_done = True
                                    with contextlib.suppress(KeyError):
                                        selector.unregister(err_fd)
                                    continue
                            err_eof = True
                            err_done = True
                            with contextlib.suppress(KeyError):
                                selector.unregister(err_fd)
                            continue
                        chunk_str = err_decoder.decode(chunk)
                        err_buf += chunk_str
                        tail_window = len(chunk_str) + len(err_marker) + 64
                        match = err_pattern.search(err_buf, max(0, len(err_buf) - tail_window))
                        if match is not None:
                            err_buf = err_buf[: match.start()]
                            err_done = True
                            with contextlib.suppress(KeyError):
                                selector.unregister(err_fd)

                if not (out_done and err_done) and proc.poll() is not None:
                    shell_exited = True
                    break
        finally:
            if not write_done:
                with contextlib.suppress(KeyError):
                    selector.unregister(in_fd)
            selector.close()

        process_exited = out_eof or err_eof or shell_exited
        if timed_out:
            return _PipeReadResult(
                stdout=out_buf,
                stderr=err_buf,
                exit_code=-1,
                timed_out=True,
                process_exited=True,
            )

        if process_exited:
            if shell_exited:
                # 清理仍持有 stdout/stderr 写端的后台子进程，随后排空管道残留字节
                _terminate_process_group(proc)
            try:
                rc = proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                _terminate_process_group(proc)
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=1.0)
                rc = proc.returncode if proc.returncode is not None else -1

            if shell_exited:
                out_buf, out_drain_match, drained_out_eof = _drain_fd_after_exit(
                    out_fd,
                    out_buf,
                    out_decoder,
                    out_pattern,
                    len(out_marker),
                    already_done=out_done,
                )
                if out_drain_match is not None:
                    exit_code = int(out_drain_match.group(1))
                    out_done = True
                elif drained_out_eof:
                    out_eof = True

                err_buf, err_drain_match, drained_err_eof = _drain_fd_after_exit(
                    err_fd,
                    err_buf,
                    err_decoder,
                    err_pattern,
                    len(err_marker),
                    already_done=err_done,
                )
                if err_drain_match is not None:
                    err_done = True
                elif drained_err_eof:
                    err_eof = True

            if not out_done or out_eof:
                exit_code = rc

        return _PipeReadResult(
            stdout=out_buf,
            stderr=err_buf,
            exit_code=exit_code,
            timed_out=False,
            process_exited=process_exited,
        )

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在当前常驻会话中执行命令，保留状态并在超时/退出后自动自愈。"""
        with self._lock:
            if self._config is None:
                raise SandboxEnvironmentError(
                    f"ShellSession '{self._session_id}' must be started before execute()."
                )

            started_at = time.perf_counter()
            target_cwd, cwd_error = _resolve_cwd_with_boundary(self._workspace, request.cwd)
            if cwd_error is not None:
                return ExecutionResult(
                    exit_code=1,
                    stderr=cwd_error,
                    elapsed_seconds=time.perf_counter() - started_at,
                    environment=self._session_id,
                    metadata={"session_id": self._session_id},
                )

            # 仅临时应用与会话初始 config.env 不同的请求级覆盖，避免覆盖用户之前的 export
            temp_env: dict[str, str] = {}
            for key, value in request.env.items():
                if not _ENV_KEY_RE.match(key):
                    return ExecutionResult(
                        exit_code=1,
                        stderr=f"Invalid environment variable name: '{key}'.",
                        elapsed_seconds=time.perf_counter() - started_at,
                        environment=self._session_id,
                        metadata={"session_id": self._session_id},
                    )
                if self._config.env.get(key) != value:
                    temp_env[key] = value

            proc = self._ensure_alive()
            token = uuid.uuid4().hex
            script = _build_script(
                command=request.command,
                token=token,
                target_cwd=target_cwd,
                temp_env=temp_env,
                stdin_data=request.stdin,
            )
            timeout = (
                request.timeout if request.timeout is not None else self._config.default_timeout
            )

            self._command_count += 1
            try:
                read_result = self._exchange(proc, script.encode("utf-8"), token, timeout)
            except BaseException:
                # 收到 Ctrl+C 等中断时销毁常驻进程组，防止通道失步与哨兵泄漏到下一条命令
                self._destroy_process()
                raise
            if read_result.timed_out or read_result.process_exited:
                self._destroy_process()

            return ExecutionResult(
                exit_code=read_result.exit_code,
                stdout=read_result.stdout,
                stderr=read_result.stderr,
                timed_out=read_result.timed_out,
                elapsed_seconds=time.perf_counter() - started_at,
                environment=self._session_id,
                metadata={"session_id": self._session_id},
            )

    def reset(self) -> None:
        """销毁当前会话进程并在保持原配置的前提下重新拉起干净会话（含重新执行 setup_commands）。"""
        with self._lock:
            self._destroy_process()
            if self._config is not None:
                self._start_fresh_process()

    def close(self) -> None:
        """幂等终止常驻会话进程并清理管道资源。"""
        with self._lock:
            self._destroy_process()
            self._config = None
            self._workspace = None
            self._setup_commands = ()


class ShellSessionManager:
    """按 `session_id` 管理多个相互隔离的有状态 bash 会话。"""

    def __init__(
        self,
        *,
        base_config: EnvironmentConfig | None = None,
        inherit_host_env: bool = True,
        shell: str = "bash",
    ) -> None:
        self._base_config = base_config if base_config is not None else EnvironmentConfig()
        self._inherit_host_env = inherit_host_env
        self._shell = shell
        self._sessions: dict[str, ShellSession] = {}

    @property
    def session_ids(self) -> tuple[str, ...]:
        """返回已创建的全部会话 ID。"""
        return tuple(self._sessions)

    @property
    def active_session_ids(self) -> tuple[str, ...]:
        """返回底层进程仍存活的会话 ID。"""
        return tuple(sid for sid, session in self._sessions.items() if session.is_alive)

    def get_or_create(
        self,
        session_id: str = "default",
        *,
        config: EnvironmentConfig | None = None,
    ) -> ShellSession:
        """按 ID 获取已有会话，或惰性创建并启动新会话。"""
        cleaned = session_id.strip()
        if not cleaned:
            raise ValueError("session_id must be non-empty.")

        session = self._sessions.get(cleaned)
        if session is None:
            session = ShellSession(
                session_id=cleaned,
                inherit_host_env=self._inherit_host_env,
                shell=self._shell,
            )
            self._sessions[cleaned] = session

        if not session.is_alive:
            effective = merge_environment_config(self._base_config, config)
            session.start(effective)
        return session

    def execute(
        self,
        request: ExecutionRequest | str,
        *,
        session_id: str = "default",
        config: EnvironmentConfig | None = None,
    ) -> ExecutionResult:
        """在指定会话中执行命令。"""
        exec_request = ExecutionRequest(command=request) if isinstance(request, str) else request
        session = self.get_or_create(session_id, config=config)
        return session.execute(exec_request)

    def reset(self, session_id: str = "default") -> None:
        """重置指定会话（若不存在则忽略）。"""
        session = self._sessions.get(session_id)
        if session is not None:
            session.reset()

    def close(self, session_id: str) -> None:
        """关闭并移除指定会话。"""
        session = self._sessions.pop(session_id, None)
        if session is not None:
            session.close()

    def close_all(self) -> None:
        """幂等关闭全部会话。"""
        for session in list(self._sessions.values()):
            with contextlib.suppress(Exception):
                session.close()
        self._sessions.clear()

    def __enter__(self) -> "ShellSessionManager":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close_all()


class SessionLocalEnvironment:
    """将 ShellSessionManager 适配为统一 ExecutionEnvironment 协议的有状态本机环境。"""

    is_stateful: bool = True
    handles_setup_commands: bool = True

    def __init__(
        self,
        *,
        name: str = "session",
        inherit_host_env: bool = True,
        shell: str = "bash",
        default_session_id: str = "default",
    ) -> None:
        cleaned_name = name.strip()
        cleaned_shell = shell.strip()
        cleaned_default = default_session_id.strip()
        if not cleaned_name:
            raise ValueError("Environment name must be non-empty.")
        if not cleaned_shell:
            raise ValueError("shell must be non-empty.")
        if not cleaned_default:
            raise ValueError("default_session_id must be non-empty.")

        self._name = cleaned_name
        self._default_inherit_host_env = inherit_host_env
        self._shell = cleaned_shell
        self._default_session_id = cleaned_default
        self._started = False
        self._config: EnvironmentConfig | None = None
        self._workspace: Path | None = None
        self._sessions: ShellSessionManager | None = None

    @property
    def name(self) -> str:
        """返回环境名称标识。"""
        return self._name

    @property
    def is_started(self) -> bool:
        """返回环境是否已启动。"""
        return self._started

    @property
    def workspace(self) -> Path | None:
        """返回启动时锁定的工作区路径。"""
        return self._workspace

    @property
    def sessions(self) -> ShellSessionManager | None:
        """返回底层多会话管理器（未启动时为 None）。"""
        return self._sessions

    @property
    def session_ids(self) -> tuple[str, ...]:
        """返回当前环境下的全部会话 ID。"""
        return self._sessions.session_ids if self._sessions is not None else ()

    def start(self, config: EnvironmentConfig) -> None:
        """校验工作区、创建会话管理器并立即拉起默认常驻会话。"""
        resolved_workspace: Path | None = None
        if config.workspace is not None:
            candidate = config.workspace.expanduser().resolve()
            if not candidate.exists() or not candidate.is_dir():
                raise SandboxEnvironmentError(
                    f"Workspace directory does not exist or is not a directory: {candidate}"
                )
            resolved_workspace = candidate

        inherit_option = config.options.get("inherit_host_env")
        inherit_host_env = (
            inherit_option if isinstance(inherit_option, bool) else self._default_inherit_host_env
        )
        manager = ShellSessionManager(
            base_config=config,
            inherit_host_env=inherit_host_env,
            shell=self._shell,
        )
        manager.get_or_create(self._default_session_id, config=config)

        self._sessions = manager
        self._config = config
        self._workspace = resolved_workspace
        self._started = True

    def execute_in_session(
        self,
        request: ExecutionRequest,
        *,
        session_id: str,
    ) -> ExecutionResult:
        """在指定命名会话中执行命令并返回统一标注 environment 的结果。"""
        if not self._started or self._sessions is None:
            raise SandboxEnvironmentError(
                f"Environment '{self._name}' must be started before execute()."
            )
        result = self._sessions.execute(request, session_id=session_id, config=self._config)
        return replace(result, environment=self._name)

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在默认有状态会话中执行命令。"""
        return self.execute_in_session(request, session_id=self._default_session_id)

    def reset_session(self, session_id: str | None = None) -> None:
        """重置指定或默认会话。"""
        if self._sessions is None:
            return
        self._sessions.reset(session_id or self._default_session_id)

    def close_session(self, session_id: str | None = None) -> None:
        """关闭指定或默认会话。"""
        if self._sessions is None:
            return
        self._sessions.close(session_id or self._default_session_id)

    def close(self) -> None:
        """幂等关闭全部有状态会话并重置启动状态。"""
        if self._sessions is not None:
            self._sessions.close_all()
        self._sessions = None
        self._config = None
        self._workspace = None
        self._started = False
