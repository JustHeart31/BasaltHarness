"""Docker 容器沙箱执行环境（DockerEnvironment）：支持 Docker SDK 与零依赖 CLI 双后端。

面向阶段一容器级隔离：将工作区绑定挂载进容器、默认禁网与降权并施加资源限额，
同时支持通过 `runtime` 选项平滑切换 gVisor（`runsc`）或 Kata Containers。
"""

from __future__ import annotations

import contextlib
import importlib
import os
import posixpath
import re
import signal
import struct
import subprocess
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Literal, Protocol, TypeAlias

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
)
from basalt_harness.sandbox.local import build_sanitized_env

DockerBackendMode: TypeAlias = Literal["auto", "sdk", "cli"]

_VALID_BACKEND_MODES: frozenset[str] = frozenset({"auto", "sdk", "cli"})
_MEMORY_LIMIT_RE = re.compile(r"^[1-9]\d*(?:[bkmgBKMG])?$")
_CONTAINER_PREFIX_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")
_KEEPALIVE_SCRIPT = "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done"


def _freeze_str_mapping(mapping: Mapping[str, str], *, field_name: str) -> Mapping[str, str]:
    """校验字符串键值并冻结为只读映射。"""
    cleaned: dict[str, str] = {}
    for key, value in mapping.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"{field_name} keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"{field_name} value for '{key}' must be a string")
        cleaned[key] = value
    return MappingProxyType(cleaned)


def _normalize_container_path(raw_path: str, *, field_name: str) -> str:
    """校验并规范化容器内绝对 POSIX 路径。"""
    cleaned = raw_path.strip()
    if not cleaned or not cleaned.startswith("/"):
        raise ValueError(f"{field_name} must be an absolute POSIX path starting with '/'")
    normalized = posixpath.normpath(cleaned)
    return "/" if normalized == "//" else normalized


def _parse_memory_limit_bytes(limit: str) -> int:
    """将 Docker 内存限制字符串（如 `512m`、`1g`）换算为字节数。"""
    cleaned = limit.strip().lower()
    if not _MEMORY_LIMIT_RE.match(cleaned):
        raise ValueError(f"Invalid memory_limit '{limit}': expected e.g. '512m' or '1g'")
    unit = cleaned[-1]
    multipliers = {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}
    if unit in multipliers:
        return int(cleaned[:-1]) * multipliers[unit]
    return int(cleaned)


@dataclass(frozen=True, slots=True)
class DockerSandboxConfig:
    """Docker 容器沙箱配置：集中管理镜像、挂载点、资源配额与安全降权参数。"""

    image: str = "python:3.12-slim"
    container_workdir: str = "/workspace"
    shell: str = "sh"
    memory_limit: str | None = "512m"
    cpus: float | None = 1.0
    pids_limit: int | None = 128
    read_only_rootfs: bool = True
    tmpfs_size: str = "64m"
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    user: str | None = None
    runtime: str | None = None
    backend: DockerBackendMode = "auto"
    docker_bin: str = "docker"
    container_name_prefix: str = "basalt-sandbox"
    extra_labels: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.image, str) or not self.image.strip():
            raise ValueError("image must be a non-empty string")
        object.__setattr__(self, "image", self.image.strip())

        normalized_workdir = _normalize_container_path(
            self.container_workdir, field_name="container_workdir"
        )
        object.__setattr__(self, "container_workdir", normalized_workdir)

        if not isinstance(self.shell, str) or not self.shell.strip():
            raise ValueError("shell must be a non-empty string")
        object.__setattr__(self, "shell", self.shell.strip())

        if self.memory_limit is not None:
            if not isinstance(self.memory_limit, str) or not _MEMORY_LIMIT_RE.match(
                self.memory_limit.strip()
            ):
                raise ValueError(
                    f"Invalid memory_limit '{self.memory_limit}': expected e.g. '512m' or '1g'"
                )
            object.__setattr__(self, "memory_limit", self.memory_limit.strip())

        if self.cpus is not None:
            if isinstance(self.cpus, bool) or not isinstance(self.cpus, (int, float)):
                raise ValueError("cpus must be a positive number or None")
            if self.cpus <= 0:
                raise ValueError("cpus must be positive or None")
            object.__setattr__(self, "cpus", float(self.cpus))

        if self.pids_limit is not None and (
            isinstance(self.pids_limit, bool)
            or not isinstance(self.pids_limit, int)
            or self.pids_limit <= 0
        ):
            raise ValueError("pids_limit must be a positive integer or None")

        if not isinstance(self.tmpfs_size, str) or not _MEMORY_LIMIT_RE.match(
            self.tmpfs_size.strip()
        ):
            raise ValueError(f"Invalid tmpfs_size '{self.tmpfs_size}': expected e.g. '64m'")
        object.__setattr__(self, "tmpfs_size", self.tmpfs_size.strip())

        if self.user is not None:
            if not isinstance(self.user, str) or not self.user.strip():
                raise ValueError("user must be a non-empty string or None")
            object.__setattr__(self, "user", self.user.strip())

        if self.runtime is not None:
            if not isinstance(self.runtime, str) or not self.runtime.strip():
                raise ValueError("runtime must be a non-empty string or None")
            object.__setattr__(self, "runtime", self.runtime.strip())

        if self.backend not in _VALID_BACKEND_MODES:
            raise ValueError(f"backend must be one of {sorted(_VALID_BACKEND_MODES)}")

        if not isinstance(self.docker_bin, str) or not self.docker_bin.strip():
            raise ValueError("docker_bin must be a non-empty string")
        object.__setattr__(self, "docker_bin", self.docker_bin.strip())

        if not _CONTAINER_PREFIX_RE.match(self.container_name_prefix):
            raise ValueError("container_name_prefix must match ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")

        object.__setattr__(
            self,
            "extra_labels",
            _freeze_str_mapping(self.extra_labels, field_name="extra_labels"),
        )

    def with_environment_options(self, options: Mapping[str, Any]) -> DockerSandboxConfig:
        """从 `EnvironmentConfig.options` 合并受支持的 Docker 专属覆盖项。"""
        if not options:
            return self

        updates: dict[str, Any] = {}
        str_fields = ("image", "container_workdir", "shell", "tmpfs_size", "docker_bin")
        for key in str_fields:
            if key in options and options[key] is not None:
                val = options[key]
                if not isinstance(val, str):
                    raise ValueError(f"Docker option '{key}' must be a string")
                updates[key] = val

        opt_str_fields = ("memory_limit", "user", "runtime")
        for key in opt_str_fields:
            if key in options:
                val = options[key]
                if val is not None and not isinstance(val, str):
                    raise ValueError(f"Docker option '{key}' must be a string or None")
                updates[key] = val

        bool_fields = ("read_only_rootfs", "drop_all_capabilities", "no_new_privileges")
        for key in bool_fields:
            if key in options and options[key] is not None:
                val = options[key]
                if not isinstance(val, bool):
                    raise ValueError(f"Docker option '{key}' must be a boolean")
                updates[key] = val

        if "cpus" in options:
            val = options["cpus"]
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                raise ValueError("Docker option 'cpus' must be a number or None")
            updates["cpus"] = val

        if "pids_limit" in options:
            val = options["pids_limit"]
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                raise ValueError("Docker option 'pids_limit' must be an integer or None")
            updates["pids_limit"] = val

        if "backend" in options and options["backend"] is not None:
            val = options["backend"]
            if val not in _VALID_BACKEND_MODES:
                raise ValueError(
                    f"Docker option 'backend' must be one of {sorted(_VALID_BACKEND_MODES)}"
                )
            updates["backend"] = val

        if not updates:
            return self
        return replace(self, **updates)


@dataclass(frozen=True, slots=True)
class ContainerSpec:
    """传递给具体 Docker 后端（SDK / CLI）的不可变容器创建规格。"""

    container_name: str
    image: str
    workdir: str
    command: tuple[str, ...]
    workspace_host_path: Path | None = None
    read_only_workspace: bool = False
    allow_network: bool = False
    env: Mapping[str, str] = field(default_factory=dict)
    memory_limit: str | None = "512m"
    cpus: float | None = 1.0
    pids_limit: int | None = 128
    read_only_rootfs: bool = True
    tmpfs_size: str = "64m"
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    user: str | None = None
    runtime: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DockerExecResult:
    """Docker 后端单次容器内命令执行的标准化结果。"""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class DockerBackend(Protocol):
    """Docker 底层驱动协议：隔离 SDK、CLI 与离线测试桩。"""

    @property
    def backend_name(self) -> str:
        """返回后端标识（如 `sdk` 或 `cli`）。"""
        ...

    def create_and_start(self, spec: ContainerSpec) -> str:
        """按规格创建并启动长驻容器，返回容器 ID。"""
        ...

    def exec_command(
        self,
        container_id: str,
        command: Sequence[str],
        *,
        workdir: str,
        env: Mapping[str, str],
        stdin: str | None,
        timeout: float,
    ) -> DockerExecResult:
        """在运行中的容器内执行命令并返回 stdout、stderr、退出码与超时状态。"""
        ...

    def remove_container(self, container_id: str, *, force: bool = True) -> None:
        """幂等移除容器；容器已不存在时不得抛错。"""
        ...


def _build_docker_run_argv(docker_bin: str, spec: ContainerSpec) -> list[str]:
    """根据 ContainerSpec 组装确定性的 `docker run -d` 命令行参数。"""
    argv: list[str] = [
        docker_bin,
        "run",
        "-d",
        "--init",
        "--name",
        spec.container_name,
        "--workdir",
        spec.workdir,
    ]
    if not spec.allow_network:
        argv.extend(["--network", "none"])
    if spec.workspace_host_path is not None:
        mode = "ro" if spec.read_only_workspace else "rw"
        argv.extend(["--volume", f"{spec.workspace_host_path}:{spec.workdir}:{mode}"])
    if spec.read_only_rootfs:
        argv.append("--read-only")
        argv.extend(["--tmpfs", f"/tmp:rw,noexec,nosuid,size={spec.tmpfs_size}"])
    if spec.drop_all_capabilities:
        argv.extend(["--cap-drop", "ALL"])
    if spec.no_new_privileges:
        argv.extend(["--security-opt", "no-new-privileges:true"])
    if spec.memory_limit is not None:
        argv.extend(["--memory", spec.memory_limit])
    if spec.cpus is not None:
        argv.extend(["--cpus", f"{spec.cpus:g}"])
    if spec.pids_limit is not None:
        argv.extend(["--pids-limit", str(spec.pids_limit)])
    if spec.user is not None:
        argv.extend(["--user", spec.user])
    if spec.runtime is not None:
        argv.extend(["--runtime", spec.runtime])
    for key, value in sorted(spec.labels.items()):
        argv.extend(["--label", f"{key}={value}"])
    for key, value in sorted(spec.env.items()):
        argv.extend(["-e", f"{key}={value}"])
    argv.extend(["--entrypoint", ""])
    argv.append(spec.image)
    argv.extend(spec.command)
    return argv


def _build_docker_exec_argv(
    docker_bin: str,
    container_id: str,
    command: Sequence[str],
    *,
    workdir: str,
    env: Mapping[str, str],
    has_stdin: bool,
) -> list[str]:
    """组装 `docker exec` 命令行参数。"""
    argv: list[str] = [docker_bin, "exec"]
    if has_stdin:
        argv.append("-i")
    argv.extend(["-w", workdir])
    for key, value in sorted(env.items()):
        argv.extend(["-e", f"{key}={value}"])
    argv.append(container_id)
    argv.extend(command)
    return argv


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """强杀子进程组，避免超时或中断时残留孤儿进程。"""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()


class DockerCLIBackend:
    """零外部依赖的 Docker CLI 驱动：通过标准库 `subprocess` 调用 `docker`。"""

    def __init__(self, *, docker_bin: str = "docker", control_timeout: float = 60.0) -> None:
        if not docker_bin.strip():
            raise ValueError("docker_bin must be non-empty")
        if control_timeout <= 0:
            raise ValueError("control_timeout must be positive")
        self._docker_bin = docker_bin.strip()
        self._control_timeout = control_timeout

    @property
    def backend_name(self) -> str:
        """返回后端标识 `cli`。"""
        return "cli"

    def _run_control(self, argv: Sequence[str]) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                list(argv),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._control_timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise SandboxEnvironmentError(
                f"Docker CLI '{self._docker_bin}' not found in PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxEnvironmentError(
                f"Docker control command timed out after {self._control_timeout}s: {' '.join(argv[:3])}"
            ) from exc
        except OSError as exc:
            raise SandboxEnvironmentError(f"Failed to invoke Docker CLI: {exc}") from exc

    def create_and_start(self, spec: ContainerSpec) -> str:
        """通过 `docker run -d` 创建并启动容器。"""
        argv = _build_docker_run_argv(self._docker_bin, spec)
        proc = self._run_control(argv)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
            raise SandboxEnvironmentError(f"Failed to start Docker container: {detail}")
        container_id = proc.stdout.strip().splitlines()[-1].strip() if proc.stdout.strip() else ""
        if not container_id:
            raise SandboxEnvironmentError("Docker did not return a container ID.")
        return container_id

    def exec_command(
        self,
        container_id: str,
        command: Sequence[str],
        *,
        workdir: str,
        env: Mapping[str, str],
        stdin: str | None,
        timeout: float,
    ) -> DockerExecResult:
        """通过 `docker exec` 在容器内执行单条命令，带超时与中断强杀保护。"""
        argv = _build_docker_exec_argv(
            self._docker_bin,
            container_id,
            command,
            workdir=workdir,
            env=env,
            has_stdin=(stdin is not None),
        )
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except FileNotFoundError as exc:
            raise SandboxEnvironmentError(
                f"Docker CLI '{self._docker_bin}' not found in PATH."
            ) from exc
        except OSError as exc:
            raise SandboxEnvironmentError(f"Failed to execute docker exec: {exc}") from exc

        try:
            stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
            return DockerExecResult(
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
            )
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            stdout, stderr = proc.communicate()
            return DockerExecResult(
                exit_code=-1,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
            )
        except BaseException:
            _terminate_process_group(proc)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError, ValueError):
                        stream.close()
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=5.0)
            raise

    def remove_container(self, container_id: str, *, force: bool = True) -> None:
        """通过 `docker rm [-f]` 幂等删除容器。"""
        argv = [self._docker_bin, "rm"]
        if force:
            argv.append("-f")
        argv.append(container_id)
        proc = self._run_control(argv)
        if proc.returncode == 0:
            return
        err_text = (proc.stderr or proc.stdout).lower()
        if "no such container" in err_text or "is already in progress" in err_text:
            return
        detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
        raise SandboxEnvironmentError(
            f"Failed to remove Docker container '{container_id}': {detail}"
        )


def _demux_docker_raw_frames(data: bytes) -> tuple[str, str]:
    """解析 Docker Engine 多路复用流帧（8 字节帧头：`stream_type, 0, 0, 0, size`）。"""
    stdout_chunks: list[bytes] = []
    stderr_chunks: list[bytes] = []
    offset = 0
    total = len(data)
    while offset + 8 <= total:
        stream_type, size = struct.unpack(">B3xI", data[offset : offset + 8])
        offset += 8
        payload = data[offset : offset + size]
        offset += size
        if stream_type == 1:
            stdout_chunks.append(payload)
        elif stream_type == 2:
            stderr_chunks.append(payload)
    stdout = b"".join(stdout_chunks).decode("utf-8", errors="replace")
    stderr = b"".join(stderr_chunks).decode("utf-8", errors="replace")
    return stdout, stderr


def _decode_demux_pair(raw: Any) -> tuple[str, str]:
    """将 Docker SDK `demux=True` 返回的 `(stdout_bytes, stderr_bytes)` 解码为文本。"""
    if isinstance(raw, tuple) and len(raw) == 2:
        out_b, err_b = raw
        out_s = (
            out_b.decode("utf-8", errors="replace")
            if isinstance(out_b, (bytes, bytearray))
            else (str(out_b) if out_b else "")
        )
        err_s = (
            err_b.decode("utf-8", errors="replace")
            if isinstance(err_b, (bytes, bytearray))
            else (str(err_b) if err_b else "")
        )
        return out_s, err_s
    if isinstance(raw, (bytes, bytearray)):
        return raw.decode("utf-8", errors="replace"), ""
    return (str(raw) if raw is not None else ""), ""


class DockerSDKBackend:
    """基于官方 Python `docker` SDK（可选依赖 `[docker]`）的容器驱动。"""

    def __init__(self, *, client: Any | None = None) -> None:
        self._client = client

    @property
    def backend_name(self) -> str:
        """返回后端标识 `sdk`。"""
        return "sdk"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            docker_mod = importlib.import_module("docker")
        except ImportError as exc:
            raise SandboxEnvironmentError(
                "Docker Python SDK is not installed. Install optional extra "
                '`pip install -e ".[docker]"` or use backend="cli".'
            ) from exc
        try:
            self._client = docker_mod.from_env()
        except Exception as exc:
            raise SandboxEnvironmentError(
                f"Failed to connect to Docker daemon via SDK: {exc}"
            ) from exc
        return self._client

    def create_and_start(self, spec: ContainerSpec) -> str:
        """通过 Docker SDK 创建并启动容器。"""
        client = self._get_client()
        create_kwargs: dict[str, Any] = {
            "image": spec.image,
            "name": spec.container_name,
            "command": list(spec.command),
            "entrypoint": "",
            "working_dir": spec.workdir,
            "environment": dict(spec.env),
            "labels": dict(spec.labels),
            "detach": True,
            "init": True,
            "network_disabled": not spec.allow_network,
            "read_only": spec.read_only_rootfs,
        }
        if spec.workspace_host_path is not None:
            create_kwargs["volumes"] = {
                str(spec.workspace_host_path): {
                    "bind": spec.workdir,
                    "mode": "ro" if spec.read_only_workspace else "rw",
                }
            }
        if spec.read_only_rootfs:
            create_kwargs["tmpfs"] = {"/tmp": f"rw,noexec,nosuid,size={spec.tmpfs_size}"}
        if spec.drop_all_capabilities:
            create_kwargs["cap_drop"] = ["ALL"]
        if spec.no_new_privileges:
            create_kwargs["security_opt"] = ["no-new-privileges:true"]
        if spec.memory_limit is not None:
            create_kwargs["mem_limit"] = _parse_memory_limit_bytes(spec.memory_limit)
        if spec.cpus is not None:
            create_kwargs["nano_cpus"] = int(spec.cpus * 1_000_000_000)
        if spec.pids_limit is not None:
            create_kwargs["pids_limit"] = spec.pids_limit
        if spec.user is not None:
            create_kwargs["user"] = spec.user
        if spec.runtime is not None:
            create_kwargs["runtime"] = spec.runtime

        container: Any | None = None
        try:
            container = client.containers.create(**create_kwargs)
            container.start()
            container_id = str(getattr(container, "id", "") or "")
            if not container_id:
                raise SandboxEnvironmentError("Docker SDK returned an empty container ID.")
            return container_id
        except SandboxEnvironmentError:
            raise
        except Exception as exc:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.remove(force=True)
            raise SandboxEnvironmentError(
                f"Failed to start Docker container via SDK: {exc}"
            ) from exc

    def exec_command(
        self,
        container_id: str,
        command: Sequence[str],
        *,
        workdir: str,
        env: Mapping[str, str],
        stdin: str | None,
        timeout: float,
    ) -> DockerExecResult:
        """通过 Docker SDK low-level `exec_create`/`exec_start` 执行命令并支持超时。"""
        client = self._get_client()
        api = client.api
        try:
            exec_meta = api.exec_create(
                container_id,
                cmd=list(command),
                stdout=True,
                stderr=True,
                stdin=(stdin is not None),
                tty=False,
                workdir=workdir,
                environment=dict(env) if env else None,
            )
            exec_id = str(exec_meta["Id"])
        except Exception as exc:
            raise SandboxEnvironmentError(
                f"Failed to create Docker exec in '{container_id}': {exc}"
            ) from exc

        result_box: list[DockerExecResult] = []
        error_box: list[Exception] = []

        def _worker() -> None:
            try:
                if stdin is not None:
                    sock = api.exec_start(exec_id, detach=False, tty=False, socket=True)
                    raw_sock = getattr(sock, "_sock", sock)
                    try:
                        raw_sock.sendall(stdin.encode("utf-8"))
                        with contextlib.suppress(OSError):
                            raw_sock.shutdown(1)  # SHUT_WR
                        chunks: list[bytes] = []
                        while True:
                            chunk = raw_sock.recv(8192)
                            if not chunk:
                                break
                            chunks.append(chunk)
                    finally:
                        with contextlib.suppress(Exception):
                            sock.close()
                    stdout, stderr = _demux_docker_raw_frames(b"".join(chunks))
                else:
                    raw_output = api.exec_start(exec_id, detach=False, tty=False, demux=True)
                    stdout, stderr = _decode_demux_pair(raw_output)

                inspected = api.exec_inspect(exec_id)
                exit_code = inspected.get("ExitCode")
                code_int = int(exit_code) if isinstance(exit_code, int) else 0
                result_box.append(
                    DockerExecResult(
                        exit_code=code_int,
                        stdout=stdout,
                        stderr=stderr,
                        timed_out=False,
                    )
                )
            except Exception as exc:
                error_box.append(exc)

        thread = threading.Thread(target=_worker, name="basalt-docker-exec", daemon=True)
        thread.start()
        thread.join(timeout=timeout)
        if thread.is_alive():
            return DockerExecResult(exit_code=-1, stdout="", stderr="", timed_out=True)
        if error_box:
            raise SandboxEnvironmentError(
                f"Docker exec failed in '{container_id}': {error_box[0]}"
            ) from error_box[0]
        if not result_box:
            raise SandboxEnvironmentError(f"Docker exec in '{container_id}' returned no result.")
        return result_box[0]

    def remove_container(self, container_id: str, *, force: bool = True) -> None:
        """通过 Docker SDK 幂等强制删除容器。"""
        client = self._get_client()
        try:
            container = client.containers.get(container_id)
            container.remove(force=force)
        except Exception as exc:
            err_name = type(exc).__name__.lower()
            err_msg = str(exc).lower()
            if "notfound" in err_name or "no such container" in err_msg or "404" in err_msg:
                return
            raise SandboxEnvironmentError(
                f"Failed to remove Docker container '{container_id}' via SDK: {exc}"
            ) from exc


def _resolve_backend(
    config: DockerSandboxConfig,
    injected: DockerBackend | None,
) -> DockerBackend:
    """按注入实例或配置模式解析实际 Docker 后端（`auto` 优先 SDK，未安装则回退 CLI）。"""
    if injected is not None:
        return injected
    if config.backend == "cli":
        return DockerCLIBackend(docker_bin=config.docker_bin)
    if config.backend == "sdk":
        return DockerSDKBackend()
    # auto: 优先使用已安装的 docker Python SDK，否则无痛回退到标准库 CLI
    try:
        importlib.import_module("docker")
    except ImportError:
        return DockerCLIBackend(docker_bin=config.docker_bin)
    return DockerSDKBackend()


class DockerEnvironment:
    """基于 Docker 容器的 `ExecutionEnvironment` 实现。

    - 生命周期：`start()` 拉起长驻隔离容器；`execute()` 通过 `exec` 在容器内执行单条命令；
      `close()` 幂等 `rm -f` 回收容器。
    - 安全边界：默认禁网（`allow_network=False`）、只读根文件系统 + `tmpfs /tmp`、
      丢弃全部 capabilities、`no-new-privileges`、CPU/内存/PIDs 限额，且不继承宿主机敏感环境变量。
    - 生产增强：可通过 `DockerSandboxConfig(runtime="runsc")` 或 `options={"runtime": "runsc"}`
      切换到 gVisor 等强隔离 OCI 运行时。
    """

    is_stateful: bool = False

    def __init__(
        self,
        docker_config: DockerSandboxConfig | None = None,
        *,
        name: str = "docker",
        backend: DockerBackend | None = None,
    ) -> None:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Environment name must be non-empty.")
        self._name = cleaned_name
        self._base_docker_config = (
            docker_config if docker_config is not None else DockerSandboxConfig()
        )
        self._injected_backend = backend
        self._backend: DockerBackend | None = None
        self._effective_docker_config: DockerSandboxConfig | None = None
        self._config: EnvironmentConfig | None = None
        self._workspace: Path | None = None
        self._container_id: str | None = None
        self._started = False

    @property
    def name(self) -> str:
        """返回环境名称标识。"""
        return self._name

    @property
    def is_started(self) -> bool:
        """返回容器沙箱是否已启动就绪。"""
        return self._started

    @property
    def container_id(self) -> str | None:
        """返回当前运行中的容器 ID；未启动或已关闭时为 None。"""
        return self._container_id

    @property
    def workspace(self) -> Path | None:
        """返回宿主机工作区根目录绝对路径。"""
        return self._workspace

    @property
    def container_workdir(self) -> str:
        """返回容器内工作区挂载目录路径（默认 `/workspace`）。"""
        cfg = self._effective_docker_config or self._base_docker_config
        return cfg.container_workdir

    @property
    def docker_config(self) -> DockerSandboxConfig:
        """返回当前生效（或基础）的 DockerSandboxConfig。"""
        return self._effective_docker_config or self._base_docker_config

    def start(self, config: EnvironmentConfig) -> None:
        """校验工作区、合并选项并创建启动隔离容器；失败时 fail-closed 清理。"""
        if self._started:
            return

        resolved_workspace: Path | None = None
        if config.workspace is not None:
            candidate = config.workspace.expanduser().resolve()
            if not candidate.exists() or not candidate.is_dir():
                raise SandboxEnvironmentError(
                    f"Workspace directory does not exist or is not a directory: {candidate}"
                )
            resolved_workspace = candidate

        try:
            effective_docker = self._base_docker_config.with_environment_options(config.options)
        except ValueError as exc:
            raise SandboxEnvironmentError(f"Invalid Docker environment options: {exc}") from exc

        backend = _resolve_backend(effective_docker, self._injected_backend)
        # 容器内不继承宿主机进程环境变量，仅注入显式配置的 env，防止宿主机密钥泄漏
        container_env = build_sanitized_env(config.env, inherit_host_env=False, host_env={})
        labels = {
            "basalt.managed": "true",
            "basalt.environment": self._name,
            **dict(effective_docker.extra_labels),
        }
        container_name = f"{effective_docker.container_name_prefix}-{uuid.uuid4().hex[:12]}"
        spec = ContainerSpec(
            container_name=container_name,
            image=effective_docker.image,
            workdir=effective_docker.container_workdir,
            command=(effective_docker.shell, "-c", _KEEPALIVE_SCRIPT),
            workspace_host_path=resolved_workspace,
            read_only_workspace=config.read_only_workspace,
            allow_network=config.allow_network,
            env=container_env,
            memory_limit=effective_docker.memory_limit,
            cpus=effective_docker.cpus,
            pids_limit=effective_docker.pids_limit,
            read_only_rootfs=effective_docker.read_only_rootfs,
            tmpfs_size=effective_docker.tmpfs_size,
            drop_all_capabilities=effective_docker.drop_all_capabilities,
            no_new_privileges=effective_docker.no_new_privileges,
            user=effective_docker.user,
            runtime=effective_docker.runtime,
            labels=labels,
        )

        container_id = backend.create_and_start(spec)
        self._backend = backend
        self._effective_docker_config = effective_docker
        self._config = config
        self._workspace = resolved_workspace
        self._container_id = container_id
        self._started = True

    def _resolve_container_cwd(self, request_cwd: str | None) -> tuple[str | None, str | None]:
        """将请求的工作目录映射并约束到容器工作区边界内。"""
        base = self.container_workdir
        if request_cwd is None or not request_cwd.strip():
            return base, None

        cleaned = request_cwd.strip()
        # 兼容调用方传入宿主机工作区子路径：自动映射为容器内相对路径
        if self._workspace is not None and cleaned.startswith("/"):
            host_candidate = Path(cleaned)
            with contextlib.suppress(OSError):
                resolved_host = host_candidate.resolve()
                if resolved_host.is_relative_to(self._workspace):
                    rel = resolved_host.relative_to(self._workspace).as_posix()
                    cleaned = "." if rel == "." else rel

        if cleaned.startswith("/"):
            candidate = posixpath.normpath(cleaned)
        else:
            candidate = posixpath.normpath(posixpath.join(base, cleaned))

        base_posix = PurePosixPath(base)
        cand_posix = PurePosixPath(candidate)
        if not cand_posix.is_relative_to(base_posix):
            return (
                None,
                f"Permission denied: cwd '{request_cwd}' escapes container workspace '{base}'.",
            )
        return candidate, None

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在已启动的隔离容器中执行单条命令并返回统一 ExecutionResult。"""
        if (
            not self._started
            or self._config is None
            or self._backend is None
            or self._effective_docker_config is None
            or self._container_id is None
        ):
            raise SandboxEnvironmentError(
                f"Environment '{self._name}' must be started before execute()."
            )

        started_at = time.perf_counter()
        target_workdir, cwd_error = self._resolve_container_cwd(request.cwd)
        if cwd_error is not None or target_workdir is None:
            return ExecutionResult(
                exit_code=1,
                stderr=cwd_error or "Invalid container working directory.",
                elapsed_seconds=time.perf_counter() - started_at,
                environment=self._name,
            )

        exec_env = build_sanitized_env(
            self._config.env,
            inherit_host_env=False,
            host_env={},
            extra_env=request.env,
        )
        timeout = request.timeout if request.timeout is not None else self._config.default_timeout
        shell = self._effective_docker_config.shell

        exec_res = self._backend.exec_command(
            self._container_id,
            (shell, "-c", request.command),
            workdir=target_workdir,
            env=exec_env,
            stdin=request.stdin,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - started_at
        metadata: dict[str, Any] = {
            "container_id": self._container_id,
            "image": self._effective_docker_config.image,
            "workdir": target_workdir,
            "backend": self._backend.backend_name,
            "allow_network": self._config.allow_network,
            "read_only_workspace": self._config.read_only_workspace,
        }
        if self._effective_docker_config.runtime is not None:
            metadata["runtime"] = self._effective_docker_config.runtime

        return ExecutionResult(
            exit_code=exec_res.exit_code,
            stdout=exec_res.stdout,
            stderr=exec_res.stderr,
            timed_out=exec_res.timed_out,
            elapsed_seconds=elapsed,
            environment=self._name,
            metadata=metadata,
        )

    def close(self) -> None:
        """幂等停止并强制移除容器，释放所有状态。"""
        container_id = self._container_id
        backend = self._backend
        try:
            if container_id is not None and backend is not None:
                backend.remove_container(container_id, force=True)
        finally:
            self._started = False
            self._container_id = None
            self._config = None
            self._workspace = None
            self._effective_docker_config = None
            self._backend = None
