"""OCI Runtime / runc 容器沙箱后端（RuncEnvironment）。

面向阶段二学习与实践：脱离 Docker Daemon，直接构造 OCI Runtime Spec（`config.json`）
与临时 Bundle 目录，通过 `runc create -> start -> exec -> kill -> delete` 生命周期
与 Linux namespaces、mounts、cgroups、capabilities、no_new_privs 及 seccomp 交互。
"""

from __future__ import annotations

import contextlib
import json
import os
import posixpath
import re
import shutil
import signal
import subprocess
import tempfile
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
)
from basalt_harness.sandbox.docker import (
    _normalize_container_path,
    _parse_memory_limit_bytes,
)
from basalt_harness.sandbox.local import build_sanitized_env

_CONTAINER_ID_PREFIX_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")
_MEMORY_LIMIT_RE = re.compile(r"^[1-9]\d*(?:[bkmgBKMG])?$")
_DEFAULT_PATH_ENV = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_KEEPALIVE_SCRIPT = "trap 'exit 0' TERM INT; while :; do sleep 3600 & wait $!; done"

# 标准 OCI 安全遮罩与只读内核路径（参考 OCI Runtime Spec 默认建议）
_DEFAULT_MASKED_PATHS: tuple[str, ...] = (
    "/proc/acpi",
    "/proc/asound",
    "/proc/kcore",
    "/proc/keys",
    "/proc/latency_stats",
    "/proc/timer_list",
    "/proc/timer_stats",
    "/proc/sched_debug",
    "/proc/scsi",
    "/sys/firmware",
)

_DEFAULT_READONLY_PATHS: tuple[str, ...] = (
    "/proc/bus",
    "/proc/fs",
    "/proc/irq",
    "/proc/sys",
    "/proc/sysrq-trigger",
)

# 默认 seccomp 黑名单：拦截明显高危内核级系统调用，同时保持跨架构与常见 CLI 兼容
_DEFAULT_BLOCKED_SYSCALLS: tuple[str, ...] = (
    "acct",
    "add_key",
    "bpf",
    "clock_adjtime",
    "clock_settime",
    "delete_module",
    "finit_module",
    "init_module",
    "kexec_file_load",
    "kexec_load",
    "keyctl",
    "mount",
    "open_by_handle_at",
    "perf_event_open",
    "pivot_root",
    "ptrace",
    "reboot",
    "request_key",
    "settimeofday",
    "swapoff",
    "swapon",
    "umount2",
    "unshare",
    "userfaultfd",
)


def build_default_seccomp_profile() -> dict[str, Any]:
    """构造最小高危 syscall 拦截型 OCI seccomp 配置（默认放行，高危系统调用返回 EPERM）。"""
    return {
        "defaultAction": "SCMP_ACT_ALLOW",
        "architectures": [
            "SCMP_ARCH_X86_64",
            "SCMP_ARCH_X86",
            "SCMP_ARCH_AARCH64",
        ],
        "syscalls": [
            {
                "names": list(_DEFAULT_BLOCKED_SYSCALLS),
                "action": "SCMP_ACT_ERRNO",
                "errnoRet": 1,  # EPERM
            }
        ],
    }


@dataclass(frozen=True, slots=True)
class RuncSandboxConfig:
    """OCI/runc 沙箱配置：控制 rootfs、rootless 映射、资源限额、capabilities 与 seccomp。"""

    rootfs: Path | None = None
    bundle_parent: Path | None = None
    state_root: Path | None = None
    runc_bin: str = "runc"
    container_workdir: str = "/workspace"
    shell: str = "sh"
    rootless: bool = True
    enable_cgroups: bool | None = None
    memory_limit: str | None = "512m"
    cpus: float | None = 1.0
    pids_limit: int | None = 128
    read_only_rootfs: bool = True
    tmpfs_size: str = "64m"
    drop_all_capabilities: bool = True
    no_new_privileges: bool = True
    enable_seccomp: bool = True
    uid: int = 0
    gid: int = 0
    host_uid: int | None = None
    host_gid: int | None = None
    container_id_prefix: str = "basalt-runc"

    def __post_init__(self) -> None:
        for path_field in ("rootfs", "bundle_parent", "state_root"):
            raw_path: object = getattr(self, path_field)
            if raw_path is not None and not isinstance(raw_path, Path):
                if not isinstance(raw_path, str):
                    raise ValueError(f"{path_field} must be a Path, path string, or None")
                object.__setattr__(self, path_field, Path(raw_path))

        if not isinstance(self.runc_bin, str) or not self.runc_bin.strip():
            raise ValueError("runc_bin must be a non-empty string")
        object.__setattr__(self, "runc_bin", self.runc_bin.strip())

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

        for name_key in ("uid", "gid"):
            val = getattr(self, name_key)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name_key} must be a non-negative integer")

        for opt_id in ("host_uid", "host_gid"):
            val = getattr(self, opt_id)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or val < 0):
                raise ValueError(f"{opt_id} must be a non-negative integer or None")

        if not _CONTAINER_ID_PREFIX_RE.match(self.container_id_prefix):
            raise ValueError("container_id_prefix must match ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,47}$")

    @property
    def effective_cgroups_enabled(self) -> bool:
        """返回是否启用 cgroup 资源限额（rootless 默认关闭，rootful 默认开启）。"""
        if self.enable_cgroups is not None:
            return self.enable_cgroups
        return not self.rootless

    def with_environment_options(self, options: Mapping[str, Any]) -> RuncSandboxConfig:
        """从 `EnvironmentConfig.options` 合并受支持的 runc 覆盖项。"""
        if not options:
            return self

        updates: dict[str, Any] = {}
        for path_key in ("rootfs", "bundle_parent", "state_root"):
            if path_key in options:
                val = options[path_key]
                if val is not None and not isinstance(val, (str, Path)):
                    raise ValueError(
                        f"runc option '{path_key}' must be a path string, Path, or None"
                    )
                updates[path_key] = Path(val) if isinstance(val, str) else val

        for str_key in ("runc_bin", "container_workdir", "shell", "tmpfs_size"):
            if str_key in options and options[str_key] is not None:
                val = options[str_key]
                if not isinstance(val, str):
                    raise ValueError(f"runc option '{str_key}' must be a string")
                updates[str_key] = val

        if "memory_limit" in options:
            val = options["memory_limit"]
            if val is not None and not isinstance(val, str):
                raise ValueError("runc option 'memory_limit' must be a string or None")
            updates["memory_limit"] = val

        for bool_key in (
            "rootless",
            "read_only_rootfs",
            "drop_all_capabilities",
            "no_new_privileges",
            "enable_seccomp",
        ):
            if bool_key in options and options[bool_key] is not None:
                val = options[bool_key]
                if not isinstance(val, bool):
                    raise ValueError(f"runc option '{bool_key}' must be a boolean")
                updates[bool_key] = val

        if "enable_cgroups" in options:
            val = options["enable_cgroups"]
            if val is not None and not isinstance(val, bool):
                raise ValueError("runc option 'enable_cgroups' must be a boolean or None")
            updates["enable_cgroups"] = val

        if "cpus" in options:
            val = options["cpus"]
            if val is not None and (isinstance(val, bool) or not isinstance(val, (int, float))):
                raise ValueError("runc option 'cpus' must be a number or None")
            updates["cpus"] = val

        if "pids_limit" in options:
            val = options["pids_limit"]
            if val is not None and (isinstance(val, bool) or not isinstance(val, int)):
                raise ValueError("runc option 'pids_limit' must be an integer or None")
            updates["pids_limit"] = val

        for int_key in ("uid", "gid"):
            if int_key in options and options[int_key] is not None:
                val = options[int_key]
                if isinstance(val, bool) or not isinstance(val, int):
                    raise ValueError(f"runc option '{int_key}' must be an integer")
                updates[int_key] = val

        if not updates:
            return self
        return replace(self, **updates)


def build_oci_spec(
    *,
    container_id: str,
    rootfs: Path,
    runc_config: RuncSandboxConfig,
    workspace: Path | None = None,
    read_only_workspace: bool = False,
    allow_network: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """根据沙箱配置构造完整的 OCI Runtime Spec (`config.json`) 字典。"""
    merged_env = {"PATH": _DEFAULT_PATH_ENV}
    if env:
        merged_env.update(env)
    env_list = [f"{k}={v}" for k, v in sorted(merged_env.items())]

    capabilities: dict[str, list[str]]
    if runc_config.drop_all_capabilities:
        capabilities = {
            "bounding": [],
            "effective": [],
            "inheritable": [],
            "permitted": [],
            "ambient": [],
        }
    else:
        minimal_caps = ["CAP_CHOWN", "CAP_DAC_OVERRIDE", "CAP_FOWNER", "CAP_SETGID", "CAP_SETUID"]
        capabilities = {
            "bounding": list(minimal_caps),
            "effective": list(minimal_caps),
            "inheritable": [],
            "permitted": list(minimal_caps),
            "ambient": [],
        }

    mounts: list[dict[str, Any]] = [
        {"destination": "/proc", "type": "proc", "source": "proc"},
        {
            "destination": "/dev",
            "type": "tmpfs",
            "source": "tmpfs",
            "options": ["nosuid", "strictatime", "mode=755", "size=65536k"],
        },
        {
            "destination": "/dev/pts",
            "type": "devpts",
            "source": "devpts",
            "options": ["nosuid", "noexec", "newinstance", "ptmxmode=0666", "mode=0620"],
        },
        {
            "destination": "/dev/shm",
            "type": "tmpfs",
            "source": "shm",
            "options": ["nosuid", "noexec", "nodev", "mode=1777", "size=65536k"],
        },
    ]

    if runc_config.rootless:
        mounts.append(
            {
                "destination": "/sys",
                "type": "none",
                "source": "/sys",
                "options": ["rbind", "nosuid", "noexec", "nodev", "ro"],
            }
        )
    else:
        mounts.append(
            {
                "destination": "/sys",
                "type": "sysfs",
                "source": "sysfs",
                "options": ["nosuid", "noexec", "nodev", "ro"],
            }
        )

    if runc_config.read_only_rootfs:
        mounts.append(
            {
                "destination": "/tmp",
                "type": "tmpfs",
                "source": "tmpfs",
                "options": [
                    "nosuid",
                    "nodev",
                    "noexec",
                    "rw",
                    f"size={runc_config.tmpfs_size}",
                ],
            }
        )

    if workspace is not None:
        mounts.append(
            {
                "destination": runc_config.container_workdir,
                "type": "bind",
                "source": str(workspace),
                "options": ["rbind", "ro" if read_only_workspace else "rw"],
            }
        )

    namespaces: list[dict[str, str]] = [
        {"type": "pid"},
        {"type": "ipc"},
        {"type": "uts"},
        {"type": "mount"},
    ]
    if not allow_network:
        namespaces.append({"type": "network"})
    if runc_config.rootless:
        namespaces.append({"type": "user"})

    linux_section: dict[str, Any] = {
        "namespaces": namespaces,
        "maskedPaths": list(_DEFAULT_MASKED_PATHS),
        "readonlyPaths": list(_DEFAULT_READONLY_PATHS),
    }

    if runc_config.rootless:
        effective_host_uid = (
            runc_config.host_uid if runc_config.host_uid is not None else os.getuid()
        )
        effective_host_gid = (
            runc_config.host_gid if runc_config.host_gid is not None else os.getgid()
        )
        linux_section["uidMappings"] = [
            {"containerID": runc_config.uid, "hostID": effective_host_uid, "size": 1}
        ]
        linux_section["gidMappings"] = [
            {"containerID": runc_config.gid, "hostID": effective_host_gid, "size": 1}
        ]

    if runc_config.effective_cgroups_enabled:
        resources: dict[str, Any] = {}
        if runc_config.memory_limit is not None:
            resources["memory"] = {"limit": _parse_memory_limit_bytes(runc_config.memory_limit)}
        if runc_config.pids_limit is not None:
            resources["pids"] = {"limit": runc_config.pids_limit}
        if runc_config.cpus is not None:
            period = 100_000
            resources["cpu"] = {
                "quota": max(1_000, int(runc_config.cpus * period)),
                "period": period,
            }
        if resources:
            linux_section["resources"] = resources

    if runc_config.enable_seccomp:
        linux_section["seccomp"] = build_default_seccomp_profile()

    return {
        "ociVersion": "1.0.2",
        "process": {
            "terminal": False,
            "user": {"uid": runc_config.uid, "gid": runc_config.gid},
            "args": [runc_config.shell, "-c", _KEEPALIVE_SCRIPT],
            "env": env_list,
            "cwd": runc_config.container_workdir,
            "capabilities": capabilities,
            "rlimits": [{"type": "RLIMIT_NOFILE", "hard": 1024, "soft": 1024}],
            "noNewPrivileges": runc_config.no_new_privileges,
        },
        "root": {
            "path": str(rootfs),
            "readonly": runc_config.read_only_rootfs,
        },
        "hostname": container_id,
        "mounts": mounts,
        "linux": linux_section,
    }


@dataclass(frozen=True, slots=True)
class RuncExecResult:
    """runc 单次容器内 `exec` 执行结果。"""

    exit_code: int
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


class RuncBackend(Protocol):
    """OCI `runc` 底层驱动协议：隔离真实二进制调用与离线测试桩。"""

    def create(
        self,
        container_id: str,
        bundle_dir: Path,
        *,
        state_root: Path | None,
        pid_file: Path,
    ) -> None:
        """执行 OCI `create`（创建容器命名空间与挂起 init 进程，不启动用户入口）。"""
        ...

    def start(self, container_id: str, *, state_root: Path | None) -> None:
        """执行 OCI `start`（释放 init 进程开始运行）。"""
        ...

    def exec_command(
        self,
        container_id: str,
        command: Sequence[str],
        *,
        state_root: Path | None,
        workdir: str,
        env: Mapping[str, str],
        stdin: str | None,
        timeout: float,
        uid: int,
        gid: int,
        no_new_privileges: bool,
    ) -> RuncExecResult:
        """通过 `runc exec` 在运行中容器内执行单条命令。"""
        ...

    def kill(
        self,
        container_id: str,
        *,
        signal_name: str = "SIGKILL",
        state_root: Path | None,
        all_procs: bool = True,
    ) -> None:
        """向容器发送信号（默认 `--all SIGKILL`）。"""
        ...

    def delete(
        self,
        container_id: str,
        *,
        state_root: Path | None,
        force: bool = True,
    ) -> None:
        """幂等删除容器状态（容器不存在时不报错）。"""
        ...


def _runc_base_argv(runc_bin: str, state_root: Path | None) -> list[str]:
    argv = [runc_bin]
    if state_root is not None:
        argv.extend(["--root", str(state_root)])
    return argv


def _build_runc_create_argv(
    runc_bin: str,
    container_id: str,
    bundle_dir: Path,
    *,
    state_root: Path | None,
    pid_file: Path,
) -> list[str]:
    return [
        *_runc_base_argv(runc_bin, state_root),
        "create",
        "--bundle",
        str(bundle_dir),
        "--pid-file",
        str(pid_file),
        container_id,
    ]


def _build_runc_start_argv(
    runc_bin: str,
    container_id: str,
    *,
    state_root: Path | None,
) -> list[str]:
    return [*_runc_base_argv(runc_bin, state_root), "start", container_id]


def _build_runc_exec_argv(
    runc_bin: str,
    container_id: str,
    command: Sequence[str],
    *,
    state_root: Path | None,
    workdir: str,
    env: Mapping[str, str],
    uid: int,
    gid: int,
    no_new_privileges: bool,
) -> list[str]:
    argv = [
        *_runc_base_argv(runc_bin, state_root),
        "exec",
        "--cwd",
        workdir,
        "--user",
        f"{uid}:{gid}",
    ]
    if no_new_privileges:
        argv.append("--no-new-privs")
    for key, value in sorted(env.items()):
        argv.extend(["-e", f"{key}={value}"])
    argv.append(container_id)
    argv.extend(command)
    return argv


def _build_runc_kill_argv(
    runc_bin: str,
    container_id: str,
    *,
    signal_name: str,
    state_root: Path | None,
    all_procs: bool,
) -> list[str]:
    argv = [*_runc_base_argv(runc_bin, state_root), "kill"]
    if all_procs:
        argv.append("--all")
    argv.extend([container_id, signal_name])
    return argv


def _build_runc_delete_argv(
    runc_bin: str,
    container_id: str,
    *,
    state_root: Path | None,
    force: bool,
) -> list[str]:
    argv = [*_runc_base_argv(runc_bin, state_root), "delete"]
    if force:
        argv.append("--force")
    argv.append(container_id)
    return argv


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    """强杀子进程组，防止超时或中断留下孤儿进程。"""
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()


class RuncCLIBackend:
    """零外部依赖的 `runc` CLI 驱动：直接调用宿主机 `runc` 二进制完成 OCI 生命周期管理。"""

    def __init__(self, *, runc_bin: str = "runc", control_timeout: float = 30.0) -> None:
        if not runc_bin.strip():
            raise ValueError("runc_bin must be non-empty")
        if control_timeout <= 0:
            raise ValueError("control_timeout must be positive")
        self._runc_bin = runc_bin.strip()
        self._control_timeout = control_timeout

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
                f"runc binary '{self._runc_bin}' not found in PATH."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise SandboxEnvironmentError(
                f"runc control command timed out after {self._control_timeout}s: {' '.join(argv[:3])}"
            ) from exc
        except OSError as exc:
            raise SandboxEnvironmentError(f"Failed to invoke runc: {exc}") from exc

    def create(
        self,
        container_id: str,
        bundle_dir: Path,
        *,
        state_root: Path | None,
        pid_file: Path,
    ) -> None:
        argv = _build_runc_create_argv(
            self._runc_bin,
            container_id,
            bundle_dir,
            state_root=state_root,
            pid_file=pid_file,
        )
        proc = self._run_control(argv)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
            raise SandboxEnvironmentError(f"runc create failed for '{container_id}': {detail}")

    def start(self, container_id: str, *, state_root: Path | None) -> None:
        argv = _build_runc_start_argv(self._runc_bin, container_id, state_root=state_root)
        proc = self._run_control(argv)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
            raise SandboxEnvironmentError(f"runc start failed for '{container_id}': {detail}")

    def exec_command(
        self,
        container_id: str,
        command: Sequence[str],
        *,
        state_root: Path | None,
        workdir: str,
        env: Mapping[str, str],
        stdin: str | None,
        timeout: float,
        uid: int,
        gid: int,
        no_new_privileges: bool,
    ) -> RuncExecResult:
        argv = _build_runc_exec_argv(
            self._runc_bin,
            container_id,
            command,
            state_root=state_root,
            workdir=workdir,
            env=env,
            uid=uid,
            gid=gid,
            no_new_privileges=no_new_privileges,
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
                f"runc binary '{self._runc_bin}' not found in PATH."
            ) from exc
        except OSError as exc:
            raise SandboxEnvironmentError(f"Failed to execute runc exec: {exc}") from exc

        try:
            stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
            return RuncExecResult(
                exit_code=proc.returncode,
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
            )
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc)
            stdout, stderr = proc.communicate()
            return RuncExecResult(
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

    def kill(
        self,
        container_id: str,
        *,
        signal_name: str = "SIGKILL",
        state_root: Path | None,
        all_procs: bool = True,
    ) -> None:
        argv = _build_runc_kill_argv(
            self._runc_bin,
            container_id,
            signal_name=signal_name,
            state_root=state_root,
            all_procs=all_procs,
        )
        proc = self._run_control(argv)
        if proc.returncode == 0:
            return
        err = (proc.stderr or proc.stdout).lower()
        if "does not exist" in err or "not running" in err or "container not running" in err:
            return
        detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
        raise SandboxEnvironmentError(f"runc kill failed for '{container_id}': {detail}")

    def delete(
        self,
        container_id: str,
        *,
        state_root: Path | None,
        force: bool = True,
    ) -> None:
        argv = _build_runc_delete_argv(
            self._runc_bin,
            container_id,
            state_root=state_root,
            force=force,
        )
        proc = self._run_control(argv)
        if proc.returncode == 0:
            return
        err = (proc.stderr or proc.stdout).lower()
        if "does not exist" in err or "not exist" in err:
            return
        detail = (proc.stderr or proc.stdout).strip() or f"exit_code={proc.returncode}"
        raise SandboxEnvironmentError(f"runc delete failed for '{container_id}': {detail}")


class RuncEnvironment:
    """基于 OCI Bundle 与 `runc` 的 `ExecutionEnvironment` 实现。

    - 生命周期：`start()` 生成 `config.json` 并按 OCI 两阶段执行 `runc create` -> `runc start`；
      `execute()` 通过 `runc exec` 运行单条命令；`close()` 幂等执行 `kill --all`、`delete --force`
      并清理临时 bundle 与托管状态目录。
    - 内核交互透明化：可通过 `oci_spec` 属性与 `bundle_dir / "config.json"` 直接审阅完整 OCI 规范。
    """

    is_stateful: bool = False

    def __init__(
        self,
        runc_config: RuncSandboxConfig | None = None,
        *,
        name: str = "runc",
        backend: RuncBackend | None = None,
    ) -> None:
        cleaned_name = name.strip()
        if not cleaned_name:
            raise ValueError("Environment name must be non-empty.")
        self._name = cleaned_name
        self._base_runc_config = runc_config if runc_config is not None else RuncSandboxConfig()
        self._injected_backend = backend
        self._backend: RuncBackend | None = None
        self._effective_runc_config: RuncSandboxConfig | None = None
        self._config: EnvironmentConfig | None = None
        self._workspace: Path | None = None
        self._rootfs: Path | None = None
        self._container_id: str | None = None
        self._bundle_dir: Path | None = None
        self._state_root: Path | None = None
        self._owned_state_root: bool = False
        self._oci_spec: dict[str, Any] | None = None
        self._started = False

    @property
    def name(self) -> str:
        """返回环境名称标识。"""
        return self._name

    @property
    def is_started(self) -> bool:
        """返回 OCI 容器是否已启动就绪。"""
        return self._started

    @property
    def container_id(self) -> str | None:
        """返回当前容器 ID；未启动或已关闭时为 None。"""
        return self._container_id

    @property
    def bundle_dir(self) -> Path | None:
        """返回当前容器的临时 OCI Bundle 目录。"""
        return self._bundle_dir

    @property
    def oci_spec(self) -> dict[str, Any] | None:
        """返回当前生效的 OCI Runtime Spec (`config.json`) 深拷贝。"""
        if self._oci_spec is None:
            return None
        return json.loads(json.dumps(self._oci_spec))  # type: ignore[no-any-return]

    @property
    def container_workdir(self) -> str:
        """返回容器内工作区挂载路径（默认 `/workspace`）。"""
        cfg = self._effective_runc_config or self._base_runc_config
        return cfg.container_workdir

    @property
    def runc_config(self) -> RuncSandboxConfig:
        """返回当前生效（或基础）的 RuncSandboxConfig。"""
        return self._effective_runc_config or self._base_runc_config

    def start(self, config: EnvironmentConfig) -> None:
        """校验 rootfs 与工作区、生成 OCI Bundle 并执行两阶段 `create -> start`。"""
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
            effective = self._base_runc_config.with_environment_options(config.options)
        except ValueError as exc:
            raise SandboxEnvironmentError(f"Invalid runc environment options: {exc}") from exc

        if effective.rootfs is None:
            raise SandboxEnvironmentError(
                "RuncEnvironment requires a rootfs directory (set RuncSandboxConfig(rootfs=...) "
                "or EnvironmentConfig(options={'rootfs': ...}))."
            )
        resolved_rootfs = effective.rootfs.expanduser().resolve()
        if not resolved_rootfs.exists() or not resolved_rootfs.is_dir():
            raise SandboxEnvironmentError(
                f"runc rootfs does not exist or is not a directory: {resolved_rootfs}"
            )

        backend: RuncBackend = (
            self._injected_backend
            if self._injected_backend is not None
            else RuncCLIBackend(runc_bin=effective.runc_bin)
        )
        container_id = f"{effective.container_id_prefix}-{uuid.uuid4().hex[:12]}"

        bundle_parent = (
            effective.bundle_parent.expanduser().resolve()
            if effective.bundle_parent is not None
            else Path(tempfile.gettempdir())
        )
        bundle_parent.mkdir(parents=True, exist_ok=True)
        bundle_dir = Path(tempfile.mkdtemp(prefix=f"{container_id}-", dir=bundle_parent))

        owned_state_root = False
        state_root: Path | None
        if effective.state_root is not None:
            state_root = effective.state_root.expanduser().resolve()
            state_root.mkdir(parents=True, exist_ok=True)
        elif effective.rootless:
            state_root = bundle_dir / "state"
            state_root.mkdir(parents=True, exist_ok=True)
            owned_state_root = True
        else:
            state_root = None

        container_env = build_sanitized_env(config.env, inherit_host_env=False, host_env={})
        spec = build_oci_spec(
            container_id=container_id,
            rootfs=resolved_rootfs,
            runc_config=effective,
            workspace=resolved_workspace,
            read_only_workspace=config.read_only_workspace,
            allow_network=config.allow_network,
            env=container_env,
        )
        (bundle_dir / "config.json").write_text(
            json.dumps(spec, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        pid_file = bundle_dir / "init.pid"

        created = False
        try:
            backend.create(
                container_id,
                bundle_dir,
                state_root=state_root,
                pid_file=pid_file,
            )
            created = True
            backend.start(container_id, state_root=state_root)
        except Exception:
            # Fail-closed：create 成功后若 start 失败，立即销毁容器并清理临时 bundle
            if created:
                with contextlib.suppress(Exception):
                    backend.kill(container_id, state_root=state_root, all_procs=True)
                with contextlib.suppress(Exception):
                    backend.delete(container_id, state_root=state_root, force=True)
            with contextlib.suppress(OSError):
                shutil.rmtree(bundle_dir, ignore_errors=True)
            raise

        self._backend = backend
        self._effective_runc_config = effective
        self._config = config
        self._workspace = resolved_workspace
        self._rootfs = resolved_rootfs
        self._container_id = container_id
        self._bundle_dir = bundle_dir
        self._state_root = state_root
        self._owned_state_root = owned_state_root
        self._oci_spec = spec
        self._started = True

    def _resolve_container_cwd(self, request_cwd: str | None) -> tuple[str | None, str | None]:
        """校验并将请求目录约束在容器内工作区边界中。"""
        base = self.container_workdir
        if request_cwd is None or not request_cwd.strip():
            return base, None

        cleaned = request_cwd.strip()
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

        if not PurePosixPath(candidate).is_relative_to(PurePosixPath(base)):
            return (
                None,
                f"Permission denied: cwd '{request_cwd}' escapes container workspace '{base}'.",
            )
        return candidate, None

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        """在运行中的 OCI 容器内通过 `runc exec` 执行单条命令。"""
        if (
            not self._started
            or self._config is None
            or self._backend is None
            or self._effective_runc_config is None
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
        cfg = self._effective_runc_config

        exec_res = self._backend.exec_command(
            self._container_id,
            (cfg.shell, "-c", request.command),
            state_root=self._state_root,
            workdir=target_workdir,
            env=exec_env,
            stdin=request.stdin,
            timeout=timeout,
            uid=cfg.uid,
            gid=cfg.gid,
            no_new_privileges=cfg.no_new_privileges,
        )
        elapsed = time.perf_counter() - started_at
        return ExecutionResult(
            exit_code=exec_res.exit_code,
            stdout=exec_res.stdout,
            stderr=exec_res.stderr,
            timed_out=exec_res.timed_out,
            elapsed_seconds=elapsed,
            environment=self._name,
            metadata={
                "container_id": self._container_id,
                "rootfs": str(self._rootfs) if self._rootfs is not None else "",
                "workdir": target_workdir,
                "rootless": cfg.rootless,
                "cgroups_enabled": cfg.effective_cgroups_enabled,
                "seccomp_enabled": cfg.enable_seccomp,
                "allow_network": self._config.allow_network,
                "read_only_workspace": self._config.read_only_workspace,
            },
        )

    def close(self) -> None:
        """幂等终止、删除容器并清理临时 OCI Bundle 目录。"""
        container_id = self._container_id
        backend = self._backend
        state_root = self._state_root
        bundle_dir = self._bundle_dir
        errors: list[Exception] = []

        try:
            if container_id is not None and backend is not None:
                with contextlib.suppress(SandboxEnvironmentError):
                    backend.kill(container_id, state_root=state_root, all_procs=True)
                try:
                    backend.delete(container_id, state_root=state_root, force=True)
                except SandboxEnvironmentError as exc:
                    errors.append(exc)
        finally:
            if bundle_dir is not None and bundle_dir.exists():
                with contextlib.suppress(OSError):
                    shutil.rmtree(bundle_dir, ignore_errors=True)
            self._started = False
            self._container_id = None
            self._bundle_dir = None
            self._state_root = None
            self._owned_state_root = False
            self._oci_spec = None
            self._config = None
            self._workspace = None
            self._rootfs = None
            self._effective_runc_config = None
            self._backend = None

        if errors:
            raise errors[0]
