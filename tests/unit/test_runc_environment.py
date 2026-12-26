"""OCI Runtime / runc 沙箱后端（RuncEnvironment）离线单元测试。"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from basalt_harness import (
    BashTool,
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
    RuncCLIBackend,
    RuncEnvironment,
    RuncExecResult,
    RuncSandboxConfig,
    SandboxEnvironmentError,
    build_default_seccomp_profile,
    build_oci_spec,
    cli,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.sandbox import runc as runc_module
from basalt_harness.types import Message, ModelResponse, ToolCall


class _FakeRuncBackend:
    """完全离线的 RuncBackend 测试替身，记录两阶段 OCI 生命周期与 exec 调用。"""

    def __init__(
        self,
        *,
        exec_results: Sequence[RuncExecResult] | None = None,
        fail_on_create: Exception | None = None,
        fail_on_start: Exception | None = None,
    ) -> None:
        self.events: list[tuple[str, str]] = []
        self.created: list[dict[str, Any]] = []
        self.started: list[tuple[str, Path | None]] = []
        self.exec_calls: list[dict[str, Any]] = []
        self.killed: list[tuple[str, str, Path | None, bool]] = []
        self.deleted: list[tuple[str, Path | None, bool]] = []
        self._exec_results = list(exec_results or [])
        self._fail_on_create = fail_on_create
        self._fail_on_start = fail_on_start

    def create(
        self,
        container_id: str,
        bundle_dir: Path,
        *,
        state_root: Path | None,
        pid_file: Path,
    ) -> None:
        self.events.append(("create", container_id))
        config_path = bundle_dir / "config.json"
        spec = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        self.created.append(
            {
                "container_id": container_id,
                "bundle_dir": bundle_dir,
                "state_root": state_root,
                "pid_file": pid_file,
                "spec": spec,
            }
        )
        if self._fail_on_create is not None:
            raise self._fail_on_create

    def start(self, container_id: str, *, state_root: Path | None) -> None:
        self.events.append(("start", container_id))
        self.started.append((container_id, state_root))
        if self._fail_on_start is not None:
            raise self._fail_on_start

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
        self.events.append(("exec", container_id))
        self.exec_calls.append(
            {
                "container_id": container_id,
                "command": tuple(command),
                "state_root": state_root,
                "workdir": workdir,
                "env": dict(env),
                "stdin": stdin,
                "timeout": timeout,
                "uid": uid,
                "gid": gid,
                "no_new_privileges": no_new_privileges,
            }
        )
        if self._exec_results:
            return self._exec_results.pop(0)
        return RuncExecResult(exit_code=0, stdout="ok\n", stderr="")

    def kill(
        self,
        container_id: str,
        *,
        signal_name: str = "SIGKILL",
        state_root: Path | None,
        all_procs: bool = True,
    ) -> None:
        self.events.append(("kill", container_id))
        self.killed.append((container_id, signal_name, state_root, all_procs))

    def delete(
        self,
        container_id: str,
        *,
        state_root: Path | None,
        force: bool = True,
    ) -> None:
        self.events.append(("delete", container_id))
        self.deleted.append((container_id, state_root, force))


class _StubModel:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.received_messages: list[list[Message]] = []

    def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> ModelResponse:
        del tools
        self.received_messages.append(list(messages))
        return self._responses.pop(0)


def test_runc_sandbox_config_validation_and_options_merge(tmp_path: Path) -> None:
    """RuncSandboxConfig 应校验参数合法性并支持 EnvironmentConfig.options 覆盖。"""
    default_cfg = RuncSandboxConfig()
    assert default_cfg.rootless is True
    assert default_cfg.effective_cgroups_enabled is False
    assert default_cfg.memory_limit == "512m"
    assert default_cfg.cpus == 1.0
    assert default_cfg.pids_limit == 128
    assert default_cfg.read_only_rootfs is True
    assert default_cfg.drop_all_capabilities is True
    assert default_cfg.no_new_privileges is True
    assert default_cfg.enable_seccomp is True

    rootful_cfg = RuncSandboxConfig(rootless=False)
    assert rootful_cfg.effective_cgroups_enabled is True

    explicit_cgroups = RuncSandboxConfig(rootless=True, enable_cgroups=True)
    assert explicit_cgroups.effective_cgroups_enabled is True

    merged = default_cfg.with_environment_options(
        {
            "rootfs": str(tmp_path),
            "rootless": False,
            "memory_limit": "1g",
            "cpus": 2,
            "pids_limit": 256,
            "shell": "/bin/sh",
            "tmpfs_size": "128m",
            "uid": 1000,
            "gid": 1000,
            "enable_seccomp": False,
        }
    )
    assert merged.rootfs == tmp_path
    assert merged.rootless is False
    assert merged.effective_cgroups_enabled is True
    assert merged.memory_limit == "1g"
    assert merged.cpus == 2.0
    assert merged.pids_limit == 256
    assert merged.shell == "/bin/sh"
    assert merged.tmpfs_size == "128m"
    assert merged.uid == 1000
    assert merged.gid == 1000
    assert merged.enable_seccomp is False

    with pytest.raises(ValueError, match="runc_bin"):
        RuncSandboxConfig(runc_bin="   ")
    with pytest.raises(ValueError, match="container_workdir"):
        RuncSandboxConfig(container_workdir="relative/path")
    with pytest.raises(ValueError, match="memory_limit"):
        RuncSandboxConfig(memory_limit="512mb")
    with pytest.raises(ValueError, match="cpus"):
        RuncSandboxConfig(cpus=0)
    with pytest.raises(ValueError, match="cpus"):
        RuncSandboxConfig(cpus=True)
    with pytest.raises(ValueError, match="pids_limit"):
        RuncSandboxConfig(pids_limit=0)
    with pytest.raises(ValueError, match="tmpfs_size"):
        RuncSandboxConfig(tmpfs_size="bad")
    with pytest.raises(ValueError, match="uid"):
        RuncSandboxConfig(uid=-1)
    with pytest.raises(ValueError, match="container_id_prefix"):
        RuncSandboxConfig(container_id_prefix="-bad")
    with pytest.raises(ValueError, match="rootless"):
        default_cfg.with_environment_options({"rootless": "yes"})


def test_build_oci_spec_rootless_vs_rootful_and_security_controls(tmp_path: Path) -> None:
    """build_oci_spec 应准确反映 rootless/rootful、禁网、只读、cgroups 与 seccomp 边界。"""
    rootfs = tmp_path / "rootfs"
    ws = tmp_path / "ws"
    rootfs.mkdir()
    ws.mkdir()

    # 1. 默认 rootless + 禁网 + 只读工作区
    rootless_cfg = RuncSandboxConfig(
        rootfs=rootfs,
        rootless=True,
        host_uid=1001,
        host_gid=1002,
    )
    spec = build_oci_spec(
        container_id="basalt-runc-test1",
        rootfs=rootfs,
        runc_config=rootless_cfg,
        workspace=ws,
        read_only_workspace=True,
        allow_network=False,
        env={"CUSTOM": "1"},
    )
    assert spec["ociVersion"] == "1.0.2"
    assert spec["hostname"] == "basalt-runc-test1"
    assert spec["root"] == {"path": str(rootfs), "readonly": True}
    assert spec["process"]["noNewPrivileges"] is True
    assert spec["process"]["capabilities"] == {
        "bounding": [],
        "effective": [],
        "inheritable": [],
        "permitted": [],
        "ambient": [],
    }
    assert "CUSTOM=1" in spec["process"]["env"]
    assert any(item.startswith("PATH=") for item in spec["process"]["env"])

    ns_types = [ns["type"] for ns in spec["linux"]["namespaces"]]
    assert ns_types == ["pid", "ipc", "uts", "mount", "network", "user"]
    assert spec["linux"]["uidMappings"] == [{"containerID": 0, "hostID": 1001, "size": 1}]
    assert spec["linux"]["gidMappings"] == [{"containerID": 0, "hostID": 1002, "size": 1}]
    assert "resources" not in spec["linux"]
    assert "/proc/kcore" in spec["linux"]["maskedPaths"]
    assert "/proc/sys" in spec["linux"]["readonlyPaths"]

    mounts_by_dest = {m["destination"]: m for m in spec["mounts"]}
    assert mounts_by_dest["/sys"]["type"] == "none"
    assert "rbind" in mounts_by_dest["/sys"]["options"]
    assert mounts_by_dest["/tmp"]["type"] == "tmpfs"
    assert "size=64m" in mounts_by_dest["/tmp"]["options"]
    assert mounts_by_dest["/workspace"] == {
        "destination": "/workspace",
        "type": "bind",
        "source": str(ws),
        "options": ["rbind", "ro"],
    }

    seccomp = spec["linux"]["seccomp"]
    assert seccomp == build_default_seccomp_profile()
    blocked_names = seccomp["syscalls"][0]["names"]
    assert {"mount", "ptrace", "bpf", "unshare", "reboot"}.issubset(set(blocked_names))
    assert seccomp["syscalls"][0]["action"] == "SCMP_ACT_ERRNO"
    assert seccomp["syscalls"][0]["errnoRet"] == 1

    # 2. rootful + 允许网络 + 可写工作区 + cgroups + 关闭 seccomp / 保留最小 capabilities
    rootful_cfg = RuncSandboxConfig(
        rootfs=rootfs,
        rootless=False,
        memory_limit="256m",
        cpus=0.5,
        pids_limit=64,
        read_only_rootfs=False,
        drop_all_capabilities=False,
        enable_seccomp=False,
    )
    spec_rootful = build_oci_spec(
        container_id="basalt-runc-test2",
        rootfs=rootfs,
        runc_config=rootful_cfg,
        workspace=ws,
        read_only_workspace=False,
        allow_network=True,
    )
    rf_ns_types = [ns["type"] for ns in spec_rootful["linux"]["namespaces"]]
    assert "network" not in rf_ns_types
    assert "user" not in rf_ns_types
    assert "uidMappings" not in spec_rootful["linux"]
    assert "seccomp" not in spec_rootful["linux"]
    assert spec_rootful["linux"]["resources"] == {
        "memory": {"limit": 256 * 1024**2},
        "pids": {"limit": 64},
        "cpu": {"quota": 50_000, "period": 100_000},
    }
    rf_mounts = {m["destination"]: m for m in spec_rootful["mounts"]}
    assert rf_mounts["/sys"]["type"] == "sysfs"
    assert "/tmp" not in rf_mounts
    assert rf_mounts["/workspace"]["options"] == ["rbind", "rw"]
    assert "CAP_SETUID" in spec_rootful["process"]["capabilities"]["effective"]


def test_runc_environment_two_phase_lifecycle_cwd_and_secret_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RuncEnvironment 应执行 create->start->exec->kill->delete，隔离宿主机密钥并限制 cwd。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret")
    rootfs = tmp_path / "rootfs"
    ws = tmp_path / "workspace"
    (ws / "sub").mkdir(parents=True)
    rootfs.mkdir()

    backend = _FakeRuncBackend(
        exec_results=[
            RuncExecResult(exit_code=0, stdout="hello-runc\n"),
            RuncExecResult(exit_code=0, stdout="in-sub\n"),
        ]
    )
    env = RuncEnvironment(
        RuncSandboxConfig(rootfs=rootfs, bundle_parent=tmp_path / "bundles"),
        backend=backend,
    )

    with pytest.raises(SandboxEnvironmentError, match="must be started"):
        env.execute(ExecutionRequest(command="echo hi"))

    env.start(
        EnvironmentConfig(
            workspace=ws,
            env={"APP_ENV": "sandbox"},
            allow_network=False,
            read_only_workspace=True,
        )
    )
    assert env.is_started is True
    assert env.container_id is not None
    bundle_dir = env.bundle_dir
    assert bundle_dir is not None
    assert (bundle_dir / "config.json").is_file()

    # 两阶段启动顺序：create 先于 start
    assert [ev[0] for ev in backend.events] == ["create", "start"]
    assert len(backend.created) == 1
    created_spec = backend.created[0]["spec"]
    assert not any("OPENAI_API_KEY" in item for item in created_spec["process"]["env"])
    assert "APP_ENV=sandbox" in created_spec["process"]["env"]

    # oci_spec 返回深拷贝，外部修改不会污染内部状态
    spec_copy = env.oci_spec
    assert spec_copy is not None
    spec_copy["hostname"] = "mutated"
    assert env.oci_spec is not None
    assert env.oci_spec["hostname"] == env.container_id

    # 正常执行与元数据校验
    res1 = env.execute(ExecutionRequest(command="echo hi", env={"REQ_FLAG": "1"}))
    assert res1.ok is True
    assert res1.stdout == "hello-runc\n"
    assert res1.environment == "runc"
    assert res1.metadata["container_id"] == env.container_id
    assert res1.metadata["rootless"] is True
    assert res1.metadata["seccomp_enabled"] is True
    assert res1.metadata["allow_network"] is False
    assert res1.metadata["read_only_workspace"] is True
    assert backend.exec_calls[0]["env"] == {"APP_ENV": "sandbox", "REQ_FLAG": "1"}
    assert "OPENAI_API_KEY" not in backend.exec_calls[0]["env"]

    # 宿主机工作区子路径自动映射到容器 /workspace/sub
    res2 = env.execute(ExecutionRequest(command="pwd", cwd=str(ws / "sub")))
    assert res2.ok is True
    assert backend.exec_calls[1]["workdir"] == "/workspace/sub"

    # 跳出容器工作区的相对/绝对路径均被拒绝且不触发 backend.exec_command
    res_escape_rel = env.execute(ExecutionRequest(command="ls", cwd="../etc"))
    assert res_escape_rel.exit_code == 1
    assert "escapes container workspace" in res_escape_rel.stderr
    res_escape_abs = env.execute(ExecutionRequest(command="ls", cwd="/etc"))
    assert res_escape_abs.exit_code == 1
    assert len(backend.exec_calls) == 2

    # 幂等关闭：kill -> delete 并清理临时 bundle
    cid = env.container_id
    env.close()
    env.close()
    closed_env: RuncEnvironment = env
    assert closed_env.is_started is False
    assert closed_env.container_id is None
    assert closed_env.bundle_dir is None
    assert closed_env.oci_spec is None
    assert not bundle_dir.exists()
    assert len(backend.killed) == 1
    assert backend.killed[0][0] == cid
    assert len(backend.deleted) == 1
    assert backend.deleted[0][0] == cid


def test_runc_environment_fail_closed_when_start_fails_and_missing_rootfs(tmp_path: Path) -> None:
    """create 成功后若 start 失败应立即回滚销毁容器与临时 bundle；缺少 rootfs 应直接报错。"""
    ws = tmp_path / "ws"
    rootfs = tmp_path / "rootfs"
    bundles = tmp_path / "bundles"
    ws.mkdir()
    rootfs.mkdir()

    # 1. 缺少 rootfs
    env_no_rootfs = RuncEnvironment(backend=_FakeRuncBackend())
    with pytest.raises(SandboxEnvironmentError, match="requires a rootfs"):
        env_no_rootfs.start(EnvironmentConfig(workspace=ws))

    # 2. rootfs 不存在
    env_bad_rootfs = RuncEnvironment(
        RuncSandboxConfig(rootfs=tmp_path / "does-not-exist"),
        backend=_FakeRuncBackend(),
    )
    with pytest.raises(SandboxEnvironmentError, match="does not exist"):
        env_bad_rootfs.start(EnvironmentConfig(workspace=ws))

    # 3. create 成功但 start 失败 -> 必须回滚 kill + delete 并删除临时 bundle
    failing_backend = _FakeRuncBackend(
        fail_on_start=SandboxEnvironmentError("simulated start failure")
    )
    env = RuncEnvironment(
        RuncSandboxConfig(rootfs=rootfs, bundle_parent=bundles),
        backend=failing_backend,
    )
    with pytest.raises(SandboxEnvironmentError, match="simulated start failure"):
        env.start(EnvironmentConfig(workspace=ws))

    assert env.is_started is False
    assert env.container_id is None
    assert [ev[0] for ev in failing_backend.events] == ["create", "start", "kill", "delete"]
    assert bundles.exists()
    assert list(bundles.iterdir()) == []


def test_runc_cli_backend_argv_timeout_and_idempotency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """RuncCLIBackend 应构造标准 runc 参数、超时强杀进程组并幂等容忍不存在容器。"""
    bundle_dir = tmp_path / "bundle"
    state_root = tmp_path / "state"
    pid_file = bundle_dir / "init.pid"
    bundle_dir.mkdir()

    recorded_runs: list[list[str]] = []

    def _fake_run(
        argv: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        del kwargs
        recorded_runs.append(list(argv))
        if "kill" in argv:
            return subprocess.CompletedProcess(
                argv, 1, stdout="", stderr="container does not exist"
            )
        if "delete" in argv:
            return subprocess.CompletedProcess(
                argv, 1, stdout="", stderr="container does not exist"
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run)

    backend = RuncCLIBackend(runc_bin="/usr/bin/runc")
    backend.create("cid-1", bundle_dir, state_root=state_root, pid_file=pid_file)
    backend.start("cid-1", state_root=state_root)
    backend.kill("cid-1", state_root=state_root)
    backend.delete("cid-1", state_root=state_root)

    assert recorded_runs[0] == [
        "/usr/bin/runc",
        "--root",
        str(state_root),
        "create",
        "--bundle",
        str(bundle_dir),
        "--pid-file",
        str(pid_file),
        "cid-1",
    ]
    assert recorded_runs[1] == ["/usr/bin/runc", "--root", str(state_root), "start", "cid-1"]
    assert recorded_runs[2] == [
        "/usr/bin/runc",
        "--root",
        str(state_root),
        "kill",
        "--all",
        "cid-1",
        "SIGKILL",
    ]
    assert recorded_runs[3] == [
        "/usr/bin/runc",
        "--root",
        str(state_root),
        "delete",
        "--force",
        "cid-1",
    ]

    # exec_command 正常与超时强杀路径
    popen_argvs: list[list[str]] = []
    terminated_pids: list[int] = []

    class _FakePopen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            del kwargs
            popen_argvs.append(list(argv))
            self.pid = 43210
            self.returncode = 0
            self.stdin = None
            self.stdout = None
            self.stderr = None
            self._timed_out_once = "sleep" in " ".join(argv)

        def communicate(
            self,
            input: str | None = None,
            timeout: float | None = None,
        ) -> tuple[str, str]:
            del input
            if self._timed_out_once and timeout is not None:
                self._timed_out_once = False
                raise subprocess.TimeoutExpired(cmd="runc", timeout=timeout)
            return ("exec-out\n", "exec-err\n")

    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        runc_module,
        "_terminate_process_group",
        lambda proc: terminated_pids.append(proc.pid),
    )

    ok_res = backend.exec_command(
        "cid-1",
        ("sh", "-c", "echo hi"),
        state_root=state_root,
        workdir="/workspace",
        env={"A": "1", "B": "2"},
        stdin="input-data",
        timeout=5.0,
        uid=0,
        gid=0,
        no_new_privileges=True,
    )
    assert ok_res == RuncExecResult(exit_code=0, stdout="exec-out\n", stderr="exec-err\n")
    assert popen_argvs[0] == [
        "/usr/bin/runc",
        "--root",
        str(state_root),
        "exec",
        "--cwd",
        "/workspace",
        "--user",
        "0:0",
        "--no-new-privs",
        "-e",
        "A=1",
        "-e",
        "B=2",
        "cid-1",
        "sh",
        "-c",
        "echo hi",
    ]

    timeout_res = backend.exec_command(
        "cid-1",
        ("sh", "-c", "sleep 10"),
        state_root=None,
        workdir="/workspace",
        env={},
        stdin=None,
        timeout=0.1,
        uid=1000,
        gid=1000,
        no_new_privileges=False,
    )
    assert timeout_res.timed_out is True
    assert timeout_res.exit_code == -1
    assert terminated_pids == [43210]
    assert "--no-new-privs" not in popen_argvs[1]

    # 二进制缺失时抛出清晰的 SandboxEnvironmentError
    def _raise_missing(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise FileNotFoundError("runc not found")

    monkeypatch.setattr(subprocess, "run", _raise_missing)
    with pytest.raises(SandboxEnvironmentError, match="not found in PATH"):
        backend.start("cid-1", state_root=None)


def test_runc_environment_manager_bash_and_cli_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """RuncEnvironment 应无缝接入 EnvironmentManager、BashTool 与 CLI `--env runc`。"""
    ws = tmp_path / "repo"
    rootfs = tmp_path / "rootfs"
    ws.mkdir()
    rootfs.mkdir()

    # 1. EnvironmentManager + BashTool 集成
    backend = _FakeRuncBackend(
        exec_results=[
            RuncExecResult(exit_code=0, stdout="setup-ok\n"),
            RuncExecResult(exit_code=0, stdout="runc-hello\n"),
        ]
    )
    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=ws,
            setup_commands=("echo setup",),
            allow_network=False,
        )
    ) as mgr:
        mgr.register_factory(
            "runc",
            lambda: RuncEnvironment(RuncSandboxConfig(rootfs=rootfs), backend=backend),
            default=True,
        )
        assert mgr.is_stateful("runc") is False
        bash = BashTool(cwd=ws, environment_manager=mgr)
        out = bash.execute({"command": "echo hi"})
        assert "exit_code: 0" in out
        assert "runc-hello" in out
        assert len(backend.exec_calls) == 2

    assert [ev[0] for ev in backend.events] == ["create", "start", "exec", "exec", "kill", "delete"]

    # 2. CLI `--env runc` 缺少 --runc-rootfs 时立即报错返回 1
    rc_missing = cli.main(["--cwd", str(ws), "--env", "runc", "--quiet", "hello"])
    assert rc_missing == 1
    assert "--runc-rootfs is required" in capsys.readouterr().out

    # 3. CLI `--env runc --runc-rootfs <missing>` 目录不存在时返回 1
    rc_bad = cli.main(
        [
            "--cwd",
            str(ws),
            "--env",
            "runc",
            "--runc-rootfs",
            str(tmp_path / "no-such-rootfs"),
            "--quiet",
            "hello",
        ]
    )
    assert rc_bad == 1
    assert "--runc-rootfs directory does not exist" in capsys.readouterr().out

    # 4. CLI `--env runc --runc-rootfs ... --runc-rootful --read-only-workspace` 完整端到端流程
    cli_backend = _FakeRuncBackend(exec_results=[RuncExecResult(exit_code=0, stdout="in-runc\n")])
    captured_configs: list[RuncSandboxConfig] = []

    class _CapturingRuncEnvironment(RuncEnvironment):
        def __init__(self, runc_config: RuncSandboxConfig | None = None, **kwargs: Any) -> None:
            if runc_config is not None:
                captured_configs.append(runc_config)
            super().__init__(runc_config=runc_config, backend=cli_backend, **kwargs)

    model = _StubModel(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="bash", arguments={"command": "uname -a"}),)
            ),
            ModelResponse(content="runc done"),
        ]
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "RuncEnvironment", _CapturingRuncEnvironment)
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: model),
    )

    rc = cli.main(
        [
            "--cwd",
            str(ws),
            "--env",
            "runc",
            "--runc-rootfs",
            str(rootfs),
            "--runc-rootful",
            "--read-only-workspace",
            "--quiet",
            "check env",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out == "runc done\n"
    assert len(captured_configs) == 1
    assert captured_configs[0].rootfs == rootfs.resolve()
    assert captured_configs[0].rootless is False
    assert [ev[0] for ev in cli_backend.events] == ["create", "start", "exec", "kill", "delete"]
    created_mounts = {m["destination"]: m for m in cli_backend.created[0]["spec"]["mounts"]}
    assert created_mounts["/workspace"]["options"] == ["rbind", "ro"]
    assert "isolated OCI/runc container" in str(model.received_messages[0][0]["content"])
