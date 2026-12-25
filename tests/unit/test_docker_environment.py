"""DockerEnvironment（SDK / CLI 双后端、容器安全选项、边界与生命周期）离线单元测试。"""

from __future__ import annotations

import io
import struct
import subprocess
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from basalt_harness import (
    BashTool,
    ContainerSpec,
    DockerCLIBackend,
    DockerEnvironment,
    DockerExecResult,
    DockerSandboxConfig,
    DockerSDKBackend,
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
    ModelResponse,
    SandboxEnvironmentError,
    ToolCall,
    cli,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.sandbox.docker import (
    _build_docker_exec_argv,
    _build_docker_run_argv,
    _demux_docker_raw_frames,
    _parse_memory_limit_bytes,
)
from basalt_harness.types import Message, ToolSchema


class _FakeDockerBackend:
    """确定性离线 DockerBackend 桩，用于记录容器创建、命令执行与移除调用。"""

    def __init__(
        self,
        *,
        exec_results: Sequence[DockerExecResult] = (),
        fail_create: bool = False,
        fail_remove: bool = False,
        name: str = "fake",
    ) -> None:
        self._name = name
        self._exec_results = list(exec_results)
        self._fail_create = fail_create
        self._fail_remove = fail_remove
        self.created_specs: list[ContainerSpec] = []
        self.exec_calls: list[dict[str, Any]] = []
        self.removed_ids: list[tuple[str, bool]] = []

    @property
    def backend_name(self) -> str:
        return self._name

    def create_and_start(self, spec: ContainerSpec) -> str:
        self.created_specs.append(spec)
        if self._fail_create:
            raise SandboxEnvironmentError("simulated daemon unreachable")
        return f"cid-{len(self.created_specs)}"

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
        self.exec_calls.append(
            {
                "container_id": container_id,
                "command": tuple(command),
                "workdir": workdir,
                "env": dict(env),
                "stdin": stdin,
                "timeout": timeout,
            }
        )
        if self._exec_results:
            return self._exec_results.pop(0)
        return DockerExecResult(exit_code=0, stdout="ok\n", stderr="", timed_out=False)

    def remove_container(self, container_id: str, *, force: bool = True) -> None:
        self.removed_ids.append((container_id, force))
        if self._fail_remove:
            raise SandboxEnvironmentError("simulated remove error")


class _StubModel:
    """确定性离线模型桩，用于验证 CLI `--env docker` 集成。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.model = "stub-docker-model"
        self._responses = list(responses)
        self.received_messages: list[list[Message]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        del tools
        self.received_messages.append([dict(m) for m in messages])
        return self._responses.pop(0)


def test_docker_sandbox_config_validation_and_options_merge() -> None:
    """DockerSandboxConfig 应校验各类非法参数并安全合并 EnvironmentConfig.options。"""
    base = DockerSandboxConfig()
    assert base.image == "python:3.12-slim"
    assert base.container_workdir == "/workspace"
    assert base.read_only_rootfs is True
    assert base.drop_all_capabilities is True
    assert base.no_new_privileges is True
    assert _parse_memory_limit_bytes("512m") == 512 * 1024**2
    assert _parse_memory_limit_bytes("2g") == 2 * 1024**3

    merged = base.with_environment_options(
        {
            "image": "alpine:3.20",
            "runtime": "runsc",
            "memory_limit": "256m",
            "cpus": 0.5,
            "pids_limit": 64,
            "user": "1000:1000",
            "shell": "bash",
            "backend": "cli",
            "read_only_rootfs": False,
        }
    )
    assert merged.image == "alpine:3.20"
    assert merged.runtime == "runsc"
    assert merged.memory_limit == "256m"
    assert merged.cpus == 0.5
    assert merged.pids_limit == 64
    assert merged.user == "1000:1000"
    assert merged.shell == "bash"
    assert merged.backend == "cli"
    assert merged.read_only_rootfs is False

    bad_cases: tuple[dict[str, Any], ...] = (
        {"image": "  "},
        {"container_workdir": "relative/path"},
        {"memory_limit": "bad_mem"},
        {"cpus": 0},
        {"cpus": True},
        {"pids_limit": 0},
        {"pids_limit": True},
        {"tmpfs_size": "xyz"},
        {"user": "  "},
        {"runtime": " "},
        {"backend": "invalid"},
        {"container_name_prefix": "-bad"},
    )
    for bad_kwargs in bad_cases:
        with pytest.raises(ValueError):
            DockerSandboxConfig(**bad_kwargs)

    with pytest.raises(ValueError, match="must be a string"):
        base.with_environment_options({"image": 123})
    with pytest.raises(ValueError, match="must be a boolean"):
        base.with_environment_options({"read_only_rootfs": "yes"})


def test_docker_environment_lifecycle_security_defaults_and_cwd_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockerEnvironment 应实施默认安全降权、屏蔽宿主机密钥、校验 cwd 并幂等回收容器。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-super-secret-do-not-leak")
    ws = tmp_path / "proj"
    (ws / "sub").mkdir(parents=True)

    backend = _FakeDockerBackend(
        exec_results=[
            DockerExecResult(exit_code=0, stdout="hello\n", stderr=""),
            DockerExecResult(exit_code=0, stdout="from-sub\n", stderr=""),
            DockerExecResult(exit_code=-1, stdout="partial", stderr="", timed_out=True),
        ]
    )
    env = DockerEnvironment(
        DockerSandboxConfig(image="python:3.12-slim", runtime="runsc"),
        backend=backend,
    )

    with pytest.raises(SandboxEnvironmentError, match="must be started"):
        env.execute(ExecutionRequest(command="echo hi"))

    env.start(
        EnvironmentConfig(
            workspace=ws,
            env={"APP_MODE": "sandbox"},
            allow_network=False,
            read_only_workspace=True,
            default_timeout=15.0,
        )
    )
    assert env.is_started is True
    assert env.container_id == "cid-1"

    spec = backend.created_specs[0]
    assert spec.image == "python:3.12-slim"
    assert spec.runtime == "runsc"
    assert spec.allow_network is False
    assert spec.read_only_workspace is True
    assert spec.read_only_rootfs is True
    assert spec.drop_all_capabilities is True
    assert spec.no_new_privileges is True
    assert spec.pids_limit == 128
    assert spec.workspace_host_path == ws.resolve()
    assert spec.labels["basalt.managed"] == "true"
    assert "OPENAI_API_KEY" not in spec.env
    assert spec.env == {"APP_MODE": "sandbox"}

    # 1. 默认工作目录与请求级 env 覆盖
    res1 = env.execute(ExecutionRequest(command="echo hello", env={"REQ_ID": "42"}, stdin="in\n"))
    assert res1.ok is True
    assert res1.stdout == "hello\n"
    assert res1.environment == "docker"
    assert res1.metadata["container_id"] == "cid-1"
    assert res1.metadata["runtime"] == "runsc"
    assert backend.exec_calls[0]["workdir"] == "/workspace"
    assert backend.exec_calls[0]["env"] == {"APP_MODE": "sandbox", "REQ_ID": "42"}
    assert backend.exec_calls[0]["stdin"] == "in\n"

    # 2. 宿主机工作区子路径自动映射到容器内路径
    res2 = env.execute(ExecutionRequest(command="pwd", cwd=str(ws / "sub")))
    assert res2.ok is True
    assert backend.exec_calls[1]["workdir"] == "/workspace/sub"

    # 3. 越界相对路径与绝对容器路径均被拦截
    escape_rel = env.execute(ExecutionRequest(command="ls", cwd="../etc"))
    assert escape_rel.exit_code == 1
    assert "escapes container workspace" in escape_rel.stderr
    escape_abs = env.execute(ExecutionRequest(command="ls", cwd="/etc"))
    assert escape_abs.exit_code == 1
    assert "escapes container workspace" in escape_abs.stderr

    # 4. 超时结果透传
    res_timeout = env.execute(ExecutionRequest(command="sleep 99", timeout=0.5))
    assert res_timeout.timed_out is True
    assert res_timeout.exit_code == -1
    assert backend.exec_calls[2]["timeout"] == 0.5

    # 5. close() 幂等移除容器并清空状态
    env.close()
    env.close()
    closed_env: DockerEnvironment = env
    assert closed_env.is_started is False
    assert closed_env.container_id is None
    assert backend.removed_ids == [("cid-1", True)]


def test_docker_cli_backend_argv_execution_timeout_and_remove(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockerCLIBackend 应组装精确安全标志、正确处理执行/超时/中断，并幂等忽略不存在容器。"""
    spec = ContainerSpec(
        container_name="basalt-sandbox-abc",
        image="python:3.12-slim",
        workdir="/workspace",
        command=("sh", "-c", "sleep 1"),
        workspace_host_path=tmp_path,
        read_only_workspace=True,
        allow_network=False,
        env={"A": "1"},
        memory_limit="256m",
        cpus=0.5,
        pids_limit=64,
        read_only_rootfs=True,
        tmpfs_size="32m",
        drop_all_capabilities=True,
        no_new_privileges=True,
        user="1000:1000",
        runtime="runsc",
        labels={"basalt.managed": "true"},
    )
    run_argv = _build_docker_run_argv("docker", spec)
    assert run_argv[:5] == ["docker", "run", "-d", "--init", "--name"]
    assert run_argv[run_argv.index("--network") : run_argv.index("--network") + 2] == [
        "--network",
        "none",
    ]
    assert f"{tmp_path}:/workspace:ro" in run_argv
    assert "--read-only" in run_argv
    assert "--cap-drop" in run_argv and "ALL" in run_argv
    assert "no-new-privileges:true" in run_argv
    assert run_argv[run_argv.index("--runtime") : run_argv.index("--runtime") + 2] == [
        "--runtime",
        "runsc",
    ]
    assert run_argv[run_argv.index("--pids-limit") : run_argv.index("--pids-limit") + 2] == [
        "--pids-limit",
        "64",
    ]
    assert run_argv[run_argv.index("--user") : run_argv.index("--user") + 2] == [
        "--user",
        "1000:1000",
    ]

    exec_argv = _build_docker_exec_argv(
        "docker",
        "cid-xyz",
        ("sh", "-c", "echo ok"),
        workdir="/workspace/src",
        env={"FOO": "bar"},
        has_stdin=True,
    )
    assert exec_argv == [
        "docker",
        "exec",
        "-i",
        "-w",
        "/workspace/src",
        "-e",
        "FOO=bar",
        "cid-xyz",
        "sh",
        "-c",
        "echo ok",
    ]

    recorded_runs: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del kwargs
        recorded_runs.append(list(argv))
        if argv[1] == "run":
            return subprocess.CompletedProcess(argv, 0, stdout="deadbeef1234\n", stderr="")
        if argv[1] == "rm":
            return subprocess.CompletedProcess(
                argv,
                1,
                stdout="",
                stderr="Error response from daemon: No such container: deadbeef1234",
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    class _FakePopen:
        pid = 99999

        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            self.argv = argv
            self.kwargs = kwargs
            self.returncode = 0
            self.stdin = io.StringIO()
            self.stdout = io.StringIO()
            self.stderr = io.StringIO()
            self._timed_out = False

        def communicate(
            self,
            input: str | None = None,
            timeout: float | None = None,
        ) -> tuple[str, str]:
            del input
            if timeout is not None and timeout < 0.1 and not self._timed_out:
                self._timed_out = True
                raise subprocess.TimeoutExpired(self.argv, timeout)
            return ("out-ok\n", "err-warn\n")

        def wait(self, timeout: float | None = None) -> int:
            del timeout
            return 0

    killed: list[int] = []
    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.setattr(subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        "basalt_harness.sandbox.docker._terminate_process_group",
        lambda proc: killed.append(proc.pid),
    )

    cli_backend = DockerCLIBackend()
    cid = cli_backend.create_and_start(spec)
    assert cid == "deadbeef1234"

    ok_res = cli_backend.exec_command(
        cid, ("sh", "-c", "echo ok"), workdir="/workspace", env={}, stdin=None, timeout=5.0
    )
    assert ok_res == DockerExecResult(exit_code=0, stdout="out-ok\n", stderr="err-warn\n")

    to_res = cli_backend.exec_command(
        cid, ("sh", "-c", "sleep 9"), workdir="/workspace", env={}, stdin=None, timeout=0.05
    )
    assert to_res.timed_out is True
    assert to_res.exit_code == -1
    assert killed == [99999]

    # 容器已不存在时 remove_container 幂等返回不报错
    cli_backend.remove_container(cid)
    assert recorded_runs[-1] == ["docker", "rm", "-f", "deadbeef1234"]


def test_docker_sdk_backend_with_fake_docker_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DockerSDKBackend 应通过懒加载 docker SDK 完成创建、demux/stdin 执行与幂等清理。"""
    # 验证 8 字节多路复用帧解析
    frame_out = struct.pack(">B3xI", 1, 5) + b"hello"
    frame_err = struct.pack(">B3xI", 2, 4) + b"warn"
    assert _demux_docker_raw_frames(frame_out + frame_err) == ("hello", "warn")

    calls: dict[str, Any] = {"removed": []}

    class _NotFound(Exception):
        pass

    class _FakeSocket:
        def __init__(self, reply: bytes) -> None:
            self.sent = bytearray()
            self._reply = reply
            self._pos = 0

        def sendall(self, data: bytes) -> None:
            self.sent.extend(data)

        def shutdown(self, how: int) -> None:
            del how

        def recv(self, n: int) -> bytes:
            chunk = self._reply[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            return None

    class _FakeContainer:
        def __init__(self, cid: str) -> None:
            self.id = cid
            self.started = False

        def start(self) -> None:
            self.started = True

        def remove(self, *, force: bool = False) -> None:
            calls["removed"].append((self.id, force))

    class _FakeContainers:
        def __init__(self) -> None:
            self._store: dict[str, _FakeContainer] = {}

        def create(self, **kwargs: Any) -> _FakeContainer:
            calls["create_kwargs"] = kwargs
            c = _FakeContainer("sdk-cid-1")
            self._store[c.id] = c
            return c

        def get(self, cid: str) -> _FakeContainer:
            if cid not in self._store:
                raise _NotFound(f"No such container: {cid}")
            return self._store.pop(cid)

    class _FakeAPI:
        def exec_create(self, cid: str, **kwargs: Any) -> dict[str, str]:
            calls["exec_create"] = (cid, kwargs)
            return {"Id": "exec-1"}

        def exec_start(self, exec_id: str, **kwargs: Any) -> Any:
            del exec_id
            if kwargs.get("socket"):
                sock = _FakeSocket(struct.pack(">B3xI", 1, 6) + b"echoed")
                calls["stdin_sock"] = sock
                return sock
            return (b"sdk-out\n", b"sdk-err\n")

        def exec_inspect(self, exec_id: str) -> dict[str, int]:
            del exec_id
            return {"ExitCode": 0}

    class _FakeClient:
        def __init__(self) -> None:
            self.containers = _FakeContainers()
            self.api = _FakeAPI()

    fake_docker_mod = types.ModuleType("docker")
    fake_docker_mod.from_env = lambda: _FakeClient()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docker", fake_docker_mod)

    sdk_backend = DockerSDKBackend()
    spec = ContainerSpec(
        container_name="basalt-sdk-test",
        image="python:3.12-slim",
        workdir="/workspace",
        command=("sh", "-c", "sleep 1"),
        workspace_host_path=tmp_path,
        read_only_workspace=False,
        allow_network=False,
        memory_limit="512m",
        cpus=1.0,
        pids_limit=128,
        runtime="runsc",
    )
    cid = sdk_backend.create_and_start(spec)
    assert cid == "sdk-cid-1"
    assert calls["create_kwargs"]["network_disabled"] is True
    assert calls["create_kwargs"]["cap_drop"] == ["ALL"]
    assert calls["create_kwargs"]["mem_limit"] == 512 * 1024**2
    assert calls["create_kwargs"]["nano_cpus"] == 1_000_000_000
    assert calls["create_kwargs"]["runtime"] == "runsc"

    r1 = sdk_backend.exec_command(
        cid, ("sh", "-c", "echo 1"), workdir="/workspace", env={"K": "V"}, stdin=None, timeout=5.0
    )
    assert r1 == DockerExecResult(exit_code=0, stdout="sdk-out\n", stderr="sdk-err\n")

    r2 = sdk_backend.exec_command(
        cid, ("sh", "-c", "cat"), workdir="/workspace", env={}, stdin="payload", timeout=5.0
    )
    assert r2 == DockerExecResult(exit_code=0, stdout="echoed", stderr="")
    assert bytes(calls["stdin_sock"].sent) == b"payload"

    sdk_backend.remove_container(cid)
    # 二次移除触发 NotFound 时幂等忽略
    sdk_backend.remove_container(cid)
    assert calls["removed"] == [("sdk-cid-1", True)]


def test_docker_environment_manager_bash_and_cli_integration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """DockerEnvironment 应无缝接入 EnvironmentManager、BashTool 与 CLI `--env docker`。"""
    ws = tmp_path / "repo"
    ws.mkdir()
    backend = _FakeDockerBackend(
        exec_results=[
            DockerExecResult(exit_code=0, stdout="setup-ok\n"),
            DockerExecResult(exit_code=0, stdout="container-hello\n"),
        ]
    )

    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=ws,
            setup_commands=("echo setup",),
            allow_network=False,
        )
    ) as mgr:
        mgr.register_factory("docker", lambda: DockerEnvironment(backend=backend), default=True)
        assert mgr.is_stateful("docker") is False
        bash = BashTool(cwd=ws, environment_manager=mgr)
        out = bash.execute({"command": "echo hi"})
        assert "exit_code: 0" in out
        assert "container-hello" in out
        assert len(backend.exec_calls) == 2

    # 离开 with 后容器自动清理
    assert backend.removed_ids == [("cid-1", True)]

    # CLI `--env docker --docker-image ... --docker-runtime runsc --read-only-workspace`
    cli_backend = _FakeDockerBackend(
        exec_results=[DockerExecResult(exit_code=0, stdout="in-docker\n")]
    )
    captured_configs: list[DockerSandboxConfig] = []

    class _CapturingDockerEnvironment(DockerEnvironment):
        def __init__(self, docker_config: DockerSandboxConfig | None = None, **kwargs: Any) -> None:
            if docker_config is not None:
                captured_configs.append(docker_config)
            super().__init__(docker_config=docker_config, backend=cli_backend, **kwargs)

    model = _StubModel(
        [
            ModelResponse(
                tool_calls=(ToolCall(id="c1", name="bash", arguments={"command": "uname -a"}),)
            ),
            ModelResponse(content="docker done"),
        ]
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(cli, "DockerEnvironment", _CapturingDockerEnvironment)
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
            "docker",
            "--docker-image",
            "alpine:3.20",
            "--docker-runtime",
            "runsc",
            "--read-only-workspace",
            "--quiet",
            "check env",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out == "docker done\n"
    assert len(captured_configs) == 1
    assert captured_configs[0].image == "alpine:3.20"
    assert captured_configs[0].runtime == "runsc"
    assert cli_backend.created_specs[0].allow_network is False
    assert cli_backend.created_specs[0].read_only_workspace is True
    assert cli_backend.removed_ids == [("cid-1", True)]
    assert "isolated Docker container" in str(model.received_messages[0][0]["content"])
