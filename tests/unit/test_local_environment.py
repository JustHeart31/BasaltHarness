"""LocalEnvironment 安全隔离与 BashTool/SubagentRunner 接入离线单元测试。"""

import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from basalt_harness import (
    BashTool,
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
    ExecutionResult,
    LocalEnvironment,
    ModelResponse,
    SandboxEnvironmentError,
    SubagentRunner,
    ToolCall,
    build_sanitized_env,
)
from basalt_harness.types import Message, ToolSchema


class _StubModel:
    """确定性离线 Fake 模型。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.model = "stub-model"
        self._responses = list(responses)

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        return self._responses.pop(0)


class _RecordingEnvironment:
    """用于验证 BashTool 与 SubagentRunner 路由到指定环境的 Fake 后端。"""

    def __init__(self, name: str) -> None:
        self._name = name
        self._started = False
        self.commands: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_started(self) -> bool:
        return self._started

    def start(self, config: EnvironmentConfig) -> None:
        self._started = True

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.commands.append(request.command)
        return ExecutionResult(
            exit_code=0,
            stdout=f"routed:{self._name}:{request.command}",
            environment=self._name,
        )

    def close(self) -> None:
        self._started = False


def test_build_sanitized_env_filters_secrets_and_supports_strict_mode() -> None:
    """默认模式应过滤敏感环境变量，严格模式仅保留系统白名单并允许显式覆盖。"""
    host = {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "HOME": "/home/tester",
        "CUSTOM_SAFE": "ok",
        "OPENAI_API_KEY": "sk-secret",
        "GITHUB_TOKEN": "ghp_secret",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "DB_PASSWORD": "pw",
        "MY_AUTH_HEADER": "Bearer xyz",
    }

    default_env = build_sanitized_env(
        {"CUSTOM_SAFE": "from-base", "INJECTED": "1"},
        inherit_host_env=True,
        host_env=host,
        extra_env={"INJECTED": "2"},
    )
    assert default_env["PATH"] == "/usr/bin:/bin"
    assert default_env["HOME"] == "/home/tester"
    assert default_env["CUSTOM_SAFE"] == "from-base"
    assert default_env["INJECTED"] == "2"
    for leaked in (
        "OPENAI_API_KEY",
        "GITHUB_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "DB_PASSWORD",
        "MY_AUTH_HEADER",
    ):
        assert leaked not in default_env

    strict_env = build_sanitized_env(
        {"ONLY_EXPLICIT": "yes"},
        inherit_host_env=False,
        host_env=host,
    )
    assert strict_env == {
        "PATH": "/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "ONLY_EXPLICIT": "yes",
    }


def test_local_environment_lifecycle_cwd_boundary_stdin_and_timeout(tmp_path: Path) -> None:
    """验证 LocalEnvironment 启停校验、cwd 越界拦截、stdin 透传与进程组超时强杀。"""
    sub_dir = tmp_path / "pkg"
    sub_dir.mkdir()

    env = LocalEnvironment()
    with pytest.raises(ValueError, match="non-empty"):
        LocalEnvironment(name=" ")
    with pytest.raises(ValueError, match="non-empty"):
        LocalEnvironment(shell=" ")
    with pytest.raises(SandboxEnvironmentError, match="must be started"):
        env.execute(ExecutionRequest(command="echo hi"))
    with pytest.raises(SandboxEnvironmentError, match="does not exist"):
        env.start(EnvironmentConfig(workspace=tmp_path / "missing"))

    env.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    assert env.is_started is True
    assert env.workspace == tmp_path.resolve()

    # 正常子目录执行与 stdin 透传
    ok_res = env.execute(ExecutionRequest(command="pwd && cat", cwd="pkg", stdin="hello stdin"))
    assert ok_res.ok is True
    assert ok_res.environment == "local"
    assert str(sub_dir.resolve()) in ok_res.stdout
    assert "hello stdin" in ok_res.stdout

    # 非零退出码与 stderr
    fail_res = env.execute(ExecutionRequest(command="echo bad >&2; exit 4"))
    assert fail_res.ok is False
    assert fail_res.exit_code == 4
    assert "bad" in fail_res.stderr

    # 相对路径与绝对路径试图跳出 workspace 必须被拦截
    escape_rel = env.execute(ExecutionRequest(command="pwd", cwd=".."))
    assert escape_rel.ok is False
    assert "escapes workspace" in escape_rel.stderr
    escape_abs = env.execute(ExecutionRequest(command="pwd", cwd="/"))
    assert escape_abs.ok is False
    assert "escapes workspace" in escape_abs.stderr

    # 超时必须连同后台派生子进程一并强杀
    timeout_res = env.execute(ExecutionRequest(command="sleep 5 & wait", timeout=0.1))
    assert timeout_res.timed_out is True
    assert timeout_res.ok is False
    assert timeout_res.elapsed_seconds < 2.0

    # close() 幂等
    env.close()
    env.close()
    assert env.is_started is False


def test_bash_tool_sanitizes_env_by_default_and_routes_via_manager(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """BashTool 默认通过内置 LocalEnvironment 去敏，也支持路由到外部 EnvironmentManager。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak-123456")
    default_bash = BashTool(cwd=tmp_path)
    out = default_bash.execute({"command": "echo key=${OPENAI_API_KEY:-MISSING}"})
    assert "exit_code: 0" in out
    assert "key=MISSING" in out

    # 注入自定义 EnvironmentManager 并指定目标环境名
    local_fake = _RecordingEnvironment("local")
    docker_fake = _RecordingEnvironment("docker")
    manager = EnvironmentManager(base_config=EnvironmentConfig(workspace=tmp_path))
    manager.register_instance(local_fake, default=True)
    manager.register_instance(docker_fake)

    routed_bash = BashTool(
        cwd=tmp_path,
        environment_manager=manager,
        environment_name="docker",
    )
    routed_out = routed_bash.execute({"command": "echo routed"})
    assert "routed:docker:echo routed" in routed_out
    assert docker_fake.commands == ["echo routed"]
    assert local_fake.commands == []

    # SubagentRunner 透传 environment_manager 与 environment_name
    sub_model = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="b1", name="bash", arguments={"command": "echo from-worker"}),
                )
            ),
            ModelResponse(content="worker finished"),
        ]
    )
    runner = SubagentRunner(
        model=sub_model,
        workspace=tmp_path,
        environment_manager=manager,
        environment_name="docker",
    )
    sub_res = runner.run("run command", profile="worker")
    assert sub_res.content == "worker finished"
    assert docker_fake.commands == ["echo routed", "echo from-worker"]


def test_local_environment_kills_process_group_and_reaps_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """收到 KeyboardInterrupt 时应强杀整个子进程组并回收进程，不留孤儿进程。"""
    pid_file = tmp_path / "grandchild.pid"
    spawned: list[subprocess.Popen[str]] = []
    real_popen = subprocess.Popen

    def tracking_popen(*args: Any, **kwargs: Any) -> subprocess.Popen[str]:
        proc: subprocess.Popen[str] = real_popen(*args, **kwargs)
        spawned.append(proc)
        real_communicate = proc.communicate

        def interrupt_after_spawn(
            input: str | None = None,
            timeout: float | None = None,
        ) -> tuple[str, str]:
            del input, timeout
            deadline = time.monotonic() + 3.0
            while not pid_file.exists() or not pid_file.read_text(encoding="utf-8").strip():
                assert time.monotonic() < deadline, "grandchild pid file was not created"
                time.sleep(0.02)
            raise KeyboardInterrupt()

        monkeypatch.setattr(proc, "communicate", interrupt_after_spawn)
        # 保留原始引用以免 lint 提示未使用
        assert real_communicate is not None
        return proc

    monkeypatch.setattr(subprocess, "Popen", tracking_popen)

    env = LocalEnvironment()
    env.start(EnvironmentConfig(workspace=tmp_path, default_timeout=10.0))
    try:
        with pytest.raises(KeyboardInterrupt):
            env.execute(
                ExecutionRequest(
                    command=f"sleep 30 & echo $! > {pid_file}; wait",
                    timeout=10.0,
                )
            )
    finally:
        env.close()

    assert len(spawned) == 1
    assert spawned[0].poll() is not None

    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    deadline = time.monotonic() + 2.0
    alive = True
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild_pid, 0)
        except ProcessLookupError:
            alive = False
            break
        time.sleep(0.02)
    assert alive is False
