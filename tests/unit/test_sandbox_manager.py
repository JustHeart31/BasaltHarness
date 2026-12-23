"""统一执行环境接口与 EnvironmentManager 离线单元测试。"""

from collections.abc import Callable
from pathlib import Path

import pytest

from basalt_harness import (
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
    merge_environment_config,
)


class _FakeEnvironment:
    """模拟 local / worktree / docker / ssh 等后端的确定性 Fake 执行环境。"""

    def __init__(
        self,
        name: str,
        *,
        handler: Callable[[ExecutionRequest], ExecutionResult] | None = None,
        fail_on_start: bool = False,
        fail_on_close: bool = False,
        report_environment: bool = False,
    ) -> None:
        self._name = name
        self._handler = handler
        self._fail_on_start = fail_on_start
        self._fail_on_close = fail_on_close
        self._report_environment = report_environment
        self._started = False
        self.start_count = 0
        self.close_count = 0
        self.received_configs: list[EnvironmentConfig] = []
        self.received_requests: list[ExecutionRequest] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def is_started(self) -> bool:
        return self._started

    def start(self, config: EnvironmentConfig) -> None:
        self.start_count += 1
        self.received_configs.append(config)
        if self._fail_on_start:
            raise RuntimeError("backend failed to start")
        self._started = True

    def execute(self, request: ExecutionRequest) -> ExecutionResult:
        self.received_requests.append(request)
        if self._handler is not None:
            return self._handler(request)
        return ExecutionResult(
            exit_code=0,
            stdout=f"[{self._name}] {request.command}",
            environment=self._name if self._report_environment else "",
        )

    def close(self) -> None:
        self.close_count += 1
        self._started = False
        if self._fail_on_close:
            raise RuntimeError("close error")


def test_data_contracts_validation_immutability_and_config_merge(tmp_path: Path) -> None:
    """验证配置/请求/结果的参数校验、只读保护、输出格式化与三级合并语义。"""
    with pytest.raises(ValueError, match="positive"):
        EnvironmentConfig(default_timeout=0)
    with pytest.raises(ValueError, match="non-empty"):
        EnvironmentConfig(env={"": "v"})
    with pytest.raises(ValueError, match="non-empty"):
        EnvironmentConfig(setup_commands=("  ",))
    with pytest.raises(ValueError, match="non-empty"):
        ExecutionRequest(command="   ")
    with pytest.raises(ValueError, match="positive"):
        ExecutionRequest(command="echo hi", timeout=-1)
    with pytest.raises(ValueError, match="non-negative"):
        ExecutionResult(exit_code=0, elapsed_seconds=-0.1)

    cfg = EnvironmentConfig(
        workspace=tmp_path,
        env={"A": "1"},
        default_timeout=10.0,
        setup_commands=("echo base",),
        options={"image": "python:3.12"},
    )
    with pytest.raises(TypeError):
        cfg.env["B"] = "2"  # type: ignore[index]

    merged = merge_environment_config(
        cfg,
        EnvironmentConfig(
            env={"A": "override", "B": "2"},
            default_timeout=20.0,
            allow_network=True,
            setup_commands=("echo base", "echo extra"),
            options={"cpus": 2},
        ),
    )
    assert merged.workspace == tmp_path
    assert dict(merged.env) == {"A": "override", "B": "2"}
    assert merged.default_timeout == 20.0
    assert merged.allow_network is True
    assert merged.setup_commands == ("echo base", "echo extra")
    assert dict(merged.options) == {"image": "python:3.12", "cpus": 2}

    ok_res = ExecutionResult(exit_code=0, stdout="hello\n")
    assert ok_res.ok is True
    assert ok_res.format_output() == "exit_code: 0\nstdout:\nhello"

    timeout_res = ExecutionResult(exit_code=-1, stdout="A" * 100, timed_out=True)
    assert timeout_res.ok is False
    formatted = timeout_res.format_output(max_output_chars=20)
    assert formatted.startswith("Error: command timed out.")
    assert "[truncated 80 chars]" in formatted


def test_registry_default_selection_and_error_cases() -> None:
    """验证环境注册、默认切换、注销及空/重复/未知环境错误处理。"""
    manager = EnvironmentManager()
    initial_default = manager.default_name
    assert not manager.names
    assert initial_default is None

    with pytest.raises(SandboxEnvironmentError, match="No default"):
        manager.execute("echo hi")

    local_env = _FakeEnvironment("local")
    docker_env = _FakeEnvironment("docker")
    manager.register_instance(local_env)
    manager.register_instance(docker_env, default=True)

    assert manager.names == ("local", "docker")
    assert manager.default_name == "docker"

    with pytest.raises(ValueError, match="non-empty"):
        manager.register_instance(_FakeEnvironment(" "))
    with pytest.raises(ValueError, match="already registered"):
        manager.register_instance(_FakeEnvironment("local"))
    with pytest.raises(SandboxEnvironmentError, match="Unknown environment"):
        manager.set_default("missing")

    manager.set_default("local")
    assert manager.default_name == "local"

    # 注销当前默认环境后，应自动切到剩余环境
    assert manager.unregister("local") is True
    assert manager.unregister("local") is False
    assert manager.default_name == "docker"


def test_lazy_startup_dependency_injection_and_setup_commands_fail_closed(
    tmp_path: Path,
) -> None:
    """验证工厂惰性实例化、三级依赖注入、setup_commands 仅跑一次及失败自动清理。"""
    created: list[_FakeEnvironment] = []

    def _make_docker() -> _FakeEnvironment:
        env = _FakeEnvironment("docker")
        created.append(env)
        return env

    manager = EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=tmp_path,
            env={"BASE": "1", "SHARED": "base"},
            default_timeout=15.0,
            setup_commands=("echo init-base",),
        )
    )
    manager.register_factory(
        "docker",
        _make_docker,
        config=EnvironmentConfig(
            env={"SHARED": "env", "REG": "2"},
            default_timeout=25.0,
            setup_commands=("echo init-docker",),
            options={"image": "ubuntu:24.04"},
        ),
    )

    # 注册阶段不得提前创建或启动环境
    assert created == []
    assert not manager.active_names

    res1 = manager.execute(
        ExecutionRequest(command="pytest", env={"SHARED": "req", "REQ": "3"}),
        config=EnvironmentConfig(env={"CALL": "4"}, default_timeout=40.0),
    )
    assert res1.ok is True
    assert len(created) == 1
    env = created[0]
    assert env.start_count == 1
    assert manager.active_names == ("docker",)

    # 首次启动收到三级合并配置，并按顺序执行 setup_commands
    started_cfg = env.received_configs[0]
    assert started_cfg.workspace == tmp_path
    assert dict(started_cfg.env) == {"BASE": "1", "SHARED": "env", "REG": "2", "CALL": "4"}
    assert started_cfg.default_timeout == 40.0
    assert dict(started_cfg.options) == {"image": "ubuntu:24.04"}

    assert [req.command for req in env.received_requests] == [
        "echo init-base",
        "echo init-docker",
        "pytest",
    ]
    user_req = env.received_requests[-1]
    assert user_req.timeout == 40.0
    assert dict(user_req.env) == {
        "BASE": "1",
        "SHARED": "req",
        "REG": "2",
        "CALL": "4",
        "REQ": "3",
    }

    # 第二次执行复用已启动实例，不重复执行 setup_commands
    manager.execute("ruff check")
    assert env.start_count == 1
    assert env.received_requests[-1].command == "ruff check"

    # setup_commands 失败时必须 fail-closed：自动 close 且释放工厂实例
    failing_instances: list[_FakeEnvironment] = []

    def _make_failing() -> _FakeEnvironment:
        inst = _FakeEnvironment(
            "ssh",
            handler=lambda req: ExecutionResult(exit_code=1, stderr="pip failed"),
        )
        failing_instances.append(inst)
        return inst

    manager.register_factory(
        "ssh",
        _make_failing,
        config=EnvironmentConfig(setup_commands=("pip install missing",)),
    )
    with pytest.raises(SandboxEnvironmentError, match="Setup command failed"):
        manager.execute("echo hi", env_name="ssh")
    assert len(failing_instances) == 1
    assert failing_instances[0].close_count == 1
    assert failing_instances[0].is_started is False
    assert "ssh" not in manager.active_names


def test_unified_execution_and_close_lifecycle_across_environments() -> None:
    """同一管理器可调度 local/worktree/docker/ssh，并在异常时仍完整清理全部资源。"""
    envs = {
        "local": _FakeEnvironment("local", report_environment=True),
        "worktree": _FakeEnvironment("worktree"),
        "docker": _FakeEnvironment("docker", fail_on_close=True),
        "ssh": _FakeEnvironment("ssh"),
    }

    with (
        pytest.raises(SandboxEnvironmentError, match="docker"),
        EnvironmentManager(base_config=EnvironmentConfig(default_timeout=12.0)) as manager,
    ):
        for idx, env_obj in enumerate(envs.values()):
            manager.register_instance(env_obj, default=(idx == 0))

        results = [manager.execute(f"cmd-{name}", env_name=name) for name in envs]
        assert [r.environment for r in results] == ["local", "worktree", "docker", "ssh"]
        assert all(r.ok for r in results)
        assert all(r.elapsed_seconds >= 0 for r in results)
        assert all(env.received_requests[0].timeout == 12.0 for env in envs.values())

    # 即使 docker close() 抛错，其他环境也已被关闭且异常被汇总
    assert all(env.close_count == 1 for env in envs.values())


def test_close_rebuilds_factory_and_aggregates_close_errors() -> None:
    """验证单个 close 后工厂可重建，以及 close_all 汇总多个关闭错误。"""
    created: list[_FakeEnvironment] = []

    def _make() -> _FakeEnvironment:
        inst = _FakeEnvironment("worktree")
        created.append(inst)
        return inst

    manager = EnvironmentManager()
    manager.register_factory("worktree", _make)
    manager.execute("echo 1")
    assert len(created) == 1

    manager.close("worktree")
    assert created[0].close_count == 1
    assert not manager.active_names

    # 再次执行会通过工厂重建全新实例
    manager.execute("echo 2")
    assert len(created) == 2
    assert manager.active_names == ("worktree",)

    # 汇总关闭异常
    manager.register_instance(_FakeEnvironment("bad-a", fail_on_close=True))
    manager.register_instance(_FakeEnvironment("bad-b", fail_on_close=True))
    manager.execute("x", env_name="bad-a")
    manager.execute("y", env_name="bad-b")
    with pytest.raises(SandboxEnvironmentError, match="bad-a") as exc_info:
        manager.close_all()
    assert "bad-b" in str(exc_info.value)
    assert created[1].close_count == 1


def test_manager_skips_duplicate_setup_commands_when_environment_handles_them(
    tmp_path: Path,
) -> None:
    """当环境声明 handles_setup_commands=True 时，EnvironmentManager.acquire 不重复执行 setup_commands。"""

    class _SelfSetupEnvironment(_FakeEnvironment):
        handles_setup_commands: bool = True

    env = _SelfSetupEnvironment("self-setup")
    manager = EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=tmp_path,
            setup_commands=("export FOO=1",),
        )
    )
    manager.register_instance(env, default=True)

    res = manager.execute("echo run")
    assert res.ok is True
    assert env.start_count == 1
    assert env.received_configs[0].setup_commands == ("export FOO=1",)
    # 仅收到业务命令，未在 acquire() 中二次调用 setup_commands
    assert [req.command for req in env.received_requests] == ["echo run"]
