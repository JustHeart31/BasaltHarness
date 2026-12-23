"""有状态终端（ShellSession / ShellSessionManager / SessionLocalEnvironment）离线测试。"""

import os
import selectors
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
    LocalEnvironment,
    ModelResponse,
    SandboxEnvironmentError,
    SessionLocalEnvironment,
    ShellSession,
    ShellSessionManager,
    cli,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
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


def test_shell_session_persists_cwd_env_and_functions(tmp_path: Path) -> None:
    """连续命令应保留 cwd、环境变量与 shell 函数。"""
    pkg_dir = tmp_path / "pkg"
    pkg_dir.mkdir()

    session = ShellSession(session_id="persist-test")
    with pytest.raises(SandboxEnvironmentError, match="must be started"):
        session.execute(ExecutionRequest(command="echo hi"))

    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    try:
        assert session.is_alive is True
        r1 = session.execute(ExecutionRequest(command="cd pkg && export FOO=bar_val"))
        assert r1.ok is True
        assert r1.metadata["session_id"] == "persist-test"

        r2 = session.execute(ExecutionRequest(command="pwd && echo $FOO"))
        assert r2.ok is True
        assert str(pkg_dir.resolve()) in r2.stdout
        assert "bar_val" in r2.stdout

        r3 = session.execute(ExecutionRequest(command="greet() { echo hi:$1; }"))
        assert r3.ok is True
        r4 = session.execute(ExecutionRequest(command="greet basalt"))
        assert r4.ok is True
        assert r4.stdout == "hi:basalt\n"
        assert session.command_count == 4
    finally:
        session.close()
        session.close()
    assert session.is_alive is False


def test_shell_session_output_boundaries_and_large_dual_pipe_no_deadlock(
    tmp_path: Path,
) -> None:
    """无尾换行精确还原、stdout/stderr 分离、双管道大输出 (>100KB) 不死锁。"""
    session = ShellSession()
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=10.0))
    try:
        no_nl = session.execute(ExecutionRequest(command="printf 'abc'"))
        assert no_nl.ok is True
        assert no_nl.stdout == "abc"
        assert no_nl.stderr == ""

        sep = session.execute(ExecutionRequest(command="printf 'out1'; printf 'err1' >&2"))
        assert sep.ok is True
        assert sep.stdout == "out1"
        assert sep.stderr == "err1"

        # 确认下一轮不会有上轮残留
        clean = session.execute(ExecutionRequest(command="echo clean"))
        assert clean.stdout == "clean\n"
        assert clean.stderr == ""

        # 同时向 stdout 与 stderr 输出 >120KB，验证 selectors 非阻塞读取不死锁
        big = session.execute(
            ExecutionRequest(
                command=(
                    'python3 -c "import sys; '
                    "sys.stdout.write('O' * 120000); sys.stdout.flush(); "
                    "sys.stderr.write('E' * 120000); sys.stderr.flush()\""
                )
            )
        )
        assert big.ok is True
        assert len(big.stdout) == 120_000
        assert len(big.stderr) == 120_000
    finally:
        session.close()


def test_shell_session_recovers_from_syntax_error_exit_and_timeout(tmp_path: Path) -> None:
    """非零码、未闭合引号语法错误、exit 与超时强杀后会话均应保持可用或自动自愈。"""
    session = ShellSession()
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    try:
        nonzero = session.execute(ExecutionRequest(command="echo fail >&2; false"))
        alive_after_nonzero = session.is_alive
        assert nonzero.ok is False
        assert nonzero.exit_code == 1
        assert "fail" in nonzero.stderr
        assert alive_after_nonzero is True

        # 未闭合引号不应卡死在 PS2 续行提示符
        syntax_err = session.execute(ExecutionRequest(command='echo "unclosed', timeout=2.0))
        alive_after_syntax = session.is_alive
        assert syntax_err.ok is False
        assert syntax_err.timed_out is False
        assert syntax_err.stderr
        assert alive_after_syntax is True

        after_err = session.execute(ExecutionRequest(command="echo recovered"))
        assert after_err.ok is True
        assert after_err.stdout == "recovered\n"

        # 用户显式 exit 7：返回真实退出码，下一条命令自动重启新进程
        exited = session.execute(ExecutionRequest(command="export GONE=1; exit 7"))
        alive_after_exit = session.is_alive
        assert exited.exit_code == 7
        assert exited.timed_out is False
        assert alive_after_exit is False

        respawned = session.execute(ExecutionRequest(command="echo gone=${GONE:-EMPTY}"))
        alive_after_respawn = session.is_alive
        assert respawned.ok is True
        assert "gone=EMPTY" in respawned.stdout
        assert alive_after_respawn is True

        # 超时强杀整组并自动重建
        session.execute(ExecutionRequest(command="export TEMP_STATE=123"))
        timed = session.execute(ExecutionRequest(command="sleep 5 & wait", timeout=0.1))
        alive_after_timeout = session.is_alive
        assert timed.timed_out is True
        assert timed.ok is False
        assert timed.elapsed_seconds < 2.0
        assert alive_after_timeout is False

        after_timeout = session.execute(ExecutionRequest(command="echo state=${TEMP_STATE:-NONE}"))
        assert after_timeout.ok is True
        assert "state=NONE" in after_timeout.stdout
    finally:
        session.close()


def test_shell_session_stdin_temp_env_sanitization_and_cwd_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 stdin 与状态保留兼容、环境变量去敏、临时变量不污染会话及 cwd 越界拦截。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-never-leak-session-12345")
    sub = tmp_path / "sub"
    sub.mkdir()

    session = ShellSession()
    session.start(EnvironmentConfig(workspace=tmp_path, env={"BASE_VAR": "base"}))
    try:
        # stdin 透传且在同一会话中保留 export 与 cd
        r_stdin = session.execute(
            ExecutionRequest(
                command="cat && export FROM_STDIN=kept && cd sub",
                stdin="payload-line\n",
            )
        )
        assert r_stdin.ok is True
        assert r_stdin.stdout == "payload-line\n"

        r_check = session.execute(
            ExecutionRequest(
                command="pwd && echo secret=${OPENAI_API_KEY:-MISSING} && echo kept=$FROM_STDIN"
            )
        )
        assert r_check.ok is True
        assert str(sub.resolve()) in r_check.stdout
        assert "secret=MISSING" in r_check.stdout
        assert "kept=kept" in r_check.stdout

        # ExecutionRequest.env 仅对单次命令生效，结束后恢复原状
        r_temp = session.execute(
            ExecutionRequest(
                command="echo req=$REQ_ONLY base=$BASE_VAR",
                env={"REQ_ONLY": "once", "BASE_VAR": "temp"},
            )
        )
        assert r_temp.ok is True
        assert r_temp.stdout == "req=once base=temp\n"

        r_after = session.execute(
            ExecutionRequest(command="echo req=${REQ_ONLY:-UNSET} base=$BASE_VAR")
        )
        assert r_after.ok is True
        assert r_after.stdout == "req=UNSET base=base\n"

        # cwd 越界拦截
        escape = session.execute(ExecutionRequest(command="pwd", cwd=".."))
        assert escape.ok is False
        assert "escapes workspace" in escape.stderr
    finally:
        session.close()


def test_shell_session_manager_and_environment_integration(tmp_path: Path) -> None:
    """验证多会话隔离、reset、with 自动清理及 SessionLocalEnvironment + BashTool 联调。"""
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    with ShellSessionManager(base_config=EnvironmentConfig(workspace=tmp_path)) as mgr:
        mgr.execute("cd a && export TAG=alpha", session_id="s1")
        mgr.execute("cd b && export TAG=beta", session_id="s2")
        assert set(mgr.active_session_ids) == {"s1", "s2"}

        assert "alpha" in mgr.execute("echo $TAG", session_id="s1").stdout
        assert "beta" in mgr.execute("echo $TAG", session_id="s2").stdout

        mgr.reset("s1")
        assert mgr.execute("echo ${TAG:-RESET}", session_id="s1").stdout == "RESET\n"
        assert mgr.execute("echo $TAG", session_id="s2").stdout == "beta\n"

    assert not mgr.active_session_ids

    # SessionLocalEnvironment + EnvironmentManager + BashTool 联调
    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=tmp_path,
            setup_commands=("export BASALT_READY=yes",),
        )
    ) as env_mgr:
        env_mgr.register_factory("session", SessionLocalEnvironment, default=True)
        bash = BashTool(cwd=tmp_path, environment_manager=env_mgr, environment_name="session")
        out1 = bash.execute({"command": "echo ready=$BASALT_READY && cd a && export STEP=done"})
        assert "ready=yes" in out1
        out2 = bash.execute({"command": "pwd && echo step=$STEP"})
        assert str(dir_a.resolve()) in out2
        assert "step=done" in out2


def test_cli_env_flag_selects_session_or_local(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI 默认使用 session 有状态终端，并支持 --env local 切换无状态模式。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "proj"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: _StubModel([ModelResponse(content="session ok")])),
    )
    assert cli.main(["--cwd", str(workspace), "--quiet", "hi"]) == 0
    assert capsys.readouterr().out == "session ok\n"

    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: _StubModel([ModelResponse(content="local ok")])),
    )
    assert cli.main(["--cwd", str(workspace), "--env", "local", "--quiet", "hi"]) == 0
    assert capsys.readouterr().out == "local ok\n"


def test_bash_tool_schema_exposes_persistent_session_semantics(tmp_path: Path) -> None:
    """当 EnvironmentManager 指向有状态会话时，BashTool.schema 应显式告知模型 cwd/env 会持久化。"""
    mgr = EnvironmentManager(base_config=EnvironmentConfig(workspace=tmp_path))
    mgr.register_factory("session", SessionLocalEnvironment, default=True)
    mgr.register_factory("local", LocalEnvironment, default=False)

    assert mgr.is_stateful() is True
    assert mgr.is_stateful("session") is True
    assert mgr.is_stateful("local") is False
    # 探测不应提前启动任何环境
    assert mgr.active_names == ()

    session_bash = BashTool(cwd=tmp_path, environment_manager=mgr)
    local_bash = BashTool(cwd=tmp_path, environment_manager=mgr, environment_name="local")

    assert "persistent bash session" in session_bash.schema.description
    assert "persist across calls" in session_bash.schema.description
    assert "persistent bash session" not in local_bash.schema.description


def test_shell_session_destroys_process_and_recovers_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """ShellSession 执行中被 KeyboardInterrupt 中断时应销毁进程组，下一条命令干净重建且不泄漏哨兵。"""
    pid_file = tmp_path / "session_child.pid"
    session = ShellSession(session_id="interrupt-test")
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=10.0))
    try:
        setup_res = session.execute(ExecutionRequest(command="export BEFORE_INT=1"))
        assert setup_res.ok is True

        real_selector_cls = selectors.DefaultSelector
        injected = False

        class _InterruptingSelector:
            def __init__(self) -> None:
                self._inner = real_selector_cls()

            def register(self, fileobj: Any, events: int, data: Any = None) -> Any:
                return self._inner.register(fileobj, events, data)

            def unregister(self, fileobj: Any) -> Any:
                return self._inner.unregister(fileobj)

            def select(self, timeout: float | None = None) -> list[tuple[Any, int]]:
                nonlocal injected
                end = time.monotonic() + (3.0 if timeout is None else timeout)
                while True:
                    if (
                        not injected
                        and pid_file.exists()
                        and pid_file.read_text(encoding="utf-8").strip()
                    ):
                        injected = True
                        raise KeyboardInterrupt()
                    rem = end - time.monotonic()
                    if rem <= 0:
                        return []
                    events = self._inner.select(timeout=min(rem, 0.02))
                    if events:
                        return events

            def close(self) -> None:
                self._inner.close()

        monkeypatch.setattr(selectors, "DefaultSelector", _InterruptingSelector)
        with pytest.raises(KeyboardInterrupt):
            session.execute(
                ExecutionRequest(
                    command=f"sleep 30 & echo $! > {pid_file}; wait; echo LATE_OUTPUT",
                    timeout=10.0,
                )
            )
        monkeypatch.setattr(selectors, "DefaultSelector", real_selector_cls)

        assert session.is_alive is False

        # 被中断的子进程必须已经连同进程组一并终止
        child_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        child_alive = True
        while time.monotonic() < deadline:
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                child_alive = False
                break
            time.sleep(0.02)
        assert child_alive is False

        # 下一条命令应立即重建干净会话，不残留旧状态、延迟输出或内部哨兵
        next_res = session.execute(
            ExecutionRequest(
                command="echo CLEAN_NEXT state=${BEFORE_INT:-NONE}",
                timeout=3.0,
            )
        )
        assert next_res.ok is True
        assert next_res.stdout == "CLEAN_NEXT state=NONE\n"
        assert next_res.stderr == ""
        assert "LATE_OUTPUT" not in next_res.stdout
        assert "__BASALT_OUT_" not in next_res.stdout
        assert next_res.elapsed_seconds < 1.5
    finally:
        session.close()
