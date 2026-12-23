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


def test_shell_session_large_output_tail_scan_stays_linear_and_fast(tmp_path: Path) -> None:
    """P1-9: 兆级 stdout/stderr 双流输出应采用尾部窗口检索哨兵，保持 O(N) 线性耗时。"""
    session = ShellSession(session_id="perf-tail")
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=15.0))
    try:
        res = session.execute(
            ExecutionRequest(
                command=(
                    'python3 -c "import sys; '
                    "sys.stdout.write('A' * 2_000_000); sys.stdout.flush(); "
                    "sys.stderr.write('B' * 2_000_000); sys.stderr.flush()\""
                ),
                timeout=10.0,
            )
        )
        assert res.ok is True
        assert len(res.stdout) == 2_000_000
        assert len(res.stderr) == 2_000_000
        assert res.elapsed_seconds < 5.0
    finally:
        session.close()


def test_shell_session_request_cwd_restores_pwd_and_failed_cd_skips_command(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1-10 & P1-13: request.cwd 仅单次生效并恢复 $PWD；cd 失败时跳过命令并返回非零码。"""
    sub1 = tmp_path / "sub1"
    sub2 = tmp_path / "sub2"
    sub1.mkdir()
    sub2.mkdir()

    session = ShellSession(session_id="cwd-restore")
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    try:
        # 持久化 cd 到 sub1
        assert session.execute(ExecutionRequest(command="cd sub1")).ok is True
        assert session.execute(ExecutionRequest(command="pwd")).stdout.strip() == str(
            sub1.resolve()
        )

        # P1-13: 单次 request.cwd 切到 sub2 执行（甚至命令内再 cd ..），结束后必须恢复为 sub1
        one_off = session.execute(ExecutionRequest(command="pwd && cd ..", cwd="sub2"))
        assert one_off.ok is True
        assert one_off.stdout.strip() == str(sub2.resolve())
        after_pwd = session.execute(ExecutionRequest(command="pwd"))
        assert after_pwd.ok is True
        assert after_pwd.stdout.strip() == str(sub1.resolve())

        # P1-10: 模拟路径解析通过但 bash 执行 cd 时目录已消失，必须跳过 eval 并返回非零退出码
        vanished = tmp_path / "vanished_dir"
        marker = tmp_path / "should_not_exist.txt"
        monkeypatch.setattr(
            "basalt_harness.sandbox.session._resolve_cwd_with_boundary",
            lambda _ws, _cwd: (vanished, None),
        )
        failed = session.execute(
            ExecutionRequest(
                command=f"echo RAN > {marker}",
                cwd="vanished_dir",
            )
        )
        assert failed.ok is False
        assert failed.exit_code != 0
        assert not marker.exists()
        assert session.is_alive is True

        # 会话 $PWD 保持 sub1 不受破坏
        monkeypatch.undo()
        still_sub1 = session.execute(ExecutionRequest(command="pwd"))
        assert still_sub1.ok is True
        assert still_sub1.stdout.strip() == str(sub1.resolve())
    finally:
        session.close()


def test_shell_session_background_child_with_shell_exit_returns_real_code_fast(
    tmp_path: Path,
) -> None:
    """P1-11: 后台子进程继承 stdout/stderr 且主 shell exit 时，不应挂满超时并应返回真实退出码。"""
    pid_file = tmp_path / "bg.pid"
    session = ShellSession(session_id="bg-exit")
    session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    try:
        res0 = session.execute(
            ExecutionRequest(
                command=f"echo before_exit; echo err_line >&2; sleep 10 & echo $! > {pid_file}; exit 0",
                timeout=5.0,
            )
        )
        assert res0.timed_out is False
        assert res0.exit_code == 0
        assert "before_exit\n" in res0.stdout
        assert "err_line\n" in res0.stderr
        assert res0.elapsed_seconds < 2.0
        assert session.is_alive is False

        # 后台子进程所在进程组已被终止
        bg_pid = int(pid_file.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 2.0
        still_running = True
        while time.monotonic() < deadline:
            try:
                os.kill(bg_pid, 0)
            except ProcessLookupError:
                still_running = False
                break
            time.sleep(0.02)
        assert still_running is False

        # 非零退出码同样快速精准返回，且下一次调用自动自愈
        res17 = session.execute(
            ExecutionRequest(command="sleep 10 & exit 17", timeout=5.0),
        )
        assert res17.timed_out is False
        assert res17.exit_code == 17
        assert res17.elapsed_seconds < 2.0

        healed = session.execute(ExecutionRequest(command="echo healed"))
        assert healed.ok is True
        assert healed.stdout == "healed\n"
    finally:
        session.close()


def test_shell_session_setup_commands_reapplied_on_respawn_reset_and_secondary_sessions(
    tmp_path: Path,
) -> None:
    """P1-12: setup_commands 在首次启动不重复跑，且在超时/退出自愈、reset 与次级命名会话均重新执行。"""
    init_log = tmp_path / "setup_runs.log"

    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=tmp_path,
            default_timeout=5.0,
            setup_commands=(
                "export BASALT_SETUP=active",
                f"echo init >> {init_log}",
            ),
        )
    ) as env_mgr:
        env_mgr.register_factory("session", SessionLocalEnvironment, default=True)

        # 1) 首次启动：仅运行一次 setup_commands（绝不双跑）
        r1 = env_mgr.execute("echo $BASALT_SETUP")
        assert r1.ok is True
        assert r1.stdout == "active\n"
        assert len(init_log.read_text(encoding="utf-8").splitlines()) == 1

        # 2) 超时自愈后：setup_commands 必须重新生效
        t_res = env_mgr.execute(ExecutionRequest(command="sleep 5 & wait", timeout=0.1))
        assert t_res.timed_out is True
        r2 = env_mgr.execute("echo $BASALT_SETUP")
        assert r2.ok is True
        assert r2.stdout == "active\n"
        assert len(init_log.read_text(encoding="utf-8").splitlines()) == 2

        # 3) 显式 exit 自愈后：setup_commands 必须重新生效
        e_res = env_mgr.execute("exit 9")
        assert e_res.exit_code == 9
        r3 = env_mgr.execute("echo $BASALT_SETUP")
        assert r3.ok is True
        assert r3.stdout == "active\n"
        assert len(init_log.read_text(encoding="utf-8").splitlines()) == 3

        # 4) reset_session 与次级命名会话：均自动执行 setup_commands
        env = env_mgr.acquire("session")
        assert isinstance(env, SessionLocalEnvironment)
        env.reset_session()
        r4 = env_mgr.execute("echo $BASALT_SETUP")
        assert r4.ok is True
        assert r4.stdout == "active\n"
        assert len(init_log.read_text(encoding="utf-8").splitlines()) == 4

        r_sec = env.execute_in_session(
            ExecutionRequest(command="echo $BASALT_SETUP"),
            session_id="secondary",
        )
        assert r_sec.ok is True
        assert r_sec.stdout == "active\n"
        assert len(init_log.read_text(encoding="utf-8").splitlines()) == 5

    # 直接构造 ShellSession(setup_commands=...) 时，exit 重建同样保留 setup 状态
    direct_session = ShellSession(
        session_id="direct-setup",
        setup_commands=("export DIRECT_READY=yes",),
    )
    direct_session.start(EnvironmentConfig(workspace=tmp_path, default_timeout=5.0))
    try:
        assert direct_session.execute(ExecutionRequest(command="echo $DIRECT_READY")).stdout == (
            "yes\n"
        )
        assert direct_session.execute(ExecutionRequest(command="exit 0")).exit_code == 0
        assert direct_session.execute(ExecutionRequest(command="echo $DIRECT_READY")).stdout == (
            "yes\n"
        )
    finally:
        direct_session.close()

    # setup_commands 失败时 fail-closed，不留存已启动实例
    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=tmp_path,
            setup_commands=("false",),
        )
    ) as fail_mgr:
        fail_mgr.register_factory("session", SessionLocalEnvironment, default=True)
        with pytest.raises(SandboxEnvironmentError, match="Setup command failed"):
            fail_mgr.execute("echo hi")
        assert fail_mgr.active_names == ()
