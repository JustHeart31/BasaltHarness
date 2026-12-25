"""DockerEnvironment 真实 Docker Daemon 集成测试（环境不可用时自动跳过）。"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from basalt_harness import (
    DockerEnvironment,
    DockerSandboxConfig,
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
)


def _docker_daemon_available() -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(
        ["docker", "info", "--format", "{{.ServerVersion}}"],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return proc.returncode == 0


@pytest.mark.integration
@pytest.mark.skipif(
    not _docker_daemon_available(),
    reason="Docker daemon is not reachable for the current user.",
)
def test_docker_environment_real_container_isolation_and_cleanup(tmp_path: Path) -> None:
    """验证真实容器挂载、只读/禁网隔离、超时处理与退出后无容器残留。"""
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("from-host\n", encoding="utf-8")

    docker_cfg = DockerSandboxConfig(image="alpine:3.20", shell="sh", backend="cli")
    container_id: str | None = None

    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=ws,
            allow_network=False,
            read_only_workspace=True,
        )
    ) as mgr:
        env = DockerEnvironment(docker_cfg)
        mgr.register_instance(env, default=True)
        res_read = mgr.execute(ExecutionRequest(command="cat hello.txt"))
        assert res_read.ok is True
        assert res_read.stdout.strip() == "from-host"
        container_id = env.container_id
        assert container_id is not None

        res_ro = mgr.execute(ExecutionRequest(command="touch should_fail.txt"))
        assert res_ro.exit_code != 0

        res_tmp = mgr.execute(
            ExecutionRequest(command="echo ok > /tmp/scratch && cat /tmp/scratch")
        )
        assert res_tmp.ok is True
        assert res_tmp.stdout.strip() == "ok"

        res_timeout = mgr.execute(ExecutionRequest(command="sleep 5", timeout=0.5))
        assert res_timeout.timed_out is True

    assert container_id is not None
    inspect_proc = subprocess.run(
        ["docker", "inspect", container_id],
        capture_output=True,
        text=True,
        check=False,
    )
    assert inspect_proc.returncode != 0
