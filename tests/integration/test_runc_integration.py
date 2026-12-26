"""RuncEnvironment 真实 OCI/runc 运行时集成测试（未配置 rootfs 或缺少 runc 时自动跳过）。"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from basalt_harness import (
    EnvironmentConfig,
    EnvironmentManager,
    ExecutionRequest,
    RuncEnvironment,
    RuncSandboxConfig,
)


def _resolve_test_rootfs() -> Path | None:
    raw = os.environ.get("BASALT_RUNC_ROOTFS", "").strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser().resolve()
    return candidate if candidate.is_dir() else None


@pytest.mark.integration
@pytest.mark.skipif(
    shutil.which("runc") is None or _resolve_test_rootfs() is None,
    reason="Requires `runc` in PATH and BASALT_RUNC_ROOTFS pointing to an OCI rootfs directory.",
)
def test_runc_environment_real_container_isolation_and_cleanup(tmp_path: Path) -> None:
    """验证真实 OCI/runc 容器挂载、只读/可写 /tmp、超时处理与退出后 bundle 清理。"""
    rootfs = _resolve_test_rootfs()
    assert rootfs is not None

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "hello.txt").write_text("from-host-runc\n", encoding="utf-8")

    runc_cfg = RuncSandboxConfig(
        rootfs=rootfs,
        bundle_parent=tmp_path / "bundles",
        rootless=(os.geteuid() != 0),
    )
    bundle_dir: Path | None = None

    with EnvironmentManager(
        base_config=EnvironmentConfig(
            workspace=ws,
            allow_network=False,
            read_only_workspace=True,
        )
    ) as mgr:
        env = RuncEnvironment(runc_cfg)
        mgr.register_instance(env, default=True)

        res_read = mgr.execute(ExecutionRequest(command="cat hello.txt"))
        assert res_read.ok is True
        assert res_read.stdout.strip() == "from-host-runc"
        bundle_dir = env.bundle_dir
        assert bundle_dir is not None
        assert (bundle_dir / "config.json").is_file()

        res_ro = mgr.execute(ExecutionRequest(command="touch should_fail.txt"))
        assert res_ro.exit_code != 0

        res_tmp = mgr.execute(
            ExecutionRequest(command="echo ok > /tmp/scratch && cat /tmp/scratch")
        )
        assert res_tmp.ok is True
        assert res_tmp.stdout.strip() == "ok"

        res_timeout = mgr.execute(ExecutionRequest(command="sleep 5", timeout=0.5))
        assert res_timeout.timed_out is True

    assert bundle_dir is not None
    assert not bundle_dir.exists()
