# ADR-021: 阶段二 OCI Runtime / runc 沙箱后端（RuncEnvironment）

- **日期**：2026-12-26
- **状态**：Accepted

## 背景与思路

在阶段一完成 `DockerEnvironment`（ADR-020）后，BasaltHarness 已具备基于 Docker Engine 的容器级隔离与自动回收闭环。但在 Docker Daemon 之上，OCI Bundle（`config.json`）、Linux Namespaces、挂载表、rootless UID/GID 映射、Cgroups 配额、Capabilities 与 Seccomp 规则均被高层引擎封装。

按照「阶段一 Docker → 阶段二 OCI Runtime / `runc` → 阶段三自研轻量 Runtime 原型」的三阶段演进路线，阶段二实现脱离 Docker Daemon 的 `RuncEnvironment`，直接面向 OCI Runtime Specification 构造 `config.json` 与临时 Bundle，并通过标准 `runc` 两阶段生命周期（`create -> start -> exec -> kill -> delete`）与 Linux 内核隔离机制交互。

## 决策方案

1. **纯函数 OCI Spec 构造器（`src/basalt_harness/sandbox/runc.py`）**：
   - `build_oci_spec()`：生成 OCI Runtime Spec `1.0.2` 字典，显式声明：
     - **Namespaces**：默认启用 `pid`、`ipc`、`uts`、`mount`；当 `allow_network=False` 时加入 `network` 命名空间实现断网隔离；当 `rootless=True` 时加入 `user` 命名空间并写入单用户 `uidMappings`/`gidMappings`。
     - **Mounts**：挂载 `/proc`、`/dev`（`tmpfs`）、`/dev/pts`、`/dev/shm`；rootless 模式对 `/sys` 使用 `rbind + ro`，rootful 模式挂载只读 `sysfs`；只读根文件系统下挂载可写 `tmpfs /tmp`（`noexec,nosuid,nodev`）；工作区以 `rbind` 挂载至 `/workspace`（随 `read_only_workspace` 切换 `ro`/`rw`）。
     - **内核面收敛**：默认清空全部 Linux Capabilities、启用 `noNewPrivileges`、配置 `maskedPaths`（如 `/proc/kcore`、`/sys/firmware`）与 `readonlyPaths`（如 `/proc/sys`），并通过 `build_default_seccomp_profile()` 拦截高危系统调用（`mount`、`ptrace`、`bpf`、`kexec_load`、`reboot`、`unshare` 等，返回 `EPERM`）。
     - **Cgroups 配额**：`RuncSandboxConfig.effective_cgroups_enabled` 在 rootless 模式默认关闭（避免无 cgroup v2 delegation 时启动失败），rootful 模式默认开启并写入 `memory.limit`、`pids.limit`、`cpu.quota`/`period`，亦可通过 `enable_cgroups` 显式覆盖。
2. **驱动解耦与 Fail-Closed 两阶段生命周期**：
   - `RuncBackend` 协议 + `RuncCLIBackend`（零外部依赖标准库实现）：封装 `runc [--root ...] create/start/exec/kill/delete`。`exec_command()` 运行于独立进程组，超时或收到 `BaseException` 时通过 `os.killpg(..., SIGKILL)` 清理进程树；`kill()` 与 `delete()` 对 `does not exist` / `not running` 幂等容忍。
   - `RuncEnvironment`：实现 `ExecutionEnvironment` 协议（`is_stateful = False`），对外暴露 `.oci_spec`（深拷贝）与 `.bundle_dir` 便于审阅与调试。`start()` 写入 `config.json` 后依次执行 `create -> start`，若 `start` 阶段失败立即 fail-closed 回滚执行 `kill --all` + `delete --force` 并删除临时 Bundle 目录；`execute()` 通过 `_resolve_container_cwd()` 映射宿主机工作区子路径并拦截越界目录，且不向容器注入任何宿主机环境变量；`close()` 幂等销毁容器与临时目录。
3. **CLI 装配（`src/basalt_harness/cli.py`）**：
   - `--env` 扩展为 `session | local | docker | runc`，新增 `--runc-rootfs` 与 `--runc-rootful`。
   - 选择 `--env runc` 时启动前即校验 `--runc-rootfs` 必填且为存在目录，同时将 `SubagentRunner` 约束在同一 `runc` 沙箱中，防止子任务逃逸至宿主机 `local`。

## 备选方案与取舍

- **自动下载或内置 rootfs 镜像**：会引入网络依赖、大体积二进制文件与镜像供应链问题；改为显式传入本地准备好的 `--runc-rootfs`（例如通过 `docker export` 或 Alpine minirootfs 解压生成），保持仓库纯净与离线可测。
- **在 `RuncEnvironment` 中强制开启 rootless cgroups**：普通 Linux 桌面/容器环境常缺少 systemd cgroup v2 delegation，直接开启会导致 `runc create` 报错；采用 `effective_cgroups_enabled = not rootless` 作为默认值并保留 `enable_cgroups` 显式开关，兼顾可用性与学习实验自由度。

## 验证方式

- `tests/unit/test_runc_environment.py`：100% 离线验证 `RuncSandboxConfig` 参数校验与选项合并、`build_oci_spec()`（rootless/rootful、namespaces、mounts、cgroups、capabilities、seccomp）、`RuncEnvironment` 两阶段生命周期与 fail-closed 回滚、密钥隔离与 `cwd` 越界拦截、`RuncCLIBackend` 参数构造与超时进程组强杀，以及 `EnvironmentManager`/`BashTool`/`cli.main(["--env", "runc", ...])` 端到端集成。
- `tests/integration/test_runc_integration.py`：标记 `@pytest.mark.integration`，当 `runc` 在 `PATH` 且设置了指向有效目录的 `BASALT_RUNC_ROOTFS` 时验证真实 OCI 容器运行、只读工作区、可写 `/tmp`、超时与 Bundle 清理；未配置时自动跳过。
