# ADR-020: 阶段一容器沙箱后端（DockerEnvironment）

- **日期**：2026-12-25
- **状态**：Accepted

## 背景与思路

在完成统一执行环境抽象（ADR-016）、`LocalEnvironment`（ADR-017）、`SessionLocalEnvironment`（ADR-018）与 `Workspace` 版本管理（ADR-019）后，宿主机执行环境虽具备进程组超时强杀与工作区路径校验，但 `bash` 命令体内部仍直接运行于宿主机内核与文件系统，且 `EnvironmentConfig.allow_network`、`read_only_workspace` 尚未有强制隔离约束。

按照「阶段一 Docker 沙箱 → 阶段二 OCI/runc → 阶段三自研轻量 Runtime 原型；生产高风险可切 gVisor/Firecracker」的三阶段演进路线，阶段一先落地符合 `ExecutionEnvironment` 协议的 `DockerEnvironment`，实现真正的容器级创建、执行、资源配额与自动回收闭环。

## 决策方案

1. **配置与驱动解耦（`src/basalt_harness/sandbox/docker.py`）**：
   - `DockerSandboxConfig`：不可变配置数据类，集中校验镜像、容器工作目录（默认 `/workspace`）、`shell`、内存限额（默认 `512m`）、CPU 配额（默认 `1.0`）、PIDs 上限（默认 `128`）、只读根文件系统 + `tmpfs /tmp`、`--cap-drop=ALL`、`no-new-privileges`、运行用户以及可选 OCI `runtime`（例如 `runsc` 启用 gVisor）。支持通过 `with_environment_options()` 接收 `EnvironmentConfig.options` 覆盖。
   - `DockerBackend` 协议 + 双后端实现：
     - `DockerSDKBackend`：按需懒加载可选依赖 `docker`（`pyproject.toml` 新增 `[project.optional-dependencies].docker = ["docker>=7.0"]`），通过 Docker Python SDK 管理容器生命周期，支持 `demux=True` 与原生多路复用流帧解析（兼容 `stdin`）。
     - `DockerCLIBackend`：零外部依赖标准库实现，直接通过 `subprocess` 调用 `docker run -d` / `docker exec` / `docker rm -f`，具备独立进程组超时与 `BaseException` 强杀保护。
     - `backend="auto"`（默认）优先在已安装 SDK 时走 `DockerSDKBackend`，未安装时自动回退 `DockerCLIBackend`，保持核心包零强制运行时依赖。
2. **安全边界与生命周期（`DockerEnvironment`）**：
   - **默认最小权限**：`allow_network=False` 映射 `--network none` / `network_disabled=True`；`read_only_workspace=True` 以 `:ro` 挂载工作区；容器内不继承宿主机环境变量（彻底杜绝宿主机密钥泄漏）；附加 `basalt.managed=true` 标签便于巡检清理。
   - **容器内工作目录边界**：`_resolve_container_cwd()` 支持将宿主机工作区子路径自动映射到 `/workspace/...`，并拒绝跳出 `/workspace` 的相对或绝对路径。
   - **幂等回收**：`close()` 强制移除容器并容忍 `No such container` / `NotFound`，配合 `with EnvironmentManager(...)` 保证异常退出不留孤儿容器。
3. **CLI 装配（`src/basalt_harness/cli.py`）**：
   - `--env` 扩展为 `session | local | docker`，新增 `--docker-image`、`--docker-runtime`、`--allow-network`、`--read-only-workspace`。
   - 当主 Agent 运行在 `--env docker` 时，同步将 `SubagentRunner` 约束在同一 `docker` 沙箱环境内，避免子 Agent 逃逸回宿主机 `local`。

## 备选方案与取舍

- **强依赖 `docker` Python SDK**：会打破 `basalt-harness` 核心零运行时依赖原则；改为可选依赖 `[docker]` + `DockerCLIBackend` 零依赖兜底，既支持通过 SDK 学习引擎交互，又保证开箱可用。
- **直接一步实现 OCI/runc**：跳过容器控制面容易把镜像/网络/卷/回收等工程问题与底层 namespace/cgroup 细节混在一起；先通过 `DockerEnvironment` 固化 `ExecutionEnvironment` 的容器契约与安全参数，后续阶段二（`RuncEnvironment`）可直接复用同一接口无缝替换。

## 验证方式

- `tests/unit/test_docker_environment.py`：完全离线验证 `DockerSandboxConfig` 参数校验与选项合并、`DockerEnvironment` 安全默认值/密钥隔离/cwd 越界拦截/生命周期、`DockerCLIBackend` 命令参数与超时强杀、`DockerSDKBackend`（Fake `docker` 模块 + 多路复用流解析）以及 `EnvironmentManager`/`BashTool`/`cli.main(["--env", "docker", ...])` 集成。
- `tests/integration/test_docker_integration.py`：标记 `@pytest.mark.integration`，当宿主机 Docker Daemon 可访问时验证真实容器只读挂载、禁网、超时与退出清理；无权限或未运行 daemon 时自动跳过。
