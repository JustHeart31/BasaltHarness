# ADR-016: 统一执行环境接口与 EnvironmentManager

- **日期**：2026-12-22
- **状态**：Accepted

## 背景与思路

在完成核心协议、模型适配器、工具调度、三层记忆和同步 Subagent 后，BasaltHarness 的命令执行仍直接运行在宿主机 `subprocess` 上，缺乏统一的“执行环境 / 沙箱”抽象层。为了后续平滑接入多种运行后端并支持隔离并发执行，第一步先抽离**与具体后端无关的统一环境接口与管理器**：

- 后续计划逐步接入的后端包括：`local`（本机隔离子进程）、`worktree`（`git worktree` / 临时目录工作区隔离副本）、`docker`（容器沙箱）、`ssh`（远程主机），以及按需扩展 `bwrap` / MicroVM / 云端沙箱。
- 本阶段只固定协议契约与管理器编排，不提前绑定具体后端实现，也不改动现有 `BashTool` 与 `cli.py`。

## 决策方案

1. **统一契约与协议（`src/basalt_harness/sandbox/base.py`）**：
   - `EnvironmentConfig`：承载工作区路径、环境变量、默认超时、网络开关、只读工作区标志、启动准备命令 `setup_commands` 以及后端专属 `options`（内部映射均冻结为只读 `MappingProxyType`）。
   - `ExecutionRequest`：统一单次执行请求（`command`、`cwd`、临时 `env`、`timeout`、`stdin`）。
   - `ExecutionResult`：统一返回结构（`exit_code`、`stdout`、`stderr`、`timed_out`、`elapsed_seconds`、`environment`、`metadata`），提供 `ok` 属性与 `format_output()` 截断格式化。
   - `ExecutionEnvironment` 协议：`name`、`is_started`、`start(config)`、`execute(request)`、`close()`；配合 `EnvironmentFactory` 支持按需创建。
   - `SandboxEnvironmentError`：统一封装注册、启动、依赖注入与清理异常。
2. **统一环境管理器（`src/basalt_harness/sandbox/manager.py`）**：
   - 支持 `register_factory()`（推荐，惰性实例化）与 `register_instance()`，以及 `unregister()`、`set_default()`。
   - **三级依赖注入**：`acquire()` 按 `base_config -> 注册 config -> 单次 config` 合并生效配置；首次启动时按序执行 `setup_commands`，任一失败立即 `close()` 并抛 `SandboxEnvironmentError`（fail-closed）。
   - **统一执行与结果归一化**：`execute()` 自动合并环境级与请求级 `env`、填充默认 `timeout`、补齐 `environment` 名称与耗时兜底。
   - **生命周期管理**：支持 `with EnvironmentManager(...)`；`close(name)` 关闭后工厂注册可重建；`close_all()` 在单个环境关闭失败时仍继续清理其余环境并汇总异常。

## 备选方案与取舍

- **一步到位把 `local`/`docker`/`ssh` 和 `BashTool` 全接完**：容易在抽象尚未稳固时把后端细节泄漏进协议；分步先固化接口与管理器并通过 Fake 后端验证，后续每个后端都可独立演进。
- **使用可变 dict 作为配置字段**：容易在多环境共享 `base_config` 时被意外篡改；使用 `MappingProxyType` 冻结保证隔离性与确定性。

## 验证方式

- `tests/unit/test_sandbox_manager.py`：离线使用 Fake 环境模拟 `local`、`worktree`、`docker`、`ssh` 验证参数校验、只读保护、配置三级合并、惰性启动、`setup_commands` fail-closed、跨环境统一执行与 `close_all()` 异常汇总。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与全部离线单测通过。