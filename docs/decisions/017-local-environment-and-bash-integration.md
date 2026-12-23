# ADR-017: LocalEnvironment 与 BashTool 统一执行链路接入

- **日期**：2026-12-23
- **状态**：Accepted

## 背景与思路

在 [ADR-016](016-sandbox-environment-manager.md) 建立 `ExecutionEnvironment` 协议与 `EnvironmentManager` 之后，本步落地首个真实后端 `LocalEnvironment`，并将 `BashTool`、`create_default_tool_handler()`、`SubagentRunner` 与 `cli.py` 全部接入统一执行链路。

本步目标是在保持零外部依赖与 100% 向后兼容的前提下，立住本地命令执行的基础安全基线，并为后续接入 `WorktreeEnvironment`、`DockerEnvironment`、`SSHEnvironment` 打通无侵入替换通道。

## 决策方案

1. **`LocalEnvironment` 核心机制（`src/basalt_harness/sandbox/local.py`）**：
   - **进程组隔离与超时强杀**：以 `start_new_session=True` 启动子进程；超时时对进程组执行 `os.killpg(pid, SIGKILL)`（失败回退 `proc.kill()`），防止后台派生子进程残留。
   - **环境变量去敏（`build_sanitized_env()`）**：
     - 默认模式（`inherit_host_env=True`）：保留 `PATH`/`HOME`/`VIRTUAL_ENV` 等日常开发变量，但自动剔除匹配敏感规则（`API_KEY`、`SECRET`、`TOKEN`、`PASSWORD`、`PASSWD`、`PRIVATE_KEY`、`CREDENTIAL`、`AUTH`）的宿主机环境变量，再叠加显式注入的 `config.env` 与 `request.env`。
     - 严格模式（`inherit_host_env=False` 或 `options={"inherit_host_env": False}`）：仅保留 `PATH`、`LANG`、`LC_ALL`、`LC_CTYPE`、`TERM`、`TMPDIR` 与显式注入变量。
   - **工作区边界校验**：`start()` 锁定并校验 `workspace` 目录；`execute()` 校验 `request.cwd` 必须位于 `workspace` 内（`is_relative_to()`），拒绝 `../` 或绝对路径越界。
2. **全链路接入与向后兼容**：
   - **`BashTool`（`src/basalt_harness/tools/bash.py`）**：移除重复的 `subprocess.Popen` 与 `killpg` 逻辑，新增可选 `environment_manager` / `environment_name` 参数，统一经 `EnvironmentManager.execute()` 调用；未注入时惰性创建内置 `EnvironmentManager + LocalEnvironment`，旧调用方无需改动即可自动享受环境变量去敏。
   - **`create_default_tool_handler()` 与 `SubagentRunner`**：均新增可选 `environment_manager` / `environment_name` 并透传至 `BashTool`。
   - **`cli.py`**：使用 `with EnvironmentManager(base_config=EnvironmentConfig(workspace=workspace)) as environment_manager:` 注册 `"local"` 并贯通主 Agent 与 Subagent，退出时自动清理资源。

## 备选方案与取舍

- **默认启用严格环境变量白名单**：虽然更严格，但容易在本地开发机上破坏 `VIRTUAL_ENV`、`HOME`、用户安装的 CLI 工具与本地代理配置；默认采用“继承非敏感变量 + 自动过滤密钥”，同时保留 `inherit_host_env=False` 严格模式开关供高隔离场景使用。
- **强制要求 `BashTool` 构造时显式传入 `EnvironmentManager`**：会破坏现有外部调用和单元测试签名；采用可选参数 + 内置默认管理器更平滑。

## 验证方式

- `tests/unit/test_local_environment.py`：离线验证 `build_sanitized_env()` 默认去敏与严格白名单、`LocalEnvironment` 正常执行/`stdin`/`cwd` 越界拒绝/进程组超时强杀/`close()` 幂等、`BashTool` 默认去敏与自定义环境路由，以及 `SubagentRunner` 透传。
- 运行 `./scripts/check.sh` 确认既有 `test_bash_tool.py` 等全部离线单测、`ruff` 与 `mypy --strict` 通过。