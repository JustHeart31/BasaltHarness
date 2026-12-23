# ADR-018: 有状态终端会话（ShellSession 与 SessionLocalEnvironment）

- **日期**：2026-12-23
- **状态**：Accepted

## 背景与思路

在 [ADR-017](017-local-environment-and-bash-integration.md) 接入无状态 `LocalEnvironment` 后，每次调用 `bash` 工具仍会启动一次性 `bash -c` 子进程，无法在多轮命令之间保留 `cwd`、环境变量、shell 函数或激活的虚拟环境。

为了在不引入第三方依赖（如 `pexpect`）的前提下实现可靠的有状态终端，采用纯 Python 标准库实现常驻 `bash` 会话，并通过 `SessionLocalEnvironment` 无缝接入既有 `EnvironmentManager` 协议。

## 决策方案

1. **核心机制（`src/basalt_harness/sandbox/session.py`）**：
   - **常驻会话进程**：以 `bash --noprofile --norc` 与 `start_new_session=True` 启动二进制无缓冲管道进程，复用 `build_sanitized_env()` 进行环境变量去敏。
   - **单引号转义 + `eval`**：所有用户命令通过 `_bash_single_quote()` 转义后由 `eval` 在当前 shell 进程内执行，既保留 `cd`/`export`/`source`/函数定义，也确保未闭合引号等语法错误立即以非零码返回，不会卡死在 `PS2` 续行提示符。
   - **双哨兵 + `selectors` 非阻塞读写**：每次执行生成唯一随机 `token`，向 `stderr` 与 `stdout` 分别写入哨兵并携带 `$__basalt_rc`；使用 `selectors.DefaultSelector` 并发驱动 `stdin` 写入与 `stdout`/`stderr` 读取（配合 `codecs.getincrementaldecoder("utf-8")`），避免双管道大输出死锁并精确保留无尾换行输出。
   - **临时变量隔离与自愈**：`ExecutionRequest.env` 中与初始 `config.env` 不同的覆盖仅对单次命令生效，结束后自动恢复；命令触发 `exit` 或超时时强杀进程组（`os.killpg(..., SIGKILL)`）并清理失效进程，下次执行自动拉起干净新会话。
2. **多会话管理与统一环境适配**：
   - `ShellSessionManager` 按 `session_id` 管理多个互不干扰的 `ShellSession`（支持 `reset`、`close`、`close_all` 与 `with` 上下文）。
   - `SessionLocalEnvironment` 实现 `ExecutionEnvironment` 协议，使 `EnvironmentManager` 的 `setup_commands` 直接持久化于默认常驻会话，同时暴露 `execute_in_session` / `reset_session` 等多会话接口。
3. **CLI 默认策略与 Subagent 隔离**：
   - `cli.py` 同时注册 `"session"`（默认）与 `"local"`，新增 `--env {session,local}` 参数切换。
   - `SubagentRunner` 在 CLI 中固定使用 `environment_name="local"`，防止子 Agent 的 `cd`/`export` 污染主 Agent 的有状态终端会话。

## 备选方案与取舍

- **引入 `pexpect` / PTY**：会打破仓库零外部依赖约束，且 PTY 会把 `stdout`/`stderr` 混流并注入控制字符；二进制双管道 + 双哨兵 + `selectors` 可精确分离流且跨 Linux/macOS 稳定运行。
- **主 Agent 与子 Agent 共享同一个有状态会话**：子任务的临时 `cd`/`export` 会造成主循环状态漂移；主 Agent 默认用 `session`，Subagent 固定走无状态 `local` 更安全清晰。

## 验证方式

- `tests/unit/test_shell_session.py`：离线验证 `cwd`/环境变量/函数延续、无尾换行还原、双管道 >120KB 无死锁、语法错误不挂死、`exit` 与超时强杀自动自愈、`stdin` 透传+状态保留、环境变量去敏与临时覆盖、`cwd` 越界拦截、多会话隔离、`setup_commands` 状态延续及 CLI `--env` 切换。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与全部离线单测通过。