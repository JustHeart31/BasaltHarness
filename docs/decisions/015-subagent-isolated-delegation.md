# ADR-015: 同步 Subagent 隔离委派机制与过程留痕

- **日期**：2026-12-21
- **状态**：Accepted

## 背景与思路

在多步骤调研或子任务执行中，如果主循环亲自读取大量文件、反复搜索或执行中间命令，噪声会迅速挤占主上下文窗口。BasaltHarness 需要一种轻量的子智能体委派机制：让子 Agent 在**完全独立的上下文**里完成单一聚焦任务，**仅把最终结果返回给主循环**，同时保留完整执行轨迹便于排障。

由于 `BasaltAgent` 本身轻量且可独立实例化，我们可以把 Subagent 封装为一个遵守 `Tool` 协议的普通工具 `run_subagent`，在不改动 `BasaltAgent.run()` 主循环的前提下完成解耦接入。

## 决策方案

1. **工具化同步委派（`src/basalt_harness/subagent.py`）**：
   - `SubagentProfile` 定义角色档位（提示词、工具白名单、`max_steps`、独立 `TodoStore` 开关、记忆读写权限、可选独立 `Model`）。
   - 内置两档默认角色：
     - **`research`**（默认，只读）：仅开放 `read_file`、只读记忆工具（`memory_search` / `memory_read` / `memory_read_extension`）与 `load_skill`（`max_steps=16`）。
     - **`worker`**（执行）：开放 `bash`、文件读写编辑、独立 `todo_write`、完整记忆工具与 `load_skill`（`max_steps=20`）。
   - `SubagentRunner.run()` 同步新建隔离的 `BasaltAgent` 与 `ContextManager`，仅传入 `task` 与可选 `context`；执行完成后将结果封装为 `SubagentResult`。
   - `RunSubagentTool` 向主循环返回紧凑状态头（`profile`、`status`、`steps`、`tool_calls`、`transcript`）及截断后的最终正文，彻底丢弃子 Agent 中间消息。
2. **隔离与共享边界**：
   - **严格隔离**：对话上下文（`ContextManager`）、待办状态（`TodoStore` 与 `TodoStopHook`）、压缩器实例。
   - **继承共享**：工作区目录、父级 `PreToolHook` / `PostToolHook`（防止通过子 Agent 绕过危险命令拦截与输出清洗）、`SkillLoader` 与 `MemoryManager`（`research` 档位仅开放只读记忆工具）。
   - **模型策略**：默认共享主模型，支持为每个 `SubagentProfile` 单独指定 `model`。
3. **护栏与过程留痕**：
   - **防递归套娃**：默认 `max_depth=1`，始终剥离嵌套 `run_subagent` 工具；`current_depth >= max_depth` 时直接抛 `ValueError`。
   - **步数上限与输出截断**：达到 `max_steps` 时正常返回阶段性内容并标记 `stop_reason="max_steps"`；`RunSubagentTool` 默认按 `max_output_chars=8_000` 首尾截断。
   - **过程留痕**：配置 `transcript_dir`（CLI 默认 `<workspace>/.transcripts`）时惰性建目录并写入 `subagent_<profile>_<timestamp>_<id>.json`，保存任务、元信息、用量、最终结论与完整 `messages` 轨迹。
4. **CLI 与展示集成**：
   - `create_default_tool_handler()` 新增可选 `subagent_runner` 参数；CLI 默认启用 `run_subagent`，提供 `--no-subagent` 开关。
   - `display.summarize_tool_call()` 将调用渲染为 `Subagent(<profile>: <task>)`。

## 备选方案与取舍

- **直接在主循环里内置子 Agent 调度状态机**：会耦合 `BasaltAgent.run()` 控制流与多 Agent 策略；通过 `RunSubagentTool` 复用既有 `ToolHandler` 与 Hook 链路更简洁且易替换。
- **首版即做并发多子 Agent 后台队列**：增加状态同步、取消信号与终端渲染复杂度；先落地同步执行与留痕，待真实场景有并发需求后再扩展并行 Runner。

## 验证方式

- `tests/unit/test_subagent.py`：离线验证 `research` 只读边界、主/子上下文严格隔离、独立 `TodoStore`、继承 `PermissionPreToolHook` 拦截危险命令、`max_depth=1` 防递归、`max_steps` 阶段返回、超长截断、`.transcripts/subagent_*.json` 留痕结构、独立模型覆盖、`ModelError` 兜底与 CLI `--no-subagent`。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与全部离线单测通过。