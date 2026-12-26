# BasaltHarness 架构与演进指南

BasaltHarness 是一个智能体运行框架（Agent Harness）。模型可以发起工具请求或直接回答。框架管理多轮任务的上下文，检查并执行工具请求，再根据停止条件判断是否继续。模型适配器、工具和上下文策略都可以独立替换。

## 整体架构

![BasaltAgent 与 CLI、模型、上下文与压缩、工具与 Hook、子智能体、技能与记忆的关系](../assets/system-architecture.webp)

图中的连线表示各模块与主循环的协作关系。CLI 负责组装组件，`BasaltAgent` 负责逐轮调用模型和调度工具。技能与记忆通过索引提供线索，模型按需调用工具读取详情。子任务也走工具调用流程，由 `run_subagent` 启动独立的主循环。

要跟踪一次请求的执行顺序，可查看[运行时序图和架构决策索引](ARC.md)。[上下文压缩图](../README.md#上下文压缩)和[子智能体委派图](../README.md#子智能体委派)分别说明长对话如何精简，以及子任务与主任务共享哪些资源。

## 名称与入口

| 用途 | 名称 | 定义位置 |
| --- | --- | --- |
| 项目与仓库 | BasaltHarness | [README](../README.md) |
| Python 发行包 | `basalt-harness` | [pyproject.toml](../pyproject.toml) |
| Python 导入包 | `basalt_harness` | [公开 API](../src/basalt_harness/__init__.py) |
| 终端命令 | `basalt` 或 `python -m basalt_harness` | [cli.main()](../src/basalt_harness/cli.py) |
| 主循环类 | `BasaltAgent` | [agent.py](../src/basalt_harness/agent.py) |

`BasaltAgent` 是 BasaltHarness 中负责调度单个任务的 Python 类。文档中的 Agent Loop 指它的执行循环。命名与兼容性取舍见 [ADR-012](decisions/012-harness-naming.md)，安装与配置迁移见 [README](../README.md#从旧版迁移)。

## 从终端到一次任务

1. **组装运行环境**。两个终端入口都调用 `cli.main()`。CLI 优先选择 `~/.config/basalt-harness/.env`，缺少该文件时读取启动目录的 `.env`。已有同名环境变量优先。工作区由启动目录或 `--cwd` 决定。
2. **接收任务**。CLI 建立模型、工具、Hook、技能加载器、压缩器和终端展示器。交互模式在多次提问之间复用同一个 `BasaltAgent` 实例，本地命令如 `/status` 由 CLI 直接处理。
3. **构建模型输入**。`BasaltAgent.run()` 将当前请求写入 `ContextManager`。每轮先调用 `prepare()`，再通过 `build_messages()` 构建消息列表，与工具定义一同传给 `Model.generate()`。
4. **执行工具**。如果模型请求了多个工具，`ToolHandler` 按顺序调度。执行前检查权限，执行后规范化输出。主循环通过 `tool_call_id` 将每条结果与对应请求关联，再进入下一轮。
5. **判断是否结束**。模型没有请求工具时，`StopHook` 检查待办事项。若需继续，主循环将反馈加入上下文。达到 `max_steps` 时强制结束，默认上限为 50 轮。

## 模块与扩展点

以下路径均相对于 [src/basalt_harness/](../src/basalt_harness/)。

| 模块 | 职责与扩展方式 |
| --- | --- |
| [types.py](../src/basalt_harness/types.py)、[protocols.py](../src/basalt_harness/protocols.py) | 定义消息、工具调用、模型响应、任务结果和 `Model`、`Tool` 协议。 |
| [models/](../src/basalt_harness/models/) | `OpenAICompatModel` 通过标准库发出请求。其他适配器实现 `generate()` 即可接入主循环。 |
| [tools/](../src/basalt_harness/tools/) | `ToolHandler` 注册工具、导出 Schema 并执行调用。默认工具集支持 Bash、文件读写与编辑、待办更新，启用技能时加入 `load_skill`。 |
| [hooks.py](../src/basalt_harness/hooks.py)、[todo.py](../src/basalt_harness/todo.py) | `HookRegistry` 管理执行前、执行后和停止检查。`TodoWriteTool` 与 `TodoStopHook` 共享 `TodoStore`。 |
| [skills.py](../src/basalt_harness/skills.py) | `SkillLoader` 发现技能并生成提示词索引，支持按需加载正文和本地斜杠命令。 |
| [context.py](../src/basalt_harness/context.py)、[compaction.py](../src/basalt_harness/compaction.py) | `ContextManager` 管理消息、置顶约束和统计，`ContextCompactor` 负责 CLI 默认的四步压缩。 |
| [memory/](../src/basalt_harness/memory/) | 提供双阈值压缩、文件化上下文、轨迹指标，以及三层渐进式长期记忆（L1 `_index.json` 元数据、L2 Markdown 正文、L3 独立扩展目录、`MemoryManager` 与记忆工具集）。 |
| [events.py](../src/basalt_harness/events.py)、[display.py](../src/basalt_harness/display.py) | 主循环发出结构化事件，`TerminalDisplay` 订阅并展示运行进度。其他界面可实现 `EventHandler`。 |
| [subagent.py](../src/basalt_harness/subagent.py) | 提供同步 Subagent 委派（`SubagentProfile`、`SubagentRunner`、`RunSubagentTool`），隔离上下文与待办、继承安全 Hook 并归档 `.transcripts/subagent_*.json`。 |
| [sandbox/](../src/basalt_harness/sandbox/) | 提供统一执行环境协议（`ExecutionEnvironment`）、多环境管理器（`EnvironmentManager`）、无状态本机后端（`LocalEnvironment`）、有状态终端后端（`ShellSession`、`ShellSessionManager`、`SessionLocalEnvironment`）、Docker 容器沙箱（`DockerEnvironment`、`DockerSandboxConfig`，支持 SDK/CLI 双驱动与 gVisor `runtime` 切换）与 OCI Runtime 沙箱（`RuncEnvironment`、`RuncSandboxConfig`、`build_oci_spec`，直接驱动 `runc` 两阶段生命周期）。 |
| [workspace.py](../src/basalt_harness/workspace.py) | 统一工作区路径边界、通用文件快照 / Diff / 回滚，以及 `worktree` / `copy` 隔离副本与合回。 |

## 工作区与回滚

交互模式启动时，CLI 为当前目录建立基线。目录遍历或受管文件读取失败时，`Workspace` 会中止操作，保留已有快照。`/snapshot`、`/diff` 和 `/rollback` 会显示错误，用户可以修复权限或路径问题后重试。

隔离副本丢失或检测到目录被替换时，`apply_to_source()` 拒绝合回。回滚与合回在用文件替换目录前检查实际内容，遇到忽略目录或删除计划之外的文件就停止。具体边界见 [ADR-019](decisions/019-workspace-versioning-and-isolation.md)。

## 上下文与压缩

[上下文管理接口](decisions/010-context-manager-skeleton.md)提供两个处理时机。

- **准备活跃消息**。`prepare()` 将底层消息列表、当前任务和置顶约束交给可选压缩器。CLI 默认启用[四步压缩](decisions/011-four-step-context-compaction.md)，按条件转存长工具结果、裁剪历史、折叠旧结果、生成摘要。归档保存在工作区的 `.transcripts/`。压缩可能原地改写 `agent.messages`，因此该列表只代表当前活跃历史。
- **构建本轮视图**。`build_messages()` 对消息字典做浅拷贝，再依次应用 `ContextTransform`。自定义变换若要改写嵌套字段，需要先复制相关对象。直接使用 Python 创建 `BasaltAgent` 时，可通过 `compactor` 或自定义 `context_manager` 选择策略。

[对比评测](../evals/context_comparison/)单独组装无压缩基线、双阈值压缩和 CLM 三种配置。双阈值策略通过变换器处理模型输入，CLM 通过 `CLMContextManager` 同步活跃消息与文件。详见[策略与指标说明](decisions/011-context-compaction-and-clm.md)。

## 运行统计与验证

`AgentResult.steps` 统计主循环轮数，`tool_call_count` 统计模型请求的工具总数，包括失败和被拒绝的请求。终端按轮显示请求耗时与工具数，`/status` 汇总已返回结果的任务。压缩器内部用于生成摘要的额外模型请求不会单独计入主循环的 `steps` 和 `usage`。

每种机制都应配备[离线单元测试](../tests/unit/)，关键设计取舍记录在 [docs/decisions/](decisions/)。仓库的质量检查命令见 [README](../README.md#质量门禁)。

## 后续演进

后续可在现有运行框架上按需演进阶段三自研轻量 Runtime 原型及 `ssh` 等远端后端，并扩展会话恢复、向量化记忆检索、自动记忆沉淀与基于 `Workspace.create_isolated()` 的并发 Subagent 调度。当前 CLI 主 Agent 默认使用 `SessionLocalEnvironment`（有状态终端，可切 `--env local`、`--env docker`、`--env runc`），Subagent 在宿主机模式默认使用无状态 `LocalEnvironment`，在容器沙箱模式自动锁定在同一沙箱内。
