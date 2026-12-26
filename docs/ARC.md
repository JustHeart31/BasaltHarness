# BasaltHarness 架构文档索引

从 [README](../README.md) 安装并运行 `basalt` 后，可以按下面的时序跟读主循环。各组件的接口和替换方式见[架构与演进指南](ARCHITECTURE.md)。

## 一次任务的运行时序

下图展示默认 CLI 下的一次典型任务。第一轮模型请求读取两个文件，第二轮模型根据文件内容回答。整个过程包含一次 `run()`、两轮主循环和两次工具调用。

```mermaid
sequenceDiagram
    participant CLI as basalt
    participant A as BasaltAgent
    participant C as ContextManager
    participant M as Model
    participant T as ToolHandler
    participant H as HookRegistry

    CLI->>A: run(prompt)
    A->>C: add_user(prompt)
    loop 每轮模型请求
        A->>C: prepare()
        A->>C: build_messages()
        C-->>A: 本轮消息
        A->>M: generate(messages, tools)
        M-->>A: ModelResponse
        A->>C: record_usage() 与 add_assistant()
        alt 第一轮请求读取两个文件
            loop 按顺序处理每个请求
                A->>T: handle_with_status(call)
                T->>H: run_pre_tool()
                H-->>T: 允许读取
                T->>T: read_file.execute()
                T->>H: run_post_tool()
                H-->>T: 规范化输出
                T-->>A: output, is_error
                A->>C: add_tool(call.id, output)
            end
        else 第二轮直接回答
            A->>H: run_stop()
            H-->>A: 允许结束
        end
    end
    A-->>CLI: AgentResult
```

如果待办事项尚未完成，停止检查可以返回反馈。主循环将反馈写入上下文后继续执行。每轮开始前都检查步数上限，达到上限时返回 `stop_reason="max_steps"`。

## 按问题查找代码与决策

| 想了解的问题 | 代码入口 | 架构决策记录 |
| --- | --- | --- |
| 如何安装、启动和配置 BasaltHarness？ | [cli.py](../src/basalt_harness/cli.py) | [工程基础](decisions/001-repo-foundation.md) · [用户级 CLI](decisions/009-user-cli.md) · [命名与兼容性](decisions/012-harness-naming.md) |
| 谁决定下一轮是否继续？ | [agent.py](../src/basalt_harness/agent.py) · [todo.py](../src/basalt_harness/todo.py) | [主循环](decisions/002-minimal-agent-loop.md) · [待办与停止条件](decisions/005-todo-write-and-stop-hook.md) |
| 谁执行工具并检查权限？ | [handler.py](../src/basalt_harness/tools/handler.py) · [hooks.py](../src/basalt_harness/hooks.py) | [工具调度](decisions/003-tool-handler-and-file-tools.md) · [生命周期钩子](decisions/004-hook-mechanism.md) |
| 技能正文何时进入模型输入？ | [skills.py](../src/basalt_harness/skills.py) | [按需加载技能](decisions/006-skill-loader-progressive-disclosure.md) |
| 终端如何区分轮次与工具次数？ | [events.py](../src/basalt_harness/events.py) · [display.py](../src/basalt_harness/display.py) | [运行事件](decisions/007-agent-events-and-cli-display.md) · [调用统计](decisions/008-tool-use-and-counts.md) |
| CLI 如何压缩长对话？ | [context.py](../src/basalt_harness/context.py) · [compaction.py](../src/basalt_harness/compaction.py) | [上下文接口](decisions/010-context-manager-skeleton.md) · [四步压缩](decisions/011-four-step-context-compaction.md) |
| 如何比较不同上下文策略？ | [评测入口](../evals/context_comparison/run.py) · [实验组装](../evals/context_comparison/runner.py) | [双阈值压缩与 CLM](decisions/011-context-compaction-and-clm.md) |
| 如何跨会话记住偏好、规则与经验？ | [memory/store.py](../src/basalt_harness/memory/store.py) · [memory/manager.py](../src/basalt_harness/memory/manager.py) · [memory/tools.py](../src/basalt_harness/memory/tools.py) | [Markdown 长期记忆](decisions/013-markdown-long-term-memory.md) · [三层渐进记忆](decisions/014-progressive-tiered-memory.md) |
| 如何隔离执行子任务并只回传结果？ | [subagent.py](../src/basalt_harness/subagent.py) | [同步 Subagent 委派](decisions/015-subagent-isolated-delegation.md) |
| 如何统一管理多种执行环境并注入依赖？ | [sandbox/base.py](../src/basalt_harness/sandbox/base.py) · [sandbox/manager.py](../src/basalt_harness/sandbox/manager.py) · [sandbox/local.py](../src/basalt_harness/sandbox/local.py) · [sandbox/session.py](../src/basalt_harness/sandbox/session.py) · [sandbox/docker.py](../src/basalt_harness/sandbox/docker.py) · [sandbox/runc.py](../src/basalt_harness/sandbox/runc.py) | [统一执行环境与管理器](decisions/016-sandbox-environment-manager.md) · [LocalEnvironment 与 Bash 接入](decisions/017-local-environment-and-bash-integration.md) · [有状态终端会话](decisions/018-stateful-shell-session.md) · [Docker 容器沙箱](decisions/020-docker-sandbox-environment.md) · [OCI/runc 沙箱](decisions/021-oci-runc-sandbox-environment.md) |
| 如何追踪文件变更、回滚或创建隔离工作区副本？ | [workspace.py](../src/basalt_harness/workspace.py) · [tools/files.py](../src/basalt_harness/tools/files.py) | [Workspace 版本管理与隔离](decisions/019-workspace-versioning-and-isolation.md) |
