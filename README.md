<div align="center">
  <img src="assets/logo.png" width="86" alt="" />
  <h1>BasaltHarness</h1>
  <p><strong>用 Python 从零构建智能体运行框架（Agent Harness）</strong></p>
  <p>
    <a href="https://github.com/JustHeart31/BasaltHarness/actions/workflows/ci.yml"><img src="https://github.com/JustHeart31/BasaltHarness/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-1e3a8a?style=flat-square" alt="Python 3.11+" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/ruff-checked-2563eb?style=flat-square" alt="Ruff" /></a>
    <a href="pyproject.toml"><img src="https://img.shields.io/badge/mypy-strict-2563eb?style=flat-square" alt="Mypy strict" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-192338?style=flat-square" alt="MIT License" /></a>
  </p>
  <p>
    <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
    <a href="#一次任务如何运行">主循环</a> &nbsp;·&nbsp;
    <a href="#上下文压缩">上下文压缩</a> &nbsp;·&nbsp;
    <a href="#长期记忆">长期记忆</a> &nbsp;·&nbsp;
    <a href="#子智能体委派">子智能体</a> &nbsp;·&nbsp;
    <a href="#在-python-中使用">Python API</a> &nbsp;·&nbsp;
    <a href="#项目结构">源码导览</a>
  </p>
</div>

**BasaltHarness** 是一个仅依赖 Python 标准库的智能体运行框架。模型提出工具请求，框架检查权限、执行工具、记录结果，并判断任务何时结束。你可以在终端里让它读代码、改文件、运行命令，也可以在 Python 中替换模型、工具和上下文策略。

![BasaltAgent 将上下文交给模型，接收回复后通过 Hook 检查并调度工具，再将执行结果写回上下文](assets/agent-loop.webp)

## 快速开始

在 Linux 或 macOS 上使用 Python 3.11 及以上版本。以下命令会同时安装开发和测试工具。

```bash
git clone https://github.com/JustHeart31/BasaltHarness.git
cd BasaltHarness
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
basalt --help
```

### 离线试跑

在仓库根目录运行离线评测，无需 API 密钥。评测用预设的模型响应比较三种上下文策略，报告会列出每项任务的准确率、输入 token 峰值和超出预算的次数。

```bash
python -m evals.context_comparison.run --mode offline
```

### 连接模型

运行 `cp -n .env.example .env` 复制[配置模板](.env.example)，在 `.env` 中填写 `OPENAI_API_KEY` 和 `BASALT_HARNESS_MODEL`。请选择支持工具调用的模型。使用其他兼容 OpenAI Chat Completions 的服务时，再填写 `OPENAI_BASE_URL`。

```bash
basalt "读取 pyproject.toml 和 Makefile，告诉我最低 Python 版本和离线单测命令。"
```

直接运行 `basalt` 或 `python -m basalt_harness` 进入交互模式。输入 `/help` 查看命令，`/status` 查看累计用量与待办，`exit` 退出。

> **执行范围**　Bash 命令会在本机运行。权限 Hook 会检查部分高风险操作，`--cwd` 用于指定工作目录，两者都不提供沙箱隔离。请在可信项目中运行，避免将密钥写入记忆或提交运行轨迹。

<details>
<summary>在任意目录启动与配置优先级</summary>

在仓库根目录执行以下命令。已有用户配置时，只需执行第一行。

```bash
make install-cli
mkdir -p "$HOME/.config/basalt-harness"
ln -s "$PWD/.env" "$HOME/.config/basalt-harness/.env"
```

确保 `~/.local/bin` 在 `PATH` 中。此后无需激活虚拟环境，可直接运行 `basalt --cwd /path/to/project`。软链接依赖本地仓库和 `.venv`。

CLI 优先使用已导出的同名环境变量。配置文件优先读取 `~/.config/basalt-harness/.env`，该文件不存在时才读取**启动目录**的 `.env`。两个文件不会合并，`--cwd` 也不会改变配置文件的查找位置。

</details>

## 一次任务如何运行

以上面的读文件任务为例。模型可以在第一轮同时请求两个文件，由框架依次读取，第二轮再根据两份结果回答。下面省略了文件预览，实际轮数和耗时取决于模型。

```text
    • Step 1 · Model 1.8s · 2 tool calls
    ● Read(pyproject.toml)
    ● Read(Makefile)
    • Step 2 · Model 2.1s · 0 tool calls

项目需要 Python 3.11 或更高版本。运行 make test 可执行离线单元测试。
✓ completed · 2 steps · 2 tool calls · 4.0s (model 3.9s)
```

一次 `Step` 对应主循环的一轮模型请求。`tool calls` 统计模型请求的工具次数，包括执行失败或被拒绝的请求。只看最终回答可加 `--quiet`。

1. **准备输入。** `ContextManager` 按需[压缩上下文](#上下文压缩)，再组装本轮消息。主循环把消息和工具定义一起发给模型。
2. **执行工具。** `ToolHandler` 调用执行前后的 Hook，检查权限、整理输出，再由主循环按 `tool_call_id` 写回结果。
3. **判断结束。** 模型没有请求工具时，`TodoStopHook` 检查待办。还有未完成项时，模型会收到反馈并继续。主循环默认最多运行 50 轮，可用 `--max-steps` 调整。

要让模型复用项目流程，可将技能写入 `skills/<id>/SKILL.md`。启动时只提供技能索引，按需加载正文。交互模式用 `/skills` 列出技能，用 `/skills <id> <任务>` 调用。可重复传入 `--skills-dir` 指定多个目录。

## 上下文压缩

读过很多文件后，早期的工具输出可能占据大半个上下文窗口。CLI 在每轮请求模型前检查最新一批工具输出的长度和历史消息条数，分别决定是否转存长输出、裁剪中间的历史消息。

![每轮检查是否需要转存长输出、裁剪历史。若上下文仍超限，先折叠旧工具结果，再次超限才生成摘要](assets/context-compaction.webp)

前两步后若仍超过字符上限，框架会先折叠模型已读过的旧工具结果。**折叠后仍超限，才会生成摘要**，并单独保留置顶约束和当前请求。被替换的内容会先归档到工作区的 `.transcripts/`。详见[四步压缩的触发条件和保留规则](docs/decisions/011-four-step-context-compaction.md)。

## 长期记忆

长期记忆把跨会话复用的规则和经验保存在本地。下面两条交互命令先用 `--pin` 置顶一条项目规则，再按关键词查找它。

```text
/remember --workspace --pin 提交前运行 make check
/memory search check
```

![长期记忆分为 L1 索引、L2 Markdown 正文与 L3 独立附件，按需读取](assets/memory-layers.webp)

| 层级 | 存储内容 | 交互命令 |
| --- | --- | --- |
| L1 索引 | `_index.json` 中的标题、摘要、标签和关键词等 | `/memory` 列出条目，`/memory search <关键词>` 检索索引 |
| L2 正文 | `<id>.md` 中的完整记录 | `/memory show <id>` 查看正文，`/memory search --deep <关键词>` 同时检索正文 |
| L3 附件 | `<id>/` 中的日志、代码示例等独立文件 | `/memory ext <id> <文件名>` 单独读取附件 |

默认保存在工作区的 `.basalt/memory/`，可用 `--memory-dir` 指定其他目录。跨项目偏好用 `/remember --user <内容>` 保存到 `~/.config/basalt-harness/memory/`。用 `/forget <id>` 删除条目及其附件，或在启动时加 `--no-memory` 关闭本次会话的长期记忆。

## 子智能体委派

调查陌生模块时，主模型可以调用 `run_subagent`，把任务和必要的背景交给子智能体。子智能体使用独立的对话上下文，主循环等待它完成后再继续。

![主智能体委派任务，子智能体返回结果。两者各自维护对话上下文，共享同一个工作区](assets/subagent-delegation.webp)

主循环只接收执行状态、统计、轨迹路径和最终答复。要查看子智能体读过哪些文件、调用过哪些工具，可打开工作区的 `.transcripts/subagent_*.json`。

| 角色 | 适合的任务 | 默认上限 |
| --- | --- | --- |
| `research`（默认） | 只读调研，可读取文件、查询记忆和加载技能 | 16 轮 |
| `worker` | 可修改文件、运行 Bash、更新记忆，使用独立待办清单 | 20 轮 |

父子智能体**共享工作区**，并沿用相同的工具执行前后 Hook。`worker` 的文件修改会直接影响当前项目。启动时加 `--no-subagent` 可关闭委派。

## 在 Python 中使用

下面的例子只注册文件读取工具。请先将模型名、密钥和所需的服务地址导出为环境变量，`OpenAICompatModel.from_env()` 直接读取进程环境，不会自动加载 CLI 的 `.env`。

```python
from pathlib import Path

from basalt_harness import BasaltAgent, OpenAICompatModel, ReadFileTool

agent = BasaltAgent(
    model=OpenAICompatModel.from_env(),
    tools=[ReadFileTool(workspace=Path.cwd())],
    max_steps=5,
)
result = agent.run("读取 pyproject.toml 和 Makefile，告诉我最低 Python 版本和离线单测命令。")
print(result.content)
print(result.stop_reason, result.steps, result.tool_call_count)
```

直接创建 `BasaltAgent` 时，可以按需传入 `hooks`、`compactor`、`memory_manager` 和 `event_handler`。完整的 CLI 组装示例见 [cli.py](src/basalt_harness/cli.py)。

## 项目结构

| 想了解什么 | 代码入口 | 延伸阅读 |
| --- | --- | --- |
| 一次任务何时继续或停止 | [agent.py](src/basalt_harness/agent.py) · [todo.py](src/basalt_harness/todo.py) | [运行时序图](docs/ARC.md) |
| 如何替换模型或编写工具 | [protocols.py](src/basalt_harness/protocols.py) · [models/](src/basalt_harness/models/) · [tools/](src/basalt_harness/tools/) | [工具调度](docs/decisions/003-tool-handler-and-file-tools.md) · [Hook](docs/decisions/004-hook-mechanism.md) |
| 技能和记忆如何按需加载 | [skills.py](src/basalt_harness/skills.py) · [memory/](src/basalt_harness/memory/) | [技能索引](docs/decisions/006-skill-loader-progressive-disclosure.md) · [三层记忆](docs/decisions/014-progressive-tiered-memory.md) |
| 子任务如何隔离上下文 | [subagent.py](src/basalt_harness/subagent.py) | [同步委派](docs/decisions/015-subagent-isolated-delegation.md) |
| 终端如何显示每轮进度 | [events.py](src/basalt_harness/events.py) · [display.py](src/basalt_harness/display.py) | [事件与展示](docs/decisions/007-agent-events-and-cli-display.md) |
| 如何比较无压缩、双阈值压缩与文件化上下文（CLM） | [context.py](src/basalt_harness/context.py) · [compaction.py](src/basalt_harness/compaction.py) · [评测入口](evals/context_comparison/run.py) | [策略和指标](docs/decisions/011-context-compaction-and-clm.md) |

## 质量门禁

在仓库根目录运行 `./scripts/check.sh` 或 `make check`。检查依次执行 Ruff 静态检查、格式检查、严格模式 mypy 和[离线单元测试](tests/unit/)。也可以分别运行 `make lint`、`make format-check`、`make typecheck` 和 `make test`。

## 从旧版迁移

发行包名为 `basalt-harness`，Python 导入名为 `basalt_harness`。终端命令 `basalt` 和主循环类 `BasaltAgent` 保持不变。

1. 在新仓库目录重新执行可编辑安装。如果虚拟环境仍指向旧路径，请在新路径重建虚拟环境。
2. 将导入改为 `from basalt_harness import BasaltAgent` 等新路径。模型名优先读取 `BASALT_HARNESS_MODEL`，也兼容 `OPENAI_MODEL`。
3. 使用全局命令时，检查 `~/.local/bin/basalt` 和 `~/.config/basalt-harness/.env` 的链接目标，保留已有密钥。

## 相关文档

[架构与演进指南](docs/ARCHITECTURE.md) · [运行时序与决策索引](docs/ARC.md) · [架构决策记录](docs/decisions/) · [命名与兼容性](docs/decisions/012-harness-naming.md) · [协作规范](AGENTS.md) · [MIT 许可证](LICENSE)
