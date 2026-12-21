# ADR-013: 基于 Markdown 的跨会话长期记忆与可插拔检索接口

- **日期**：2026-12-19
- **状态**：Accepted

## 背景与思路

在完成短期上下文压缩（[ADR-011](011-four-step-context-compaction.md)、[ADR-011 对比实现](011-context-compaction-and-clm.md)）后，BasaltHarness 仍缺乏跨会话持久记忆：每次重启 `basalt`，用户此前交代过的偏好、项目约束和排障经验都会丢失。

第一版（v1）长期记忆坚持“**简单透明、零外部依赖、缓存友好、易演进**”原则：以普通 Markdown 文件作为人类可读写的真相源，同时通过协议抽象为后续引入 Vector Store 或混合检索做好解耦。

## 决策方案

1. **核心数据结构与双协议解耦（`src/basalt_harness/memory/store.py`）**：
   - **双作用域（`MemoryScope`）**：`user`（`~/.config/basalt-harness/memory/`，跨项目通用）与 `workspace`（`<workspace>/.basalt/memory/`，默认加入 `.gitignore`，读取时 `workspace` 优先于 `user`）。
   - **四类记忆（`MemoryKind`）**：`preference`、`rule`、`fact`、`experience`。
   - **双协议隔离**：定义 `MemoryStore`（存储后端）与 `MemoryRetriever`（检索后端，含 `index()` / `remove()` / `search()`）。默认提供 `MarkdownMemoryStore` 与 `KeywordMemoryRetriever`（支持英文词元与中文 CJK 2-gram 加权检索）；未来接入 Vector Store 时仅需新增检索器实现并注入 `MemoryManager`。
   - **按文件内存缓存**：`MarkdownMemoryStore` 按 `(st_mtime_ns, st_size)` 缓存已解析的 `MemoryRecord`，`save()` 执行写穿（write-through）更新，`delete()` 与目录扫描自动清理已删除条目，避免未变更文件被重复读盘与解析，同时保留外部手工修改的实时一致性。
   - **安全与容错**：
     - 惰性创建记忆目录（仅首次 `save()` 写入时创建，避免空目录污染项目）。
     - 严格校验 `memory_id` 格式（禁止路径穿越）；内置 `contains_secret()` 拦截明显 API Key、令牌与私钥写入。
     - 容错读取无 frontmatter 的手写 `.md` 文件；未指定 `scope` 删除时若双作用域存在同名 ID 则拒绝猜测并抛错。
2. **渐进披露与 KV Cache 友好（`src/basalt_harness/memory/manager.py`）**：
   - 会话启动时，`MemoryManager.render_prompt_section()` 仅向初始 System Prompt 注入受 `max_items` / `max_chars` 预算约束的轻量目录，会话中途不改写第 0 条 `system` 消息，避免破坏前缀复用。
   - `pinned=True` 的关键规则通过 `MemoryManager.pinned_constraints()` 直接写入 `ContextManager.pin_constraint()`（复用 ADR-011 预留的 P0 通道），在四步压缩后依然保留。
   - 在 Prompt 引导中明确提示：代码/文件事实类记忆仅作线索，行动前以当前真实文件为准。
3. **工具集与 CLI 接入（`memory/tools.py`、`agent.py`、`cli.py`、`display.py`）**：
   - 提供 `memory_search`、`memory_read`、`memory_save`、`memory_delete` 四个工具，支持按 `memory_id` 覆写更新（Upsert）。
   - `create_default_tool_handler()` 和 `BasaltAgent` 均通过可选 `memory_manager` 参数接入，不改变既有无参默认行为，也不修改主循环 `run()`。
   - CLI 提供 `/memory`（列出/搜索/查看）、`/remember`（支持 `--user` / `--workspace` / `--pin` / `--kind`）、`/forget`（按 ID 删除），以及 `--no-memory` 与 `--memory-dir` 启动选项；`/remember --pin` 会实时同步至当前会话的 `pin_constraint`。

## 备选方案与取舍

- **直接上 SQLite / Vector Store**：虽然语义检索能力更强，但引入额外依赖或二进制索引文件，不利于 v1 快速落地与人类直接审查编辑。通过 `MemoryStore` / `MemoryRetriever` 协议先行解耦，先用 Markdown + 关键词跑通闭环，后续再平滑升级向量检索。
- **每轮自动调用模型总结并写入记忆**：容易引入噪声与额外模型成本；v1 先采用“模型显式工具读写 + 用户 `/remember`”，待观察真实使用体验后再考虑可选的 `StopHook`/压缩前自动沉淀机制。

## 验证方式

- `tests/unit/test_memory_store.py`：离线覆盖 ID 生成与路径穿越校验、惰性建目录、更新保留 `created_at`、无 frontmatter 读取、密钥拦截、双作用域优先级与删除歧义保护、中英文关键词检索、`MemoryRetriever` 协议钩子、4 个工具 CRUD、CLI 斜杠指令与端到端跨会话 + 压缩保留流程。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与离线单测全部通过。