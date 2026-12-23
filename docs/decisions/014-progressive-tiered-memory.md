# ADR-014: 三层渐进式长期记忆与 L1 `_index.json` 加速索引

- **日期**：2026-12-21
- **状态**：Accepted

## 背景与思路

在 [ADR-013](013-markdown-long-term-memory.md) 实现 Markdown 长期记忆后，所有启动列目录与检索仍需把 `.md` 正文完整读入内存。当记忆数量增长或包含长报错日志、代码示例等低频附件时，既会拖慢冷启动与检索，也容易在读取一条简短规则时把无关细节塞进上下文。

为此将长期记忆明确拆分为三层，实现**逐层按需载入**与**默认仅检索 L1**：

1. **L1 元数据层（`MemoryMeta` + `_index.json`）**：常驻目录与默认检索入口，零正文读取。
2. **L2 核心内容层（`<scope_dir>/<id>.md`）**：仅在 `memory_read(id)` 或 `deep=True` 兜底检索时加载。
3. **L3 扩展附件层（`<scope_dir>/<id>/<ext_name>`）**：低频大文本独立存放，由独立工具 `memory_read_extension` 按需读取。

## 决策方案

1. **磁盘布局与 `_index.json` 汇总索引（`src/basalt_harness/memory/store.py`）**：
   - 每个作用域维护一份自动生成的 `_index.json`（含 `version`、`entries`），记录每条记忆的 L1 字段（`id`, `title`, `kind`, `scope`, `summary`, `tags`, `keywords`, `pinned`, `created_at`, `updated_at`, `extensions`）与文件指纹（`mtime_ns`, `size`）。
   - 冷启动 `list_metas()` 仅读取一次 `_index.json` 并配合 `os.scandir()` 校验文件指纹与 L3 目录清单；未变更条目零 `.md` 正文读盘，外部手改单条 `.md` 或新增/删除 L3 扩展时自动增量刷新，删掉 `_index.json` 也能无缝重建。
   - **自动关键词抽取（`extract_keywords()`）**：不依赖人工手填全部关键词，保存或重建索引时自动从 L2 正文提取反引号代码/命令、文件路径、Markdown 小标题与驼峰/下划线标识符（自动跳过命中 `contains_secret()` 的片段）写入 L1 `keywords`。
2. **面向 L1 的检索协议与 `deep=True` 兜底（`store.py` + `manager.py`）**：
   - `MemoryRetriever` 改为面向 L1 `MemoryMeta`（`index(meta)` / `remove(id, scope)` / `search(query, items, limit)`），便于未来将 L1 直接送入 Vector Store 做短文本 Embedding。
   - `MemoryManager.search()` 默认 `deep=False` 仅检索 L1 元数据；当 L1 未命中冷门叙述词时，可传 `deep=True` 调用 `search_records_deep()` 融合 L2 正文结果并标注 `matched_layer="l2"`。
   - 启动阶段（`render_prompt_section()`、`pinned_constraints()`、CLI 横幅计数）全部改为调用 `list_metas()`。
3. **L3 独立扩展目录与 `memory_read_extension` 工具（`memory/tools.py` + `display.py`）**：
   - L3 文件位于 `<scope_dir>/<id>/<ext_name>`，校验 `validate_extension_name()` 防止路径穿越与隐藏文件，并复用 `contains_secret()` 拦截敏感凭据写入；删除记忆时联动清理其 L3 目录。
   - `memory_read` 仅返回 L1+L2 正文，有扩展时在末尾附清单提示；拆出独立工具 `memory_read_extension(memory_id, extension, scope?)` 按需读取单个附件。
   - `memory_save` 只要求 `title` 和 `content`，省略 `tags` 时按空标签列表保存，`extensions` 为可选字段；CLI 新增 `/memory search --deep <query>` 与 `/memory ext <id> <name>`。

## 备选方案与取舍

- **把 L3 附件写在同一个 `.md` 文件底部**：会破坏读 L2 时不读 L3 的 IO 与上下文隔离，也不方便存放长日志或代码片段；独立同名子目录更干净且零解析开销。
- **完全取消 L2 正文检索**：可能漏掉未出现在 `title`/`summary`/`tags`/自动 `keywords` 中的普通叙述词；保留 `deep=True` 作为显式兜底开关兼顾日常速度与极端召回率。
- **把读 L3 合并进 `memory_read`**：拆出独立的 `memory_read_extension` 工具能更清晰地向模型和终端展示（`MemoryExt(id/ext)`）当前正在读取的层级。

## 验证方式

- `tests/unit/test_memory_store.py`：离线验证 `extract_keywords()`、`_index.json` 冷启动零 `.md` 读取、单文件增量刷新与删索引重建、`deep=False`/`deep=True` 检索对比、L3 扩展 CRUD 与安全校验、删记忆联动清理 L3、5 个工具与 CLI 指令，以及 `BasaltAgent` 端到端 L1→L2→L3 渐进加载流程。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与全部离线单测通过。