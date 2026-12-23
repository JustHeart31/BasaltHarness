# ADR-019: Workspace 文件与版本管理（快照/Diff/回滚与 worktree/copy 隔离）

- **日期**：2026-12-23
- **状态**：Accepted

## 背景与思路

在完成统一执行环境接口（[ADR-016](016-sandbox-environment-manager.md)）、`LocalEnvironment`（[ADR-017](017-local-environment-and-bash-integration.md)）和有状态终端 `SessionLocalEnvironment`（[ADR-018](018-stateful-shell-session.md)）后，工作区文件操作仍缺乏统一的边界封装、改动追踪与可回滚能力，也缺少供高风险任务或后续并发 Subagent 使用的隔离工作区副本。

为此引入纯标准库 `Workspace` 模块，提供**路径安全边界**、**不依赖 Git 的通用快照/Diff/回滚**以及 **`worktree`/`copy` 隔离副本**。

## 决策方案

1. **统一 `Workspace` 模型（`src/basalt_harness/workspace.py`）**：
   - 三种模式（`WorkspaceMode`）：
     - `direct`：直接操作源目录，保持日常交互轻量；
     - `worktree`：在含有效 `HEAD` 的 Git 仓库下使用 `git worktree add --detach` 创建独立工作树；
     - `copy`：过滤 `DEFAULT_IGNORE_DIRS`（`.git`/`.venv`/`.transcripts`/`.basalt` 等）和 `.pyc`/`.pyo` 后复制到临时目录。
   - `Workspace.create_isolated()` 自动选择：Git 仓库优先 `worktree`，非 Git 目录无缝降级为 `copy`。
2. **路径边界与文件读写**：
   - `resolve_path()` 强制 `target.is_relative_to(self.root)`，统一拦截 `../`、外部绝对路径以及指向工作区外的符号链接；`list_files()` 同步跳过忽略目录与越界符号链接。
   - `ReadFileTool`、`WriteFileTool`、`EditFileTool` 扩展为接受 `Path | Workspace | None`，保持 100% 向后兼容。
3. **通用快照 / Diff / 回滚（零 Git 依赖）**：
   - `snapshot(label)` 记录不超过 `max_snapshot_file_bytes`（默认 2MB）的受管文件精确字节快照（`WorkspaceSnapshot`）。
   - `diff(snapshot_id?)` 计算相对基线或指定快照的 `added`/`modified`/`deleted` 变更与 unified diff（二进制文件标注 `"(binary file changed)"`）。
   - `rollback(snapshot_id?)` 精准恢复文件字节、删除新增文件并向上清理空目录。
4. **隔离合回与生命周期清理**：
   - `apply_to_source()` 仅限隔离模式，按增量将改动合回 `source_root`；`close()` / `discard()` 幂等清理临时目录或 `git worktree remove --force`，`direct` 模式绝不删除原目录。
5. **CLI 本地版本控制命令**：
   - 交互模式下惰性创建 `Workspace(workspace, mode="direct")` 并新增 `/diff`、`/snapshot [label]`、`/rollback [snapshot_id]`。

## 快照完整性与删除边界

- 目录遍历、文件检查、内容读取、大文件摘要计算或副本复制失败时抛出 `WorkspaceError`。只有成功读完全部受管文件才分配快照编号并登记快照。初始化基线失败时释放临时副本。
- 扫描前后校验工作区根目录，合回前也检查源目录。支持 `O_DIRECTORY` 的平台在隔离副本存续期间持有目录描述符，防止删除重建后复用 inode。保留根目录并显式删除所有受管文件仍是有效变更。
- 回滚和合回先检查全部待替换目录，包括快照忽略的内容。遇到忽略目录、目录符号链接或删除计划外的文件就拒绝操作。通过预检后只删除计划内文件，并用 `rmdir()` 逐层移除空目录。
- 预检不提供跨文件事务，也不检测隔离期间源文件内容的并发修改。

## 备选方案与取舍

- **仅依赖 `git diff` / `git checkout` 做回滚**：对非 Git 临时目录无效，也会混入用户原本未提交的改动；采用内存字节快照 + `difflib.unified_diff` 可通用于任意目录且精确可逆。
- **单次模式（`--quiet`）也自动拍基线快照**：对简单问答增加不必要的文件扫描；改为仅在交互模式启动时初始化 `Workspace`。

## 验证方式

- `tests/unit/test_workspace.py`：离线验证路径/符号链接越界拦截、文件工具兼容、非 Git 快照/Diff/多步回滚（含二进制与大文件摘要）、`copy` 隔离 + `SessionLocalEnvironment` 联调 + `apply_to_source()`、`worktree` 真实创建/合回/清理与非 Git 降级，以及 CLI `/snapshot`、`/diff`、`/rollback`。另覆盖副本丢失与重建、扫描失败、忽略文件保护和交互命令出错后恢复。
- 运行 `./scripts/check.sh` 确认 `ruff`、`mypy --strict` 与全部离线单测通过。