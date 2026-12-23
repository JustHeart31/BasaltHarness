"""三层渐进式长期记忆（L1 _index.json / L2 Markdown / L3 扩展目录）离线单元测试。"""

import re
import time
from collections.abc import Sequence
from pathlib import Path

import pytest

from basalt_harness import (
    BasaltAgent,
    CompactionConfig,
    ContextCompactor,
    KeywordMemoryRetriever,
    MarkdownMemoryStore,
    MemoryManager,
    MemoryMeta,
    MemoryRecord,
    MemoryScope,
    MemorySearchResult,
    ModelResponse,
    ToolCall,
    cli,
    contains_secret,
    create_default_tool_handler,
    create_memory_tools,
    extract_keywords,
    resolve_memory_slash_command,
    slugify_memory_id,
    validate_extension_name,
)
from basalt_harness.display import summarize_tool_call
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import Message, ToolSchema

# 在测试运行时生成合成样本，避免在源码里留下完整的凭据格式。
_FAKE_AWS_ID_SUFFIX = "TEST" * 4
_FAKE_API_KEY = "sk-" + "0" * 26
_FAKE_GITHUB_PAT = "github_pat_" + "0" * 22


class _StubModel:
    """确定性离线 Fake 模型：按预设队列返回响应并记录收到的消息。"""

    def __init__(
        self,
        responses: list[ModelResponse],
        *,
        summary_content: str | None = None,
    ) -> None:
        self.model = "fake-memory-model"
        self._responses = list(responses)
        self._summary_content = summary_content
        self.calls: list[list[Message]] = []
        self.tool_names: list[list[str]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        if not tools and self._summary_content is not None:
            return ModelResponse(content=self._summary_content)
        self.calls.append([dict(m) for m in messages])
        self.tool_names.append([t.name for t in tools])
        return self._responses.pop(0)


class _RecordingRetriever:
    """用于验证面向 L1 MemoryMeta 的 MemoryRetriever 协议钩子的 Fake 检索器。"""

    def __init__(self) -> None:
        self.indexed: list[str] = []
        self.removed: list[tuple[str, MemoryScope]] = []
        self.searched: list[tuple[str, int]] = []

    def index(self, meta: MemoryMeta) -> None:
        self.indexed.append(meta.id)

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        self.removed.append((memory_id, scope))

    def search(
        self,
        query: str,
        items: Sequence[MemoryMeta],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        self.searched.append((query, limit))
        return tuple(
            MemorySearchResult(meta=meta, score=1.0, matched_layer="l1") for meta in items[:limit]
        )


def test_slugify_memory_id_handles_english_chinese_and_mixed_titles() -> None:
    """slugify_memory_id 应为英文、纯中文及中英混合标题生成合法稳定的 ID。"""
    id_pattern = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

    en_id = slugify_memory_id("No Auto Commit Rule!")
    assert id_pattern.match(en_id)
    assert en_id == "no-auto-commit-rule"

    zh_id_1 = slugify_memory_id("回答保持简洁中文")
    zh_id_2 = slugify_memory_id("回答保持简洁中文")
    zh_id_other = slugify_memory_id("单测必须离线运行")
    assert id_pattern.match(zh_id_1)
    assert zh_id_1 == zh_id_2
    assert zh_id_1 != zh_id_other
    assert zh_id_1.startswith("mem-")

    mixed_id = slugify_memory_id("Basalt 禁用自动提交并保留未提交变更")
    assert id_pattern.match(mixed_id)
    assert mixed_id.startswith("basalt-")

    with pytest.raises(ValueError, match="non-empty"):
        slugify_memory_id("   ")


def test_extract_keywords_captures_code_paths_headings_and_identifiers() -> None:
    """extract_keywords 应从 L2 正文自动提取反引号代码、路径、小标题与标识符，并跳过密钥。"""
    body = (
        "## Debug Checklist\n"
        "Run `pytest -v` when editing src/basalt_harness/context.py.\n"
        "Check ContextManager and st_mtime_ns behavior.\n"
        f"Do not leak `{_FAKE_API_KEY}`."
    )
    kws = extract_keywords(body)
    assert "pytest -v" in kws
    assert "src/basalt_harness/context.py" in kws
    assert "Debug Checklist" in kws
    assert "ContextManager" in kws
    assert "st_mtime_ns" in kws
    assert not any(contains_secret(kw) for kw in kws)

    # 长反引号片段（>48 字符）不得跨段错配出 prose 碎片，纯数字与停用词短语应被过滤
    noisy_body = (
        "Use `0.01` and `42` with `inside the` prose.\n"
        'Added `.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)` inside the `is_vip` branch.'
    )
    noisy_kws = extract_keywords(noisy_body)
    assert "is_vip" in noisy_kws
    assert "ROUND_HALF_UP" in noisy_kws
    assert "0.01" not in noisy_kws
    assert "42" not in noisy_kws
    assert "inside the" not in noisy_kws


def test_markdown_store_lazy_dirs_roundtrip_update_and_handwritten_fallback(
    tmp_path: Path,
) -> None:
    """MarkdownMemoryStore 应惰性建目录、保留 created_at 并兼容无 frontmatter 的手写 .md。"""
    user_dir = tmp_path / "user_mem"
    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=user_dir, workspace_dir=ws_dir)

    assert store.list_metas() == ()
    assert store.list_records() == ()
    assert not user_dir.exists()
    assert not ws_dir.exists()

    first = store.save(
        MemoryRecord(
            id="no-commit",
            title="Do not auto commit",
            kind="rule",
            scope="workspace",
            content="Leave edits uncommitted until reviewed.",
            tags=("git", "workflow"),
            pinned=True,
        )
    )
    assert ws_dir.is_dir()
    assert (ws_dir / "_index.json").is_file()
    assert not user_dir.exists()
    assert first.path is not None and first.path.is_file()
    assert first.created_at and first.updated_at

    time.sleep(1.05)
    updated = store.save(
        MemoryRecord(
            id="no-commit",
            title="Do not auto commit or push",
            kind="rule",
            scope="workspace",
            content="Leave edits uncommitted and do not push.",
            tags=("git", "review"),
            pinned=True,
        )
    )
    assert updated.created_at == first.created_at
    assert updated.updated_at >= first.updated_at

    loaded = store.get("no-commit", scope="workspace")
    assert loaded is not None
    assert loaded.title == "Do not auto commit or push"
    assert loaded.tags == ("git", "review")
    assert loaded.pinned is True

    # 写入手写无 frontmatter 的 Markdown 与忽略文件
    user_dir.mkdir(parents=True)
    (user_dir / "plain-note.md").write_text(
        "# Prefer concise replies\nUse Chinese.", encoding="utf-8"
    )
    (user_dir / "README.md").write_text("Directory docs", encoding="utf-8")
    (user_dir / ".hidden.md").write_text("Ignore me", encoding="utf-8")

    all_records = store.list_records()
    assert [r.id for r in all_records] == ["no-commit", "plain-note"]
    plain = store.get("plain-note", scope="user")
    assert plain is not None
    assert plain.title == "Prefer concise replies"
    assert plain.kind == "fact"
    assert plain.scope == "user"


def test_markdown_store_security_priority_and_delete_ambiguity(tmp_path: Path) -> None:
    """验证路径穿越拦截、密钥拒绝、workspace 优先读取与双作用域重名删除保护。"""
    user_dir = tmp_path / "user_mem"
    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=user_dir, workspace_dir=ws_dir)

    for bad_id in ("../escape", "a/b", "a\\b", "has space", "UpperCase", ""):
        with pytest.raises(ValueError, match="Invalid memory_id"):
            store.get(bad_id)

    for bad_ext in ("../secret.txt", "sub/a.txt", "a\\b.txt", ".hidden", ""):
        with pytest.raises(ValueError, match="Invalid extension name"):
            validate_extension_name(bad_ext)

    secret_samples = (
        _FAKE_API_KEY,
        "ghp_" + "0" * 20,
        "AKIA" + _FAKE_AWS_ID_SUFFIX,
        "-----BEGIN RSA PRIVATE KEY-----\nabc",
        "Authorization: Bearer abcdefghijklmnopqrstuvwx",
        "OPENAI_API_KEY=my-secret-value-123",
    )
    for sample in secret_samples:
        assert contains_secret(sample) is True
        with pytest.raises(ValueError, match="secrets"):
            store.save(
                MemoryRecord(
                    id="bad-secret",
                    title="Secret note",
                    kind="fact",
                    scope="workspace",
                    content=sample,
                )
            )
    assert not ws_dir.exists()

    # L3 扩展密钥拦截
    with pytest.raises(ValueError, match="secrets"):
        store.save(
            MemoryRecord(
                id="safe-main",
                title="Safe main",
                kind="fact",
                scope="workspace",
                content="Main body is safe.",
            ),
            extensions={"leak.txt": "OPENAI_API_KEY=my-secret-value-123"},
        )
    assert not ws_dir.exists()

    # 双作用域同名：get 默认优先 workspace；delete 未指定 scope 应抛歧义错误
    store.save(
        MemoryRecord(
            id="shared-rule",
            title="User rule",
            kind="preference",
            scope="user",
            content="User version",
        )
    )
    store.save(
        MemoryRecord(
            id="shared-rule",
            title="Workspace rule",
            kind="rule",
            scope="workspace",
            content="Workspace version",
        )
    )
    resolved = store.get("shared-rule")
    assert resolved is not None and resolved.scope == "workspace"

    with pytest.raises(ValueError, match="multiple scopes"):
        store.delete("shared-rule")

    assert store.delete("shared-rule", scope="workspace") is True
    assert store.delete("shared-rule", scope="workspace") is False
    assert store.delete("shared-rule") is True
    assert store.get("shared-rule") is None


def test_index_json_cold_start_incremental_sync_and_rebuild(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 _index.json 冷启动零正文读盘、外部变更增量刷新与删索引自动重建。"""
    import basalt_harness.memory.store as store_module

    read_calls = 0
    original_read = store_module._read_record_from_file

    def _counting_read(file_path: Path, *, default_scope: MemoryScope) -> MemoryRecord:
        nonlocal read_calls
        read_calls += 1
        return original_read(file_path, default_scope=default_scope)

    monkeypatch.setattr(store_module, "_read_record_from_file", _counting_read)

    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=tmp_path / "user_mem", workspace_dir=ws_dir)
    manager = MemoryManager(store=store)

    saved = manager.save(
        memory_id="cached-note",
        title="Cache note",
        content="Use `check.sh` before finishing. Handle ContextManager properly.",
        kind="fact",
        scope="workspace",
        extensions={"trace.txt": "line 1\nline 2"},
    )
    manager.save(
        memory_id="second-note",
        title="Second note",
        content="Unchanged sibling note.",
        kind="fact",
        scope="workspace",
    )
    assert saved.path is not None
    assert read_calls == 0

    # 模拟进程重启：清空内存缓存，冷启动读 L1 目录与搜索均不得打开任何 .md 正文
    store.clear_cache()
    metas = store.list_metas()
    assert {m.id for m in metas} == {"cached-note", "second-note"}
    hits = manager.search("ContextManager")
    assert hits and hits[0].meta.id == "cached-note"
    assert hits[0].matched_layer == "l1"
    assert read_calls == 0

    # 外部只改写一个 .md：仅重读变更的那一条，另一条继续复用 _index.json
    saved.path.write_text(
        "# Cache note\nExternally updated with `ruff_check` extra text.",
        encoding="utf-8",
    )
    hits_updated = manager.search("ruff_check")
    assert hits_updated and hits_updated[0].meta.id == "cached-note"
    assert read_calls == 1

    # 外部新增 L3 扩展文件：刷新索引并把新扩展名同步进 L1
    (ws_dir / "second-note").mkdir(parents=True, exist_ok=True)
    (ws_dir / "second-note" / "extra.log").write_text("ext log", encoding="utf-8")
    second_meta = next(m for m in store.list_metas() if m.id == "second-note")
    assert second_meta.extensions == ("extra.log",)
    assert read_calls == 2

    # 删除 _index.json 后清空内存缓存：应无缝重建 _index.json
    index_path = ws_dir / "_index.json"
    index_path.unlink()
    store.clear_cache()
    rebuilt = store.list_metas()
    assert {m.id for m in rebuilt} == {"cached-note", "second-note"}
    assert index_path.is_file()
    assert read_calls == 4

    # 外部删除 .md：list_metas 清理残留缓存与索引
    saved.path.unlink()
    assert [m.id for m in store.list_metas()] == ["second-note"]
    assert saved.path.resolve() not in store._file_cache


def test_keyword_retriever_deep_fallback_and_manager_hooks(tmp_path: Path) -> None:
    """验证 L1 默认检索、自动 keywords 命中、deep=True L2 兜底与检索器协议钩子。"""
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    manager = MemoryManager(store=store, retriever=KeywordMemoryRetriever())

    empty_prompt = manager.render_prompt_section()
    assert "## Long-Term Memory (L1 Index)" in empty_prompt
    assert "(no saved memories yet)" in empty_prompt

    manager.save(
        memory_id="offline-tests",
        title="离线单元测试规范",
        summary="单元测试必须离线运行",
        content=(
            "所有单元测试必须在离线环境下运行。\n"
            "遇到问题时检查 `pytest` 与 src/basalt_harness/cli.py。\n"
            "隐藏在正文叙述中的冷门暗号是 pineapple。"
        ),
        kind="rule",
        scope="workspace",
        tags=("pytest", "offline"),
        pinned=True,
    )
    manager.save(
        memory_id="reply-style",
        title="Prefer concise answers",
        content="Keep responses brief and direct.",
        kind="preference",
        scope="user",
        tags=("style",),
    )

    # 中文与自动抽取的硬线索在默认 L1 即可直接命中
    zh_hits = manager.search("离线测试")
    assert zh_hits and zh_hits[0].meta.id == "offline-tests"
    assert zh_hits[0].matched_layer == "l1"

    kw_hits = manager.search("src/basalt_harness/cli.py")
    assert kw_hits and kw_hits[0].meta.id == "offline-tests"
    assert kw_hits[0].matched_layer == "l1"

    # 仅存在于 L2 普通叙述中的词：默认 L1 不命中，deep=True 兜底命中并标注 l2
    assert manager.search("pineapple") == ()
    deep_hits = manager.search("pineapple", deep=True)
    assert deep_hits and deep_hits[0].meta.id == "offline-tests"
    assert deep_hits[0].matched_layer == "l2"

    en_hits = manager.search("concise style")
    assert en_hits and en_hits[0].meta.id == "reply-style"
    assert manager.search("concise", scope="workspace") == ()

    assert len(manager.pinned_constraints()) == 1
    assert "[memory:workspace/offline-tests]" in manager.pinned_constraints()[0]

    # 验证预算截断提示
    for idx in range(5):
        manager.save(
            memory_id=f"extra-{idx}",
            title=f"Extra fact {idx}",
            content="Some extra details " * 5,
            kind="fact",
            scope="workspace",
        )
    truncated = manager.render_prompt_section(max_items=2, max_chars=2000)
    assert "omitted" in truncated

    # 验证自定义 MemoryRetriever 协议钩子（未来替换 Vector Store）
    fake_retriever = _RecordingRetriever()
    hooked_manager = MemoryManager(store=store, retriever=fake_retriever)
    hooked_manager.save(
        memory_id="vec-item",
        title="Vector test",
        content="Stored for retriever hook check.",
    )
    assert fake_retriever.indexed == ["vec-item"]
    hooked_manager.search("vector", limit=3)
    assert fake_retriever.searched == [("vector", 3)]
    assert hooked_manager.delete("vec-item") is True
    assert fake_retriever.removed == [("vec-item", "workspace")]


def test_memory_tools_and_l3_extensions_lifecycle(tmp_path: Path) -> None:
    """验证 5 个记忆工具、L3 独立读取、扩展增删与删记忆联动清理 L3 目录。"""
    ws_dir = tmp_path / "w"
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=ws_dir)
    manager = MemoryManager(store=store)
    tools = {tool.schema.name: tool for tool in create_memory_tools(manager)}

    assert set(tools) == {
        "memory_search",
        "memory_read",
        "memory_read_extension",
        "memory_save",
        "memory_delete",
    }

    save_out = tools["memory_save"].execute(
        {
            "memory_id": "check-cmd",
            "title": "Run check script",
            "summary": "Run check script before finishing",
            "content": "Always run `./scripts/check.sh`. Rare narrative keyword: starfruit.",
            "kind": "rule",
            "scope": "workspace",
            "tags": ["quality", "ci"],
            "pinned": True,
            "extensions": {
                "error-trace.txt": "Traceback: sample failure detail",
                "example.sh": "#!/usr/bin/env bash\n./scripts/check.sh\n",
            },
        }
    )
    assert "Saved memory 'check-cmd'" in save_out
    assert "pinned=True" in save_out
    assert "error-trace.txt" in save_out

    # 非法参数与密钥拦截
    assert "Error:" in tools["memory_save"].execute({"title": "", "content": "x"})
    assert "Error:" in tools["memory_save"].execute(
        {"title": "Leak", "content": _FAKE_API_KEY, "tags": []}
    )
    assert "Error:" in tools["memory_save"].execute(
        {"title": "Bad ext", "content": "ok", "tags": [], "extensions": {"../evil.txt": "boom"}}
    )
    assert "Error:" in tools["memory_search"].execute({"query": ""})
    assert "Error:" in tools["memory_search"].execute({"query": "check", "limit": 0})
    assert "Error:" in tools["memory_search"].execute({"query": "check", "deep": "yes"})
    assert "Error:" in tools["memory_read"].execute({"memory_id": "../bad"})
    assert "not found" in tools["memory_read"].execute({"memory_id": "missing"})

    # 默认 L1 搜索不命中正文冷门词；deep=True 命中并标注 [L2]
    assert "deep=true" in tools["memory_search"].execute({"query": "starfruit"})
    deep_out = tools["memory_search"].execute({"query": "starfruit", "deep": True})
    assert "check-cmd" in deep_out
    assert "[L2]" in deep_out
    assert "[ext: error-trace.txt, example.sh]" in deep_out

    # memory_read 只展示 L1+L2 与 L3 扩展清单，不展开 L3 正文
    read_out = tools["memory_read"].execute({"memory_id": "check-cmd"})
    assert "Always run `./scripts/check.sh`" in read_out
    assert "error-trace.txt" in read_out
    assert "Traceback: sample failure detail" not in read_out

    # memory_read_extension 按需读取 L3，并对不存在/非法扩展名给出清晰提示
    ext_out = tools["memory_read_extension"].execute(
        {"memory_id": "check-cmd", "extension": "error-trace.txt"}
    )
    assert "Traceback: sample failure detail" in ext_out
    missing_ext = tools["memory_read_extension"].execute(
        {"memory_id": "check-cmd", "extension": "nope.txt"}
    )
    assert "Available extensions: error-trace.txt, example.sh" in missing_ext
    assert "Error:" in tools["memory_read_extension"].execute(
        {"memory_id": "check-cmd", "extension": "../escape.txt"}
    )

    # save_extension 与 delete_extension 维护目录和索引
    manager.save_extension("check-cmd", "notes.md", "Extra note content.")
    assert "notes.md" in manager.list_extensions("check-cmd")
    assert manager.delete_extension("check-cmd", "notes.md") is True
    assert "notes.md" not in manager.list_extensions("check-cmd")

    # 删除记忆时一并清理 L3 扩展目录
    assert (ws_dir / "check-cmd").is_dir()
    assert "Deleted memory 'check-cmd'" in tools["memory_delete"].execute(
        {"memory_id": "check-cmd"}
    )
    assert not (ws_dir / "check-cmd").exists()
    assert "not found" in tools["memory_delete"].execute({"memory_id": "check-cmd"})

    assert (
        summarize_tool_call(ToolCall(id="1", name="memory_search", arguments={"query": "git"}))
        == "MemorySearch(git)"
    )
    assert (
        summarize_tool_call(ToolCall(id="2", name="memory_read", arguments={"memory_id": "a"}))
        == "MemoryRead(a)"
    )
    assert (
        summarize_tool_call(
            ToolCall(
                id="3",
                name="memory_read_extension",
                arguments={"memory_id": "a", "extension": "trace.txt"},
            )
        )
        == "MemoryExt(a/trace.txt)"
    )
    assert (
        summarize_tool_call(ToolCall(id="4", name="memory_save", arguments={"memory_id": "b"}))
        == "MemorySave(b)"
    )
    assert (
        summarize_tool_call(ToolCall(id="5", name="memory_delete", arguments={"memory_id": "c"}))
        == "MemoryDelete(c)"
    )


def test_resolve_memory_slash_commands_and_passthrough(tmp_path: Path) -> None:
    """验证 /memory（含 --deep 与 ext）、/remember、/forget 解析与普通路径透传。"""
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    manager = MemoryManager(store=store)
    assert resolve_memory_slash_command("/home/user/a.py", manager).action == "passthrough"
    assert resolve_memory_slash_command("/skills", manager).action == "passthrough"
    assert resolve_memory_slash_command("hello", manager).action == "passthrough"

    disabled = resolve_memory_slash_command("/memory", None)
    assert disabled.action == "local_reply"
    assert disabled.is_error is True
    assert "disabled" in disabled.text

    res_pin = resolve_memory_slash_command(
        "/remember --user --pin --kind rule 永远用中文回复", manager
    )
    assert res_pin.action == "local_reply"
    assert res_pin.is_error is False
    assert res_pin.saved_record is not None
    assert res_pin.saved_record.scope == "user"
    assert res_pin.saved_record.kind == "rule"
    assert res_pin.saved_record.pinned is True
    saved_id = res_pin.saved_record.id

    manager.save(
        memory_id="deep-case",
        title="Deep note",
        summary="Short summary",
        content="Only body holds the word kumquat.",
        extensions={"detail.txt": "Full L3 detail text"},
    )
    assert "try --deep" in resolve_memory_slash_command("/memory search kumquat", manager).text
    deep_res = resolve_memory_slash_command("/memory search --deep kumquat", manager)
    assert "deep-case" in deep_res.text
    assert "[L2]" in deep_res.text

    ext_res = resolve_memory_slash_command("/memory ext deep-case detail.txt", manager)
    assert ext_res.is_error is False
    assert "Full L3 detail text" in ext_res.text

    res_eq = resolve_memory_slash_command("/remember --kind=fact 项目使用 Python 3.11+", manager)
    assert res_eq.is_error is False
    assert res_eq.saved_record is not None and res_eq.saved_record.kind == "fact"

    assert saved_id in resolve_memory_slash_command("/memory", manager).text
    assert saved_id in resolve_memory_slash_command("/memory search 中文回复", manager).text
    assert (
        "永远用中文回复" in resolve_memory_slash_command(f"/memory show {saved_id}", manager).text
    )

    res_forget = resolve_memory_slash_command(f"/forget --user {saved_id}", manager)
    assert res_forget.is_error is False
    assert "Deleted memory" in res_forget.text


def test_agent_loop_progressive_three_layer_memory_and_compaction(
    tmp_path: Path,
) -> None:
    """端到端离线验证：会话 1 保存 L1/L2/L3 置顶记忆，会话 2 逐层加载并在压缩后保留 P0 规则。"""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    store = MarkdownMemoryStore(
        user_dir=tmp_path / "user_mem",
        workspace_dir=workspace / ".basalt" / "memory",
    )
    manager = MemoryManager(store=store)

    model_1 = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(
                        id="m1",
                        name="memory_save",
                        arguments={
                            "memory_id": "keep-uncommitted",
                            "title": "Keep changes uncommitted",
                            "summary": "Do not auto commit or push",
                            "content": "Do not run git commit or git push automatically.",
                            "kind": "rule",
                            "scope": "workspace",
                            "tags": ["git"],
                            "pinned": True,
                            "extensions": {"checklist.txt": "Step 1: inspect git diff"},
                        },
                    ),
                )
            ),
            ModelResponse(content="Remembered."),
        ]
    )
    handler_1 = create_default_tool_handler(workspace=workspace, memory_manager=manager)
    agent_1 = BasaltAgent(model=model_1, tool_handler=handler_1, memory_manager=manager)
    res_1 = agent_1.run("Remember not to commit automatically.")
    assert res_1.content == "Remembered."
    assert "memory_read_extension" in model_1.tool_names[0]

    # 会话 2：重启清空内存缓存，验证启动只注 L1 目录，随后依次 L1 搜索 -> L2 正文 -> L3 扩展
    store.clear_cache()
    model_2 = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="s1", name="memory_search", arguments={"query": "commit"}),
                    ToolCall(
                        id="r1", name="memory_read", arguments={"memory_id": "keep-uncommitted"}
                    ),
                    ToolCall(
                        id="e1",
                        name="memory_read_extension",
                        arguments={"memory_id": "keep-uncommitted", "extension": "checklist.txt"},
                    ),
                )
            ),
            ModelResponse(content="Confirmed rule and checklist."),
        ],
        summary_content="Compacted prior turns.",
    )
    compactor = ContextCompactor(
        CompactionConfig(
            transcript_dir=workspace / ".transcripts",
            context_char_limit=100,
        )
    )
    handler_2 = create_default_tool_handler(workspace=workspace, memory_manager=manager)
    agent_2 = BasaltAgent(
        model=model_2,
        tool_handler=handler_2,
        memory_manager=manager,
        compactor=compactor,
    )
    system_prompt = str(agent_2.messages[0]["content"])
    assert "## Long-Term Memory (L1 Index)" in system_prompt
    assert "keep-uncommitted" in system_prompt
    assert "[ext: 1]" in system_prompt
    assert "Step 1: inspect git diff" not in system_prompt
    assert any("keep-uncommitted" in c for c in agent_2.context_manager.pinned_constraints)

    agent_2.context_manager.add_user("Old noisy request " * 20)
    res_2 = agent_2.run("Should I commit?")
    assert res_2.content == "Confirmed rule and checklist."
    assert len(model_2.calls) == 2
    assert any(
        "Keep changes uncommitted" in str(msg.get("content") or "") for msg in model_2.calls[-1]
    )
    assert any(
        "Matches for 'commit' [L1]" in str(msg.get("content") or "") for msg in model_2.calls[-1]
    )
    assert any(
        "Do not run git commit or git push automatically." in str(msg.get("content") or "")
        for msg in model_2.calls[-1]
    )
    assert any(
        "Step 1: inspect git diff" in str(msg.get("content") or "") for msg in model_2.calls[-1]
    )


def test_cli_interactive_memory_commands_and_no_memory_flag(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """验证 cli.main() 中 /remember -> /memory -> /forget 闭环、实时置顶与 --no-memory。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "proj"
    workspace.mkdir()
    monkeypatch.chdir(workspace)

    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: _StubModel([ModelResponse(content="ok")])),
    )
    inputs = iter(
        [
            "/remember --pin Always run offline tests",
            "/memory",
            "/memory search offline",
            "hello",
            "/forget always-run-offline-tests",
            "/memory",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    code = cli.main(["--cwd", str(workspace), "--color", "never"])
    assert code == 0
    out = capsys.readouterr().out
    assert "0 memories" in out
    assert "Saved memory 'always-run-offline-tests'" in out
    assert "[pinned]" in out
    assert "Deleted memory 'always-run-offline-tests'" in out
    assert "No saved memories." in out

    disabled_model = _StubModel([ModelResponse(content="no mem")])
    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: disabled_model),
    )
    code_disabled = cli.main(["--cwd", str(workspace), "--no-memory", "--quiet", "/memory"])
    assert code_disabled == 1
    assert "disabled" in capsys.readouterr().out

    code_run = cli.main(["--cwd", str(workspace), "--no-memory", "--quiet", "ping"])
    assert code_run == 0
    assert capsys.readouterr().out == "no mem\n"
    assert "memory_save" not in disabled_model.tool_names[0]


def test_markdown_store_blocks_symlink_escapes_and_handles_symlink_ext_dir_delete(
    tmp_path: Path,
) -> None:
    """验证 P0-5：L2/L3 严格阻断符号链接越界读写删，且删除符号链接 L3 目录不会触发 OSError。"""
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_OUTSIDE\n", encoding="utf-8")
    outside_target = tmp_path / "outside_target.txt"
    outside_target.write_text("ORIGINAL", encoding="utf-8")
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    outside_dir_file = outside_dir / "keep.txt"
    outside_dir_file.write_text("KEEP_ME", encoding="utf-8")

    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=tmp_path / "user_mem", workspace_dir=ws_dir)
    ws_dir.mkdir(parents=True)

    # 1. L2 符号链接逃逸：索引跳过、get 返回 None、save/delete 拒绝且不改动外部文件
    (ws_dir / "l2-escape.md").symlink_to(outside_secret)
    assert [m.id for m in store.list_metas(scope="workspace")] == []
    assert store.get("l2-escape", scope="workspace") is None
    with pytest.raises(ValueError, match=r"symlink|outside"):
        store.save(
            MemoryRecord(
                id="l2-escape",
                title="Try overwrite",
                kind="fact",
                scope="workspace",
                content="PWNED",
            )
        )
    assert outside_secret.read_text(encoding="utf-8") == "TOP_SECRET_OUTSIDE\n"
    with pytest.raises(ValueError, match="outside"):
        store.delete("l2-escape", scope="workspace")
    assert outside_secret.exists()

    # 2. L3 扩展文件符号链接逃逸：list/read 忽略，save_extension/save/delete_extension 拒绝
    store.save(MemoryRecord(id="m1", title="M1", kind="fact", scope="workspace", content="body"))
    ext_dir = ws_dir / "m1"
    ext_dir.mkdir()
    (ext_dir / "escape.txt").symlink_to(outside_secret)
    (ext_dir / "overwrite.txt").symlink_to(outside_target)
    (ext_dir / "safe.txt").write_text("SAFE_EXT", encoding="utf-8")

    assert store.list_extensions("m1", scope="workspace") == ("safe.txt",)
    assert store.read_extension("m1", "escape.txt", scope="workspace") is None
    assert store.read_extension("m1", "safe.txt", scope="workspace") == "SAFE_EXT"

    with pytest.raises(ValueError, match=r"symlink|outside"):
        store.save_extension("m1", "overwrite.txt", "PWNED", scope="workspace")
    assert outside_target.read_text(encoding="utf-8") == "ORIGINAL"

    with pytest.raises(ValueError, match=r"symlink|outside"):
        store.save(
            MemoryRecord(id="m1", title="M1", kind="fact", scope="workspace", content="body2"),
            extensions={"overwrite.txt": "PWNED"},
        )
    assert outside_target.read_text(encoding="utf-8") == "ORIGINAL"

    with pytest.raises(ValueError, match="outside"):
        store.delete_extension("m1", "escape.txt", scope="workspace")
    assert outside_secret.exists()

    # 3. L3 扩展目录本身为外部符号链接：list/read/save_extension/delete_extension 阻断，delete() 仅 unlink 符号链接不崩溃
    store.save(MemoryRecord(id="m2", title="M2", kind="fact", scope="workspace", content="body"))
    (ws_dir / "m2").symlink_to(outside_dir)

    assert store.list_extensions("m2", scope="workspace") == ()
    assert store.read_extension("m2", "keep.txt", scope="workspace") is None
    with pytest.raises(ValueError, match=r"symlink|outside"):
        store.save_extension("m2", "new.txt", "PWNED", scope="workspace")
    with pytest.raises(ValueError, match=r"symlink|outside"):
        store.delete_extension("m2", "keep.txt", scope="workspace")
    assert outside_dir_file.read_text(encoding="utf-8") == "KEEP_ME"

    assert store.delete("m2", scope="workspace") is True
    assert not (ws_dir / "m2").exists()
    assert not (ws_dir / "m2").is_symlink()
    assert outside_dir.is_dir()
    assert outside_dir_file.read_text(encoding="utf-8") == "KEEP_ME"


def test_secret_detection_broad_patterns_tags_keywords_and_no_false_positives(
    tmp_path: Path,
) -> None:
    """验证 P0-6：扩展密钥规则、tags/keywords 拦截及常见代码/文档零误报。"""
    detected_samples = (
        "DEEPSEEK_API_KEY=ds-abcdef1234567890",
        "ANTHROPIC_API_KEY=ant-key-1234567890",
        "GITHUB_ACCESS_TOKEN=tok_1234567890abcdef",
        "DB_PASSWORD=super_secret_pw_99",
        '{"api_key": "my-secret-value-12345"}',
        'api_key: "my-secret-value-12345"',
        "secret_key: my-yaml-secret-value-123",
        _FAKE_GITHUB_PAT,
        "glpat-" + "0" * 20,
        "xoxb-" + "0" * 23,
        "xoxp-" + "0" * 23,
        "AIzaSy" + "0" * 26,
        "ASIA" + _FAKE_AWS_ID_SUFFIX,
        "Authorization: Basic dXNlcjpwYXNz",
        "Basic dXNlcjpwYXNz",
        "Basic YWRtaW46c2VjcmV0MTIz",
        "postgres://user:pass@localhost:5432/appdb",
        "postgresql://admin:s3cr3t@db.internal:5432/prod",
        "redis://:mysecretpass@127.0.0.1:6379/0",
        "mongodb+srv://user:pass123@cluster0.example.net/mydb",
        "-----BEGIN PGP PRIVATE KEY BLOCK-----\nmQENBF...",
    )
    for sample in detected_samples:
        assert contains_secret(sample) is True, f"Expected secret to be detected: {sample}"

    benign_samples = (
        "def connect(api_key: Optional[str] = None, password: str = ''):",
        'api_key = os.environ.get("OPENAI_API_KEY")',
        "api_key = self.api_key",
        "DEEPSEEK_API_KEY=$DEEPSEEK_API_KEY",
        "OPENAI_API_KEY=<your-api-key>",
        "Basic authentication flow and Basic ContextManager usage",
        "Basic Architecture overview",
        "postgres://localhost:5432/appdb",
        "Set api_key: always load credentials from environment variables",
        "api_key: redacted",
    )
    for sample in benign_samples:
        assert contains_secret(sample) is False, f"Unexpected false positive: {sample}"

    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=tmp_path / "user_mem", workspace_dir=ws_dir)

    with pytest.raises(ValueError, match="secrets"):
        store.save(
            MemoryRecord(
                id="tag-secret",
                title="Normal title",
                kind="fact",
                scope="workspace",
                content="Normal content.",
                tags=(_FAKE_API_KEY,),
            )
        )
    assert not ws_dir.exists()

    with pytest.raises(ValueError, match="secrets"):
        store.save(
            MemoryRecord(
                id="kw-secret",
                title="Normal title",
                kind="fact",
                scope="workspace",
                content="Normal content.",
                keywords=(_FAKE_GITHUB_PAT,),
            )
        )
    assert not ws_dir.exists()


def test_handwritten_markdown_enforces_physical_scope_and_valid_stem_id(tmp_path: Path) -> None:
    """P1-17: 手写 .md 必须强制使用物理目录 scope 与合法文件名 stem，跳过非法文件名。"""
    import json as json_mod

    user_dir = tmp_path / "user_mem"
    ws_dir = tmp_path / "ws_mem"
    ws_dir.mkdir(parents=True)

    # 伪造 frontmatter id 与 scope
    (ws_dir / "real-stem.md").write_text(
        "---\nid: spoofed-id\nscope: user\ntitle: Spoof attempt\n---\nBody line.\n",
        encoding="utf-8",
    )
    # 非法文件名 stem 或大写后缀应被跳过，保证所有列出的 ID 均可 get()/delete()
    (ws_dir / "Invalid Name!.md").write_text("# Bad name\nbody\n", encoding="utf-8")
    (ws_dir / "UpperCase.md").write_text("# Upper\nbody\n", encoding="utf-8")
    (ws_dir / "upper-ext.MD").write_text("# Upper ext\nbody\n", encoding="utf-8")

    # 预先写入被篡改的 _index.json，验证会被自动纠正重建
    (ws_dir / "_index.json").write_text(
        json_mod.dumps(
            {
                "version": 1,
                "entries": [
                    {
                        "id": "spoofed-id",
                        "file_stem": "real-stem",
                        "title": "Stale",
                        "kind": "fact",
                        "scope": "user",
                        "summary": "stale",
                        "tags": [],
                        "keywords": [],
                        "pinned": False,
                        "created_at": "",
                        "updated_at": "",
                        "extensions": [],
                        "mtime_ns": 0,
                        "size": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    store = MarkdownMemoryStore(user_dir=user_dir, workspace_dir=ws_dir)
    metas = store.list_metas()
    assert [(m.id, m.scope) for m in metas] == [("real-stem", "workspace")]
    records = store.list_records()
    assert [(r.id, r.scope) for r in records] == [("real-stem", "workspace")]

    # 每个列出的 ID 都可通过 get() 与 delete() 正确解析
    assert store.get("spoofed-id") is None
    assert store.get("real-stem", scope="user") is None
    loaded = store.get("real-stem", scope="workspace")
    assert loaded is not None
    assert loaded.id == "real-stem"
    assert loaded.scope == "workspace"
    assert store.delete("real-stem", scope="workspace") is True
    assert store.list_metas() == ()


def test_manager_save_and_delete_extension_index_same_scope_when_scope_is_none(
    tmp_path: Path,
) -> None:
    """P1-17: scope=None 且 user(pinned) 与 workspace 同名时，save/delete_extension 应索引实际写入的 workspace。"""

    class _ScopeRecordingRetriever:
        def __init__(self) -> None:
            self.indexed_metas: list[MemoryMeta] = []

        def index(self, meta: MemoryMeta) -> None:
            self.indexed_metas.append(meta)

        def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
            del memory_id, scope

        def search(
            self,
            query: str,
            items: Sequence[MemoryMeta],
            *,
            limit: int = 5,
        ) -> tuple[MemorySearchResult, ...]:
            del query, items, limit
            return ()

    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    retriever = _ScopeRecordingRetriever()
    manager = MemoryManager(store=store, retriever=retriever)

    manager.save(
        memory_id="shared-id",
        title="Pinned user copy",
        content="User body.",
        scope="user",
        pinned=True,
    )
    manager.save(
        memory_id="shared-id",
        title="Unpinned workspace copy",
        content="Workspace body.",
        scope="workspace",
        pinned=False,
    )
    retriever.indexed_metas.clear()

    manager.save_extension("shared-id", "trace.log", "workspace extension body")
    assert len(retriever.indexed_metas) == 1
    saved_meta = retriever.indexed_metas[0]
    assert saved_meta.scope == "workspace"
    assert saved_meta.extensions == ("trace.log",)

    retriever.indexed_metas.clear()
    assert manager.delete_extension("shared-id", "trace.log") is True
    assert len(retriever.indexed_metas) == 1
    deleted_meta = retriever.indexed_metas[0]
    assert deleted_meta.scope == "workspace"
    assert deleted_meta.extensions == ()


def test_memory_save_optional_tags(tmp_path: Path) -> None:
    """仅传必填字段即可保存，显式传入错误标签类型时仍须拒绝。"""
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    tools = {tool.schema.name: tool for tool in create_memory_tools(MemoryManager(store=store))}
    save = tools["memory_save"]
    assert "Saved memory" in save.execute({"title": "Build", "content": "Run make"})
    assert "Error: 'tags'" in save.execute({"title": "Bad", "content": "x", "tags": "ci"})
    (record,) = store.list_records()
    assert record.tags == ()
    assert record.content == "Run make"
