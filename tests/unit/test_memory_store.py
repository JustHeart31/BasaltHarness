"""长期记忆模块（MarkdownMemoryStore、KeywordMemoryRetriever、MemoryManager、工具与 CLI）离线测试。"""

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
    MemoryRecord,
    MemoryScope,
    MemorySearchResult,
    ModelResponse,
    ToolCall,
    cli,
    contains_secret,
    create_default_tool_handler,
    create_memory_tools,
    resolve_memory_slash_command,
    slugify_memory_id,
)
from basalt_harness.display import summarize_tool_call
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import Message, ToolSchema


class _StubModel:
    """确定性离线 Fake 模型：按预设队列返回响应并记录收到的消息。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.model = "fake-memory-model"
        self._responses = list(responses)
        self.calls: list[list[Message]] = []
        self.tool_names: list[list[str]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        self.calls.append([dict(m) for m in messages])
        self.tool_names.append([t.name for t in tools])
        return self._responses.pop(0)


class _RecordingRetriever:
    """用于验证 MemoryRetriever 协议解耦钩子的 Fake 检索器。"""

    def __init__(self) -> None:
        self.indexed: list[str] = []
        self.removed: list[tuple[str, MemoryScope]] = []
        self.searched: list[tuple[str, int]] = []

    def index(self, record: MemoryRecord) -> None:
        self.indexed.append(record.id)

    def remove(self, memory_id: str, *, scope: MemoryScope) -> None:
        self.removed.append((memory_id, scope))

    def search(
        self,
        query: str,
        records: Sequence[MemoryRecord],
        *,
        limit: int = 5,
    ) -> tuple[MemorySearchResult, ...]:
        self.searched.append((query, limit))
        return tuple(MemorySearchResult(record=r, score=1.0) for r in records[:limit])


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


def test_markdown_store_lazy_dirs_roundtrip_update_and_handwritten_fallback(
    tmp_path: Path,
) -> None:
    """MarkdownMemoryStore 应惰性建目录、保留 created_at 并兼容无 frontmatter 的手写 .md。"""
    user_dir = tmp_path / "user_mem"
    ws_dir = tmp_path / "ws_mem"
    store = MarkdownMemoryStore(user_dir=user_dir, workspace_dir=ws_dir)

    # 构造与空查询不得提前创建目录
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
    assert not user_dir.exists()
    assert first.path is not None and first.path.is_file()
    assert first.created_at and first.updated_at

    # 更新同 ID 时保留 created_at 并刷新 updated_at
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
    ids = [r.id for r in all_records]
    assert ids == ["no-commit", "plain-note"]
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

    secret_samples = (
        "sk-1234567890abcdefghijklmnop",
        "ghp_1234567890abcdefghij",
        "AKIAIOSFODNN7EXAMPLE",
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
    # 只剩 user 一份时，不传 scope 可安全删除
    assert store.delete("shared-rule") is True
    assert store.get("shared-rule") is None


def test_keyword_retriever_and_manager_hooks_and_prompt_budget(tmp_path: Path) -> None:
    """验证中英文关键词检索排序、检索器协议钩子与索引预算截断。"""
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    retriever = KeywordMemoryRetriever()
    manager = MemoryManager(store=store, retriever=retriever)

    empty_prompt = manager.render_prompt_section()
    assert "## Long-Term Memory" in empty_prompt
    assert "(no saved memories yet)" in empty_prompt

    manager.save(
        memory_id="offline-tests",
        title="离线单元测试规范",
        content="所有单元测试必须在离线环境下运行，不依赖网络。",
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

    zh_hits = manager.search("离线测试")
    assert zh_hits and zh_hits[0].record.id == "offline-tests"

    en_hits = manager.search("concise style")
    assert en_hits and en_hits[0].record.id == "reply-style"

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


def test_memory_tools_crud_validation_and_display_summaries(tmp_path: Path) -> None:
    """验证 4 个记忆工具的正常读写、参数校验、密钥拦截与标题摘要。"""
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    manager = MemoryManager(store=store)
    tools = {tool.schema.name: tool for tool in create_memory_tools(manager)}

    assert set(tools) == {"memory_search", "memory_read", "memory_save", "memory_delete"}

    save_out = tools["memory_save"].execute(
        {
            "memory_id": "check-cmd",
            "title": "Run check script",
            "content": "Always run ./scripts/check.sh before finishing.",
            "kind": "rule",
            "scope": "workspace",
            "tags": ["quality", "ci"],
            "pinned": True,
        }
    )
    assert "Saved memory 'check-cmd'" in save_out
    assert "pinned=True" in save_out

    # 非法参数与密钥拦截
    assert "Error:" in tools["memory_save"].execute({"title": "", "content": "x"})
    assert "Error:" in tools["memory_save"].execute(
        {"title": "Leak", "content": "sk-1234567890abcdefghijklmnop"}
    )
    assert "Error:" in tools["memory_search"].execute({"query": ""})
    assert "Error:" in tools["memory_search"].execute({"query": "check", "limit": 0})
    assert "Error:" in tools["memory_read"].execute({"memory_id": "../bad"})
    assert "not found" in tools["memory_read"].execute({"memory_id": "missing"})

    search_out = tools["memory_search"].execute({"query": "check.sh"})
    assert "check-cmd" in search_out
    assert "[pinned]" in search_out

    read_out = tools["memory_read"].execute({"memory_id": "check-cmd"})
    assert "Always run ./scripts/check.sh before finishing." in read_out
    assert "tags: quality, ci" in read_out

    assert "Deleted memory 'check-cmd'" in tools["memory_delete"].execute(
        {"memory_id": "check-cmd"}
    )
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
        summarize_tool_call(ToolCall(id="3", name="memory_save", arguments={"memory_id": "b"}))
        == "MemorySave(b)"
    )
    assert (
        summarize_tool_call(ToolCall(id="4", name="memory_delete", arguments={"memory_id": "c"}))
        == "MemoryDelete(c)"
    )


def test_resolve_memory_slash_commands_and_passthrough(tmp_path: Path) -> None:
    """验证 /memory、/remember、/forget 解析、禁用态提示与普通路径透传。"""
    # 普通路径和技能指令必须透传
    store = MarkdownMemoryStore(user_dir=tmp_path / "u", workspace_dir=tmp_path / "w")
    manager = MemoryManager(store=store)
    assert resolve_memory_slash_command("/home/user/a.py", manager).action == "passthrough"
    assert resolve_memory_slash_command("/skills", manager).action == "passthrough"
    assert resolve_memory_slash_command("hello", manager).action == "passthrough"

    # 禁用记忆时返回明确错误
    disabled = resolve_memory_slash_command("/memory", None)
    assert disabled.action == "local_reply"
    assert disabled.is_error is True
    assert "disabled" in disabled.text

    # /remember 带选项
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

    res_eq = resolve_memory_slash_command("/remember --kind=fact 项目使用 Python 3.11+", manager)
    assert res_eq.is_error is False
    assert res_eq.saved_record is not None and res_eq.saved_record.kind == "fact"

    res_list = resolve_memory_slash_command("/memory", manager)
    assert saved_id in res_list.text

    res_search = resolve_memory_slash_command("/memory search 中文回复", manager)
    assert saved_id in res_search.text

    res_show = resolve_memory_slash_command(f"/memory show {saved_id}", manager)
    assert "永远用中文回复" in res_show.text

    res_forget = resolve_memory_slash_command(f"/forget --user {saved_id}", manager)
    assert res_forget.is_error is False
    assert "Deleted memory" in res_forget.text


def test_agent_loop_persists_memory_across_sessions_and_survives_compaction(
    tmp_path: Path,
) -> None:
    """端到端离线验证：会话 1 保存置顶规则，会话 2 自动注入索引与 P0 约束并在压缩后保留。"""
    workspace = tmp_path / "repo"
    workspace.mkdir()
    store = MarkdownMemoryStore(
        user_dir=tmp_path / "user_mem",
        workspace_dir=workspace / ".basalt" / "memory",
    )
    manager = MemoryManager(store=store)

    # 会话 1：模型主动调用 memory_save 保存置顶规则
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
                            "content": "Do not run git commit or git push automatically.",
                            "kind": "rule",
                            "scope": "workspace",
                            "tags": ["git"],
                            "pinned": True,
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
    assert "memory_save" in model_1.tool_names[0]

    # 会话 2：新建 BasaltAgent 实例并挂载压缩器，验证目录注入、P0 置顶保留与按需读取
    model_2 = _StubModel(
        [
            ModelResponse(
                tool_calls=(
                    ToolCall(id="s1", name="memory_search", arguments={"query": "commit"}),
                    ToolCall(
                        id="r1", name="memory_read", arguments={"memory_id": "keep-uncommitted"}
                    ),
                )
            ),
            ModelResponse(content="Confirmed rule."),
        ]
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
    assert "## Long-Term Memory" in system_prompt
    assert "keep-uncommitted" in system_prompt
    assert any("keep-uncommitted" in c for c in agent_2.context_manager.pinned_constraints)

    # 塞入长历史触发压缩，验证置顶规则仍保留在模型可见消息中
    agent_2.context_manager.add_user("Old noisy request " * 20)
    res_2 = agent_2.run("Should I commit?")
    assert res_2.content == "Confirmed rule."
    assert any(
        "Keep changes uncommitted" in str(msg.get("content") or "") for msg in model_2.calls[-1]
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

    # --no-memory 禁用长期记忆工具与斜杠指令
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


def test_markdown_store_memory_cache_hits_write_through_and_external_invalidation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证按 (mtime_ns, size) 内存缓存命中、save 写穿、clear_cache 与外部增删改自动失效。"""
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

    # 1. save() 写穿缓存：后续 list_records / get / search 均不触发磁盘解析
    saved = manager.save(
        memory_id="cached-note",
        title="Cache note",
        content="Initial cached content.",
        kind="fact",
        scope="workspace",
    )
    assert saved.path is not None
    assert read_calls == 0

    assert len(store.list_records()) == 1
    assert store.get("cached-note") is not None
    assert len(manager.search("cached")) == 1
    assert read_calls == 0

    # 2. clear_cache() 后首次读取回源一次，再次读取继续命中缓存
    store.clear_cache()
    assert len(store.list_records()) == 1
    assert read_calls == 1
    assert len(store.list_records()) == 1
    assert store.get("cached-note") is not None
    assert read_calls == 1

    # 3. 外部直接修改文件内容：自动失效并重新读取
    saved.path.write_text(
        "# Cache note\nExternally updated content with extra text.", encoding="utf-8"
    )
    updated = store.get("cached-note")
    assert updated is not None
    assert "Externally updated content" in updated.content
    assert read_calls == 2

    # 4. 外部新增文件：list_records 只解析新增文件，旧文件继续命中缓存
    extra_path = ws_dir / "external-extra.md"
    extra_path.write_text("# Extra note\nAdded outside store.", encoding="utf-8")
    ids = [r.id for r in store.list_records()]
    assert set(ids) == {"cached-note", "external-extra"}
    assert read_calls == 3

    # 5. 外部删除文件：list_records 清理残留缓存；get() 返回 None 且清除缓存项
    extra_path.unlink()
    assert [r.id for r in store.list_records()] == ["cached-note"]
    assert extra_path.resolve() not in store._file_cache

    saved.path.unlink()
    assert store.get("cached-note") is None
    assert saved.path.resolve() not in store._file_cache
    assert store.list_records() == ()
