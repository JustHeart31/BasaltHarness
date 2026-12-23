"""ReadFileTool、WriteFileTool 与 EditFileTool 的离线单元测试。"""

from collections.abc import Sequence
from pathlib import Path

import pytest

from basalt_harness import (
    EditFileTool,
    ListDirTool,
    ModelResponse,
    ReadFileTool,
    SearchFilesTool,
    ToolCall,
    Workspace,
    WriteFileTool,
    cli,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import Message, ToolSchema


def test_read_file_reads_lines_range_and_respects_limits(tmp_path: Path) -> None:
    """应支持全量读取、按行分页、默认行数上限与字符截断。"""
    target = tmp_path / "sample.txt"
    target.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    reader = ReadFileTool(workspace=tmp_path)
    full = reader.execute({"path": "sample.txt"})
    assert "lines 1-4 of 4" in full
    assert "1: line1" in full
    assert "4: line4" in full

    sliced = reader.execute({"path": "sample.txt", "start_line": 2, "end_line": 3})
    assert "lines 2-3 of 4" in sliced
    assert "2: line2" in sliced
    assert "3: line3" in sliced
    assert "1: line1" not in sliced
    assert "pass start_line=4 to continue" in sliced

    paged_reader = ReadFileTool(workspace=tmp_path, default_max_lines=2)
    paged = paged_reader.execute({"path": "sample.txt"})
    assert "lines 1-2 of 4" in paged
    assert "2 more lines" in paged

    trunc_reader = ReadFileTool(workspace=tmp_path, max_output_chars=40)
    truncated = trunc_reader.execute({"path": "sample.txt"})
    assert "truncated" in truncated


def test_read_file_handles_edge_cases_and_invalid_arguments(tmp_path: Path) -> None:
    """应处理空文件、二进制/非 UTF-8 文件、目录、越界行号与 bool 等非法参数。"""
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    short_file = tmp_path / "short.txt"
    short_file.write_text("one\ntwo\n", encoding="utf-8")
    bin_file = tmp_path / "bin.dat"
    bin_file.write_bytes(b"\x00\x01\x02")
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe")
    subdir = tmp_path / "dir"
    subdir.mkdir()

    reader = ReadFileTool(workspace=tmp_path)
    assert reader.execute({"path": "empty.txt"}) == "(empty file)"
    assert reader.execute({"path": "empty.txt", "start_line": 2}) == "(empty file)"
    assert "binary file" in reader.execute({"path": "bin.dat"})
    assert "not valid UTF-8" in reader.execute({"path": "bad.txt"})
    assert "is a directory" in reader.execute({"path": "dir"})
    assert "file not found" in reader.execute({"path": "missing.txt"})
    assert "exceeds total lines" in reader.execute({"path": "short.txt", "start_line": 5})

    # 校验 start_line / end_line 非法输入（包含 bool）
    assert "positive integer" in reader.execute({"path": "empty.txt", "start_line": True})
    assert "positive integer" in reader.execute({"path": "empty.txt", "end_line": False})
    assert "positive integer" in reader.execute({"path": "empty.txt", "start_line": 0})
    assert "greater than or equal to" in reader.execute(
        {"path": "empty.txt", "start_line": 3, "end_line": 2}
    )

    with pytest.raises(ValueError, match="max_output_chars"):
        ReadFileTool(max_output_chars=0)
    with pytest.raises(ValueError, match="default_max_lines"):
        ReadFileTool(default_max_lines=0)


def test_write_file_creates_parents_overwrites_and_validates(tmp_path: Path) -> None:
    """WriteFileTool 应自动创建父目录、支持覆写与空内容，并拦截目录目标与非法参数。"""
    writer = WriteFileTool(workspace=tmp_path)

    res1 = writer.execute({"path": "nested/dir/a.txt", "content": "first\nsecond"})
    assert "Wrote 12 chars (2 lines)" in res1
    assert (tmp_path / "nested/dir/a.txt").read_text(encoding="utf-8") == "first\nsecond"

    res2 = writer.execute({"path": "nested/dir/a.txt", "content": ""})
    assert "Wrote 0 chars (0 lines)" in res2
    assert (tmp_path / "nested/dir/a.txt").read_text(encoding="utf-8") == ""

    (tmp_path / "folder").mkdir()
    assert "is a directory" in writer.execute({"path": "folder", "content": "x"})
    assert "'content' must be a string" in writer.execute({"path": "a.txt", "content": 123})
    assert "'path' must be a non-empty string" in writer.execute({"path": " ", "content": "x"})


def test_edit_file_replaces_uniquely_and_handles_ambiguity(tmp_path: Path) -> None:
    """EditFileTool 应拦截零匹配与歧义匹配，支持 replace_all 与参数校验。"""
    target = tmp_path / "code.py"
    target.write_text("x = 1\ny = x + 1\nz = x + 2\n", encoding="utf-8")

    editor = EditFileTool(workspace=tmp_path)

    assert "not found" in editor.execute(
        {"path": "code.py", "old_text": "not_here", "new_text": "ok"}
    )
    assert "matched 3 times" in editor.execute(
        {"path": "code.py", "old_text": "x", "new_text": "val"}
    )

    unique_res = editor.execute(
        {"path": "code.py", "old_text": "y = x + 1", "new_text": "y = x + 9"}
    )
    assert "Replaced 1 occurrence(s)" in unique_res
    assert "y = x + 9" in target.read_text(encoding="utf-8")

    all_res = editor.execute(
        {"path": "code.py", "old_text": "x", "new_text": "v", "replace_all": True}
    )
    assert "Replaced 3 occurrence(s)" in all_res
    assert target.read_text(encoding="utf-8") == "v = 1\ny = v + 9\nz = v + 2\n"

    assert "'old_text' must be a non-empty string" in editor.execute(
        {"path": "code.py", "old_text": "", "new_text": "a"}
    )
    assert "'new_text' must be a string" in editor.execute(
        {"path": "code.py", "old_text": "v", "new_text": None}
    )
    assert "'replace_all' must be a boolean" in editor.execute(
        {"path": "code.py", "old_text": "v", "new_text": "w", "replace_all": "yes"}
    )


def test_file_tools_enforce_workspace_boundary(tmp_path: Path) -> None:
    """配置 workspace 时，三件套均应拦截相对路径逃逸与外部绝对路径。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")

    reader = ReadFileTool(workspace=workspace)
    writer = WriteFileTool(workspace=workspace)
    editor = EditFileTool(workspace=workspace)

    for tool, extra_args in (
        (reader, {}),
        (writer, {"content": "hack"}),
        (editor, {"old_text": "secret", "new_text": "hack"}),
    ):
        rel_escape = tool.execute({"path": "../secret.txt", **extra_args})
        abs_escape = tool.execute({"path": str(outside), **extra_args})
        assert "escapes workspace" in rel_escape
        assert "escapes workspace" in abs_escape

    assert outside.read_text(encoding="utf-8") == "secret"


def test_list_dir_and_search_files_cover_discovery_filters_and_boundary(tmp_path: Path) -> None:
    """list_dir 与 search_files 应支持递归跳过缓存目录、过滤检索及工作区边界保护。"""
    workspace = tmp_path / "ws"
    (workspace / "pkg").mkdir(parents=True)
    (workspace / "tests").mkdir()
    (workspace / ".git").mkdir()
    (workspace / ".git" / "config").write_text("SECRET_MARKER\n", encoding="utf-8")
    (workspace / "pkg" / "core.py").write_text(
        "def compute_total():\n    return 42  # NEEDLE_OK\n", encoding="utf-8"
    )
    (workspace / "pkg" / "bin.dat").write_bytes(b"\x00NEEDLE_OK\xff")
    (workspace / "tests" / "test_core.py").write_text(
        "def test_ok():\n    assert compute_total() == 42\n", encoding="utf-8"
    )
    (workspace / "README.md").write_text("OrderFlow needle_ok doc\n", encoding="utf-8")

    lister = ListDirTool(workspace=workspace)
    top = lister.execute({})
    assert "pkg/" in top
    assert "tests/" in top
    assert "README.md" in top

    rec = lister.execute({"recursive": True})
    assert "pkg/core.py" in rec
    assert "tests/test_core.py" in rec
    assert ".git/config" not in rec

    capped = lister.execute({"recursive": True, "max_entries": 2})
    assert "more entries" in capped
    assert "escapes workspace" in lister.execute({"path": ".."})
    assert "is not a directory" in lister.execute({"path": "README.md"})

    searcher = SearchFilesTool(workspace=workspace)
    lit = searcher.execute({"pattern": "NEEDLE_OK"})
    assert "pkg/core.py:2:" in lit
    assert "bin.dat" not in lit
    assert "README.md" not in lit

    ci = searcher.execute({"pattern": "needle_ok", "case_sensitive": False, "glob": "*.md"})
    assert "README.md:1:" in ci
    assert "pkg/core.py" not in ci

    rx = searcher.execute({"pattern": r"def\s+\w+\(\):", "is_regex": True, "glob": "*.py"})
    assert "pkg/core.py:1:" in rx
    assert "tests/test_core.py:1:" in rx

    assert "invalid regular expression" in searcher.execute(
        {"pattern": "[unclosed", "is_regex": True}
    )
    assert "No matches" in searcher.execute({"pattern": "SECRET_MARKER"})
    assert "escapes workspace" in searcher.execute({"pattern": "x", "path": ".."})


def test_search_files_and_list_dir_block_escaping_symlinks(tmp_path: Path) -> None:
    """P0-4: list_dir 与 search_files 应拦截逃逸工作区的符号链接，绝不泄露外部内容或元数据。"""
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_secret = outside_dir / "secret.txt"
    secret_payload = "TOP_SECRET_EXTERNAL_PAYLOAD_12345\n"
    outside_secret.write_text(secret_payload, encoding="utf-8")
    outside_size = len(secret_payload.encode("utf-8"))

    workspace = tmp_path / "ws"
    (workspace / "nested").mkdir(parents=True)
    safe_file = workspace / "safe.txt"
    safe_file.write_text("SAFE_INTERNAL_MARKER\n", encoding="utf-8")

    # 逃逸符号链接：顶层文件、顶层目录、断链与嵌套文件
    (workspace / "escape_file.txt").symlink_to(outside_secret)
    (workspace / "escape_dir").symlink_to(outside_dir)
    (workspace / "broken_escape.txt").symlink_to(outside_dir / "nonexistent.txt")
    (workspace / "nested" / "deep_escape.txt").symlink_to(outside_secret)
    # 合法的工作区内部符号链接与循环符号链接
    (workspace / "internal_link.txt").symlink_to(safe_file)
    (workspace / "loop_a").symlink_to(workspace / "loop_b")
    (workspace / "loop_b").symlink_to(workspace / "loop_a")

    ws_obj = Workspace(workspace)

    for ws_arg in (workspace, ws_obj):
        lister = ListDirTool(workspace=ws_arg)
        searcher = SearchFilesTool(workspace=ws_arg)

        top = lister.execute({})
        assert "safe.txt" in top
        assert "internal_link.txt" in top
        assert "nested/" in top
        assert "escape_file.txt" not in top
        assert "escape_dir" not in top
        assert "broken_escape.txt" not in top
        assert f"({outside_size} bytes)" not in top

        rec = lister.execute({"recursive": True})
        assert "safe.txt" in rec
        assert "nested/" in rec
        assert "escape_file.txt" not in rec
        assert "escape_dir" not in rec
        assert "broken_escape.txt" not in rec
        assert "deep_escape.txt" not in rec

        # search_files 绝不能通过符号链接读取工作区外文件内容
        assert "No matches" in searcher.execute({"pattern": "TOP_SECRET_EXTERNAL_PAYLOAD"})
        assert "escapes workspace" in searcher.execute(
            {"pattern": "TOP_SECRET", "path": "escape_file.txt"}
        )
        assert "escapes workspace" in searcher.execute(
            {"pattern": "TOP_SECRET", "path": "escape_dir"}
        )

        # 合法的内部文件与内部符号链接仍可正常命中
        safe_hits = searcher.execute({"pattern": "SAFE_INTERNAL_MARKER"})
        assert "safe.txt:1:" in safe_hits
        assert "internal_link.txt:1:" in safe_hits


def test_cli_default_without_cwd_enforces_workspace_boundary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P0-3: cli.main() 省略 --cwd 时也应向主 Agent 文件工具传入已解析工作区，禁止越界读写。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("DO_NOT_LEAK\n", encoding="utf-8")

    workspace = tmp_path / "proj"
    workspace.mkdir()
    (workspace / "inside.txt").write_text("ok\n", encoding="utf-8")
    monkeypatch.chdir(workspace)

    captured_tool_messages: list[Message] = []

    class _EscapeProbeModel:
        def __init__(self) -> None:
            self.model = "stub-model"
            self._step = 0

        def generate(
            self,
            messages: Sequence[Message],
            tools: Sequence[ToolSchema] = (),
        ) -> ModelResponse:
            self._step += 1
            if self._step == 1:
                return ModelResponse(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="tc_read",
                            name="read_file",
                            arguments={"path": "../outside_secret.txt"},
                        ),
                        ToolCall(
                            id="tc_list",
                            name="list_dir",
                            arguments={"path": ".."},
                        ),
                        ToolCall(
                            id="tc_search",
                            name="search_files",
                            arguments={"pattern": "DO_NOT_LEAK", "path": ".."},
                        ),
                        ToolCall(
                            id="tc_write",
                            name="write_file",
                            arguments={"path": "../outside_secret.txt", "content": "pwned"},
                        ),
                        ToolCall(
                            id="tc_edit",
                            name="edit_file",
                            arguments={
                                "path": "../outside_secret.txt",
                                "old_text": "DO_NOT_LEAK",
                                "new_text": "pwned",
                            },
                        ),
                    ),
                )
            captured_tool_messages.extend(m for m in messages if m.get("role") == "tool")
            return ModelResponse(content="done")

    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: _EscapeProbeModel()),
    )

    exit_code = cli.main(["--quiet", "--no-memory", "--no-subagent", "probe boundary"])
    assert exit_code == 0
    assert len(captured_tool_messages) == 5
    for msg in captured_tool_messages:
        content = str(msg.get("content", ""))
        assert "escapes workspace" in content
        assert "DO_NOT_LEAK" not in content
    assert outside_secret.read_text(encoding="utf-8") == "DO_NOT_LEAK\n"


def test_read_and_edit_file_enforce_max_file_size_cap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """P1-17: ReadFileTool 与 EditFileTool 应拒绝超出大小上限的超大文件，防止 OOM。"""
    import basalt_harness.tools.files as files_mod

    huge = tmp_path / "huge.txt"
    huge.write_text("A" * 1024, encoding="utf-8")
    monkeypatch.setattr(files_mod, "_MAX_READ_FILE_BYTES", 256)

    reader = ReadFileTool(workspace=tmp_path)
    editor = EditFileTool(workspace=tmp_path)

    read_out = reader.execute({"path": "huge.txt"})
    assert "too large to read" in read_out
    edit_out = editor.execute({"path": "huge.txt", "old_text": "AAA", "new_text": "BBB"})
    assert "too large to read" in edit_out

    # 边界以内正常读写
    small = tmp_path / "small.txt"
    small.write_text("hello world\n", encoding="utf-8")
    assert "1: hello world" in reader.execute({"path": "small.txt"})
    assert "Replaced 1 occurrence" in editor.execute(
        {"path": "small.txt", "old_text": "world", "new_text": "basalt"}
    )


def test_search_files_guards_against_redos_while_allowing_normal_regex(tmp_path: Path) -> None:
    """P1-17: SearchFilesTool 应拦截明显 ReDoS 与超长正则，同时允许常见合法工程正则。"""
    import time

    target = tmp_path / "sample.py"
    target.write_text(
        "def compute_ip():\n"
        "    # TODO(alice): validate 192.168.1.10 and foobar\n"
        f"    payload = '{'a' * 60}!'\n",
        encoding="utf-8",
    )
    searcher = SearchFilesTool(workspace=tmp_path)

    unsafe_patterns = (
        "(a+)+$",
        "(a*)*$",
        "([a-z]+)+$",
        "(a|aa)+$",
        r"(\w+\s?)+$",
        "(.*a){20}",
        "a.*a.*a.*a.*b",
        r"(a+)\1+",
        "a" * 501,
    )
    started = time.monotonic()
    for pat in unsafe_patterns:
        out = searcher.execute({"pattern": pat, "is_regex": True})
        assert out.startswith("Error:"), f"Expected unsafe regex to be rejected: {pat} -> {out}"
    assert time.monotonic() - started < 1.0

    # 常见合法工程正则应继续正常工作
    assert "sample.py:1:" in searcher.execute({"pattern": r"def\s+\w+\(\):", "is_regex": True})
    assert "sample.py:2:" in searcher.execute(
        {"pattern": r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "is_regex": True}
    )
    assert "sample.py:2:" in searcher.execute({"pattern": r"TODO\([^)]+\):", "is_regex": True})
    assert "sample.py:2:" in searcher.execute({"pattern": r"(?:foo|bar)+", "is_regex": True})
