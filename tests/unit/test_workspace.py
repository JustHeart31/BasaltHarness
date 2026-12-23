"""Workspace 文件与版本管理模块（路径边界、快照/Diff/回滚、copy/worktree 隔离）离线测试。"""

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from unittest.mock import patch

import pytest

from basalt_harness import (
    EditFileTool,
    EnvironmentConfig,
    EnvironmentManager,
    ModelResponse,
    ReadFileTool,
    SessionLocalEnvironment,
    Workspace,
    WorkspaceError,
    WriteFileTool,
    cli,
)
from basalt_harness.models.openai_compat import OpenAICompatModel
from basalt_harness.types import Message, ToolSchema


class _StubModel:
    """确定性离线 Fake 模型。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self.model = "stub-model"
        self._responses = list(responses)

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        return self._responses.pop(0)


def _git(repo: Path, *args: str) -> None:
    """在测试临时仓库执行 git 命令（使用局部作者信息，不依赖用户全局 git 配置）。"""
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Basalt Test",
            "-c",
            "user.email=test@basalt.local",
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"git {' '.join(args)} failed: {proc.stderr or proc.stdout}"


def test_workspace_boundary_symlinks_and_file_tools_integration(tmp_path: Path) -> None:
    """验证路径边界拦截（含符号链接越界）及文件工具直接接收 Workspace 实例。"""
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    root = tmp_path / "ws"
    root.mkdir()
    (root / "escape_link.txt").symlink_to(outside)

    with pytest.raises(WorkspaceError, match="does not exist"):
        Workspace(tmp_path / "missing")
    with pytest.raises(ValueError, match="Invalid workspace mode"):
        Workspace(root, mode="invalid")  # type: ignore[arg-type]

    ws = Workspace(root)
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.resolve_path("../outside.txt")
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.resolve_path(str(outside))
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.resolve_path("escape_link.txt")

    # 指向工作区外的符号链接不出现在受管文件清单中
    assert ws.list_files() == ()

    # 文件三件套直接兼容传入 Workspace 对象
    writer = WriteFileTool(workspace=ws)
    editor = EditFileTool(workspace=ws)
    reader = ReadFileTool(workspace=ws)

    assert "Wrote " in writer.execute({"path": "src/app.py", "content": "x = 1\n"})
    assert "Replaced 1" in editor.execute(
        {"path": "src/app.py", "old_text": "x = 1", "new_text": "x = 2"}
    )
    read_out = reader.execute({"path": "src/app.py"})
    assert "1: x = 2" in read_out
    assert "escapes workspace" in reader.execute({"path": "../outside.txt"})


def test_workspace_snapshots_diff_and_rollback_without_git(tmp_path: Path) -> None:
    """非 Git 目录下应支持多快照、added/modified/deleted diff、二进制与大文件处理及精确回滚。"""
    root = tmp_path / "project"
    root.mkdir()
    (root / "keep.txt").write_text("line1\nline2\n", encoding="utf-8")
    (root / "remove_me.txt").write_text("bye\n", encoding="utf-8")
    (root / "bin.dat").write_bytes(b"\x00\x01\x02")
    # 超过快照上限的大文件仅记录元数据（不占快照内存），未改动时不计入 diff
    (root / "huge.bin").write_bytes(b"X" * 2048)

    ws = Workspace(root, max_snapshot_file_bytes=1024)
    base_snap = ws.snapshots[0]
    assert base_snap.label == "baseline"
    assert not ws.diff().has_changes

    # 修改、删除、新增及二进制修改
    ws.write_text("keep.txt", "line1\nline2-updated\n")
    ws.delete_file("remove_me.txt")
    ws.write_text("nested/new.txt", "brand new\n")
    (root / "bin.dat").write_bytes(b"\x00\xff\x02")

    mid_snap = ws.snapshot("mid")
    ws.write_text("keep.txt", "line1\nline2-v3\n")
    ws.write_text("temp/only_after_mid.txt", "temporary\n")

    diff_from_base = ws.diff(base_snap.snapshot_id)
    assert [c.path for c in diff_from_base.added] == ["nested/new.txt", "temp/only_after_mid.txt"]
    assert [c.path for c in diff_from_base.modified] == ["bin.dat", "keep.txt"]
    assert [c.path for c in diff_from_base.deleted] == ["remove_me.txt"]

    summary = diff_from_base.format_summary(include_diff=True)
    assert "+line2-v3" in summary
    assert "(binary file changed)" in summary

    # 默认回滚到最新快照（mid）：撤销 v3 修改并删除 temp/only_after_mid.txt 与空目录
    undone_mid = ws.rollback()
    assert undone_mid.base_snapshot_id == mid_snap.snapshot_id
    assert ws.read_text("keep.txt") == "line1\nline2-updated\n"
    assert not (root / "temp").exists()
    assert (root / "nested" / "new.txt").is_file()

    # 回滚到基线快照：彻底还原全部变更并清理新增目录
    ws.rollback(base_snap.snapshot_id)
    assert ws.read_text("keep.txt") == "line1\nline2\n"
    assert ws.read_text("remove_me.txt") == "bye\n"
    assert (root / "bin.dat").read_bytes() == b"\x00\x01\x02"
    assert not (root / "nested").exists()
    assert not ws.diff().has_changes

    with pytest.raises(WorkspaceError, match="Unknown snapshot"):
        ws.rollback("snap_9999")
    with pytest.raises(WorkspaceError, match="only available for isolated"):
        ws.apply_to_source()


def test_workspace_copy_isolation_apply_and_session_shell_integration(tmp_path: Path) -> None:
    """copy 隔离副本中的文件与 shell 改动不影响源目录，apply_to_source 后精确合回并自动清理。"""
    source = tmp_path / "src_repo"
    source.mkdir()
    (source / "a.txt").write_text("orig-a\n", encoding="utf-8")
    (source / "drop.txt").write_text("to-drop\n", encoding="utf-8")
    (source / ".transcripts").mkdir()
    (source / ".transcripts" / "old.json").write_text("{}", encoding="utf-8")

    with Workspace.create_isolated(source, prefer_worktree=True) as ws:
        assert ws.mode == "copy"
        assert ws.is_isolated is True
        isolated_root = ws.root
        assert isolated_root != source.resolve()
        # 忽略目录不会被拷贝
        assert not (isolated_root / ".transcripts").exists()

        # 与 SessionLocalEnvironment 联调：所有命令仅作用在隔离副本
        with EnvironmentManager(base_config=EnvironmentConfig(workspace=ws.root)) as env_mgr:
            env_mgr.register_factory("session", SessionLocalEnvironment, default=True)
            res = env_mgr.execute("echo updated > a.txt && rm drop.txt && echo added > b.txt")
            assert res.ok is True

        # 合回前源目录丝毫未变
        assert (source / "a.txt").read_text(encoding="utf-8") == "orig-a\n"
        assert (source / "drop.txt").is_file()
        assert not (source / "b.txt").exists()

        applied = ws.apply_to_source()
        assert {c.path for c in applied.changes} == {"a.txt", "b.txt", "drop.txt"}
        assert (source / "a.txt").read_text(encoding="utf-8") == "updated\n"
        assert (source / "b.txt").read_text(encoding="utf-8") == "added\n"
        assert not (source / "drop.txt").exists()

    assert ws.is_closed is True
    assert not isolated_root.exists()
    # 源目录完好
    assert source.is_dir()


def test_workspace_worktree_mode_isolation_apply_and_cleanup(tmp_path: Path) -> None:
    """Git 仓库下应支持真实 worktree 隔离、合回与关闭清理；非 Git 目录显式指定抛错。"""
    if shutil.which("git") is None:
        pytest.skip("git executable is not available")

    non_git = tmp_path / "plain"
    non_git.mkdir()
    with pytest.raises(WorkspaceError, match="not a git repository"):
        Workspace(non_git, mode="worktree")

    repo = tmp_path / "git_repo"
    repo.mkdir()
    _git(repo, "init")
    (repo / "README.md").write_text("hello git\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")

    with Workspace.create_isolated(repo, prefer_worktree=True) as ws:
        assert ws.mode == "worktree"
        wt_root = ws.root
        assert wt_root.is_dir()
        assert wt_root != repo.resolve()

        ws.write_text("README.md", "hello worktree\n")
        ws.write_text("new_mod.py", "VALUE = 42\n")
        assert (repo / "README.md").read_text(encoding="utf-8") == "hello git\n"
        assert not (repo / "new_mod.py").exists()

        applied = ws.apply_to_source()
        assert {c.path for c in applied.changes} == {"README.md", "new_mod.py"}
        assert (repo / "README.md").read_text(encoding="utf-8") == "hello worktree\n"
        assert (repo / "new_mod.py").read_text(encoding="utf-8") == "VALUE = 42\n"

    assert not wt_root.exists()
    proc = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(wt_root) not in proc.stdout


def test_cli_interactive_snapshot_diff_and_rollback_commands(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """交互 CLI 应支持 /snapshot、/diff 与 /rollback 本地版本控制命令。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    workspace = tmp_path / "proj"
    workspace.mkdir()
    note = workspace / "note.txt"
    note.write_text("v1\n", encoding="utf-8")
    monkeypatch.chdir(workspace)

    monkeypatch.setattr(
        OpenAICompatModel,
        "from_env",
        classmethod(lambda cls, environ: _StubModel([])),
    )

    mutated = False

    def _fake_input(_prompt: str = "") -> str:
        nonlocal mutated
        cmd = next(inputs)
        if cmd == "/diff" and not mutated:
            # 仅在第一次 /diff 之前模拟一次文件修改
            note.write_text("v2\n", encoding="utf-8")
            mutated = True
        return cmd

    inputs = iter(
        [
            "/snapshot before-edit",
            "/diff",
            "/rollback snap_0002",
            "/diff",
            "exit",
        ]
    )
    monkeypatch.setattr("builtins.input", _fake_input)

    assert cli.main(["--cwd", str(workspace), "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert "Created snapshot 'snap_0002' (before-edit" in out
    assert "+v2" in out
    assert "Rolled back to 'snap_0002'" in out
    assert note.read_text(encoding="utf-8") == "v1\n"


def test_workspace_closed_guards_prevent_source_wipe_and_all_io(tmp_path: Path) -> None:
    """P0-1: close()/discard() 后调用 diff/apply_to_source/rollback 等必须抛错，绝不清空源目录。"""
    source = tmp_path / "src_repo"
    source.mkdir()
    (source / "important.txt").write_text("keep me\n", encoding="utf-8")
    (source / "nested").mkdir()
    (source / "nested" / "data.txt").write_text("precious\n", encoding="utf-8")

    ws = Workspace(source, mode="copy")
    ws.write_text("important.txt", "modified in copy\n")
    ws.discard()
    # 重复 close/discard 保持幂等
    ws.close()
    assert ws.is_closed is True

    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.apply_to_source()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.diff()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.changed_files()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.rollback()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.snapshot("after-close")
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.list_files()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.resolve_path("important.txt")
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.read_text("important.txt")
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.write_text("important.txt", "nope")
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        ws.delete_file("important.txt")

    # 源目录文件必须毫发无损
    assert (source / "important.txt").read_text(encoding="utf-8") == "keep me\n"
    assert (source / "nested" / "data.txt").read_text(encoding="utf-8") == "precious\n"

    # direct 模式关闭后同样拒绝继续访问，且不删除源目录
    direct = Workspace(source, mode="direct")
    direct.close()
    with pytest.raises(WorkspaceError, match="Workspace is closed"):
        direct.diff()
    assert (source / "important.txt").is_file()


def test_workspace_large_file_tracking_diff_apply_and_rollback(tmp_path: Path) -> None:
    """P0-2: 超过 max_snapshot_file_bytes 的文件应按摘要追踪，避免误删与静默丢弃并控制快照内存。"""
    source = tmp_path / "src_large"
    source.mkdir()
    (source / "grow.dat").write_bytes(b"small-init")
    (source / "stay_big.dat").write_bytes(b"A" * 2048)
    (source / "edit_big.dat").write_bytes(b"B" * 2048)
    (source / "shrink_big.dat").write_bytes(b"C" * 2048)
    (source / "drop_big.dat").write_bytes(b"D" * 2048)

    with Workspace(source, mode="copy", max_snapshot_file_bytes=1024) as ws:
        base = ws.snapshots[0]
        # 大文件字节不驻留快照内存，仅记录元数据
        assert "grow.dat" in base.files
        assert "stay_big.dat" not in base.files
        assert "stay_big.dat" in base.large_files
        assert base.large_files["stay_big.dat"].size == 2048
        assert base.file_count == 5

        # 1) 小文件增长超过阈值：应判为 modified，绝不能判为 deleted
        grown_payload = b"G" * 3000
        (ws.root / "grow.dat").write_bytes(grown_payload)
        # 2) 新增超限大文件：应判为 added
        added_payload = b"N" * 2500
        (ws.root / "new_big.dat").write_bytes(added_payload)
        # 3) 原超限大文件同体积修改：SHA-256 变化 -> modified
        edited_payload = b"E" * 2048
        (ws.root / "edit_big.dat").write_bytes(edited_payload)
        # 4) 原超限大文件缩小到阈值以下：modified
        shrunk_payload = b"tiny"
        (ws.root / "shrink_big.dat").write_bytes(shrunk_payload)
        # 5) 原超限大文件删除：deleted
        (ws.root / "drop_big.dat").unlink()

        ws_diff = ws.diff()
        assert [c.path for c in ws_diff.added] == ["new_big.dat"]
        assert [c.path for c in ws_diff.modified] == [
            "edit_big.dat",
            "grow.dat",
            "shrink_big.dat",
        ]
        assert [c.path for c in ws_diff.deleted] == ["drop_big.dat"]
        # 未修改的 stay_big.dat 不在 diff 中
        assert all(c.path != "stay_big.dat" for c in ws_diff.changes)

        # 拍摄新快照后仍不将超限大文件载入 files 内存
        after_snap = ws.snapshot("after-large-edits")
        assert "grow.dat" not in after_snap.files
        assert "grow.dat" in after_snap.large_files
        assert "new_big.dat" not in after_snap.files
        assert "new_big.dat" in after_snap.large_files

        # apply_to_source 流式合回：绝不删除 grow.dat，且 new_big.dat 与各类修改准确落盘
        ws.apply_to_source()
        assert (source / "grow.dat").read_bytes() == grown_payload
        assert (source / "new_big.dat").read_bytes() == added_payload
        assert (source / "edit_big.dat").read_bytes() == edited_payload
        assert (source / "shrink_big.dat").read_bytes() == shrunk_payload
        assert (source / "stay_big.dat").read_bytes() == b"A" * 2048
        assert not (source / "drop_big.dat").exists()

    # 验证大文件场景下的 rollback 行为
    rb_dir = tmp_path / "rb_large"
    rb_dir.mkdir()
    (rb_dir / "small.dat").write_bytes(b"orig-small")
    (rb_dir / "pre_big.dat").write_bytes(b"P" * 2048)

    ws_rb = Workspace(rb_dir, mode="direct", max_snapshot_file_bytes=1024)
    # 小文件长大 + 新增超限大文件均可精确回滚
    (rb_dir / "small.dat").write_bytes(b"Z" * 3000)
    (rb_dir / "added_big.dat").write_bytes(b"Q" * 3000)
    ws_rb.rollback()
    assert (rb_dir / "small.dat").read_bytes() == b"orig-small"
    assert not (rb_dir / "added_big.dat").exists()
    assert (rb_dir / "pre_big.dat").read_bytes() == b"P" * 2048

    # 若基线时即超限的大文件被修改，rollback 应原子报错而非 KeyError 或半回滚
    (rb_dir / "small.dat").write_bytes(b"changed-small")
    (rb_dir / "pre_big.dat").write_bytes(b"X" * 2048)
    with pytest.raises(WorkspaceError, match="max_snapshot_file_bytes"):
        ws_rb.rollback()
    assert (rb_dir / "small.dat").read_bytes() == b"changed-small"


def test_workspace_delete_file_unlinks_internal_symlink_without_deleting_target(
    tmp_path: Path,
) -> None:
    """P1-1: delete_file() 删除工作区内符号链接时仅移除链接本身，绝不误删目标文件，并拒绝越界链接。"""
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_file = outside_dir / "secret.txt"
    outside_file.write_text("do-not-delete\n", encoding="utf-8")

    root = tmp_path / "ws"
    root.mkdir()
    target_file = root / "real.txt"
    target_file.write_text("precious\n", encoding="utf-8")
    nested_dir = root / "sub"
    nested_dir.mkdir()
    internal_link = nested_dir / "link.txt"
    internal_link.symlink_to(target_file)
    dangling_link = root / "dangling.txt"
    dangling_link.symlink_to(root / "nonexistent_inside.txt")
    escape_link = root / "escape.txt"
    escape_link.symlink_to(outside_file)
    escape_dir_link = root / "escape_dir"
    escape_dir_link.symlink_to(outside_dir)

    ws = Workspace(root)

    # 1) 删除内部符号链接：仅删除链接本身并清理空父目录，原目标文件完好无损
    assert ws.delete_file("sub/link.txt") is True
    assert not internal_link.is_symlink()
    assert not nested_dir.exists()
    assert target_file.is_file()
    assert target_file.read_text(encoding="utf-8") == "precious\n"

    # 2) 悬空但指向工作区内的符号链接也可安全删除
    assert ws.delete_file("dangling.txt") is True
    assert not dangling_link.is_symlink()

    # 3) 指向工作区外的符号链接与经由越界目录符号链接的路径必须拒绝
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.delete_file("escape.txt")
    with pytest.raises(WorkspaceError, match="escapes workspace"):
        ws.delete_file("escape_dir/secret.txt")
    assert outside_file.read_text(encoding="utf-8") == "do-not-delete\n"
    assert escape_link.is_symlink()


def test_workspace_file_directory_swap_rollback_and_apply_to_source(tmp_path: Path) -> None:
    """P1-2: 文件与同名目录互换时，rollback() 与 apply_to_source() 均不得触发 IsADirectoryError。"""
    # 1) direct 模式 rollback()：覆盖 文件->目录、目录->文件、文件->空目录 三种互换
    rb_root = tmp_path / "rb_swap"
    rb_root.mkdir()
    (rb_root / "a.txt").write_text("file-a\n", encoding="utf-8")
    (rb_root / "b").mkdir()
    (rb_root / "b" / "child.txt").write_text("child-b\n", encoding="utf-8")
    (rb_root / "empty_swap").write_text("orig-empty\n", encoding="utf-8")

    ws_rb = Workspace(rb_root, mode="direct")

    # a.txt: 文件 -> 目录/子文件
    (rb_root / "a.txt").unlink()
    (rb_root / "a.txt").mkdir()
    (rb_root / "a.txt" / "child.txt").write_text("now-dir\n", encoding="utf-8")

    # b: 目录/子文件 -> 同名文件
    shutil.rmtree(rb_root / "b")
    (rb_root / "b").write_text("now-file\n", encoding="utf-8")

    # empty_swap: 文件 -> 空目录
    (rb_root / "empty_swap").unlink()
    (rb_root / "empty_swap").mkdir()

    ws_rb.rollback()
    assert (rb_root / "a.txt").is_file()
    assert (rb_root / "a.txt").read_text(encoding="utf-8") == "file-a\n"
    assert (rb_root / "b").is_dir()
    assert (rb_root / "b" / "child.txt").read_text(encoding="utf-8") == "child-b\n"
    assert (rb_root / "empty_swap").is_file()
    assert (rb_root / "empty_swap").read_text(encoding="utf-8") == "orig-empty\n"
    assert not ws_rb.diff().has_changes

    # 2) isolated copy 模式 apply_to_source()：覆盖 目录->文件 与 文件->目录 双向合回
    src_root = tmp_path / "apply_swap"
    src_root.mkdir()
    (src_root / "foo").mkdir()
    (src_root / "foo" / "bar.txt").write_text("in-dir\n", encoding="utf-8")
    (src_root / "alpha").write_text("as-file\n", encoding="utf-8")

    with Workspace(src_root, mode="copy") as ws_iso:
        # foo: 目录/子文件 -> 同名文件（字典序 "foo" < "foo/bar.txt"）
        shutil.rmtree(ws_iso.root / "foo")
        (ws_iso.root / "foo").write_text("now-a-file\n", encoding="utf-8")

        # alpha: 文件 -> 目录/子文件
        (ws_iso.root / "alpha").unlink()
        (ws_iso.root / "alpha").mkdir()
        (ws_iso.root / "alpha" / "nested.txt").write_text("now-in-dir\n", encoding="utf-8")

        ws_iso.apply_to_source()

    assert (src_root / "foo").is_file()
    assert (src_root / "foo").read_text(encoding="utf-8") == "now-a-file\n"
    assert (src_root / "alpha").is_dir()
    assert (src_root / "alpha" / "nested.txt").read_text(encoding="utf-8") == "now-in-dir\n"


def test_workspace_worktree_mode_on_git_subdirectory(tmp_path: Path) -> None:
    """P1-3: 在 Git 子目录创建 worktree 时应按 --show-prefix 对齐根目录、精确合回并完整清理。"""
    if shutil.which("git") is None:
        pytest.skip("git executable is not available")

    repo = tmp_path / "mono_repo"
    subdir = repo / "packages" / "sub"
    subdir.mkdir(parents=True)
    _git(repo, "init")
    (repo / "root_only.txt").write_text("root\n", encoding="utf-8")
    (subdir / "mod.py").write_text("X = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial monorepo")

    with Workspace(subdir, mode="worktree") as ws:
        wt_scoped_root = ws.root
        # worktree 根目录应指向 tree/packages/sub，仅管理子目录内文件
        assert wt_scoped_root.name == "sub"
        assert wt_scoped_root.parent.name == "packages"
        wt_tmp_parent = wt_scoped_root.parents[2]
        assert wt_tmp_parent.name.startswith("basalt-ws-wt-")
        assert ws.list_files() == ("mod.py",)

        ws.write_text("mod.py", "X = 2\n")
        ws.write_text("extra.py", "Y = 3\n")
        assert (subdir / "mod.py").read_text(encoding="utf-8") == "X = 1\n"

        applied = ws.apply_to_source()
        assert {c.path for c in applied.changes} == {"extra.py", "mod.py"}
        assert (subdir / "mod.py").read_text(encoding="utf-8") == "X = 2\n"
        assert (subdir / "extra.py").read_text(encoding="utf-8") == "Y = 3\n"
        # 不得出现错位的 packages/sub/packages/sub/mod.py
        assert not (subdir / "packages").exists()
        assert (repo / "root_only.txt").read_text(encoding="utf-8") == "root\n"

    # close() 后整个临时 worktree 父目录与 git worktree 注册信息均应完全清理
    assert not wt_tmp_parent.exists()
    proc = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert str(wt_tmp_parent) not in proc.stdout

    # 未提交进 HEAD 的子目录应干净报错且不残留临时 worktree
    untracked_sub = repo / "untracked_pkg"
    untracked_sub.mkdir()
    with pytest.raises(WorkspaceError, match="does not exist in HEAD"):
        Workspace(untracked_sub, mode="worktree")


def test_missing_copy_never_deletes_source(tmp_path: Path) -> None:
    """临时副本被外部清理后，不得把源文件全部判定为删除。"""
    note = tmp_path / "note.txt"
    note.write_bytes(b"keep")
    with Workspace(tmp_path, mode="copy") as ws:
        shutil.rmtree(ws.root)
        with pytest.raises(WorkspaceError):
            ws.apply_to_source()
        assert note.read_bytes() == b"keep"


@pytest.mark.parametrize("limit", [1, 1024])
def test_incomplete_snapshot_is_rejected(tmp_path: Path, limit: int) -> None:
    """普通文件或大文件读取失败时保留上一份完整快照，也禁止合回。"""
    note = tmp_path / "note.txt"
    note.write_bytes(b"keep")
    with Workspace(tmp_path, mode="copy", max_snapshot_file_bytes=limit) as ws:
        baseline = ws.snapshots
        with patch.object(Path, "open", side_effect=PermissionError("denied")):
            with pytest.raises(WorkspaceError, match=r"note\.txt"):
                ws.snapshot()
            assert ws.snapshots == baseline
            with pytest.raises(WorkspaceError, match=r"note\.txt"):
                ws.apply_to_source()
        assert note.read_bytes() == b"keep"
        assert ws.snapshot().snapshot_id == "snap_0002"


def test_incomplete_walk_and_copy_are_rejected(tmp_path: Path) -> None:
    """目录枚举和副本初始化失败都不能产生残缺基线。"""
    note = tmp_path / "note.txt"
    note.write_bytes(b"keep")
    ws = Workspace(tmp_path)
    with (
        patch("os.scandir", side_effect=PermissionError("denied")),
        pytest.raises(WorkspaceError, match="denied"),
    ):
        ws.diff()
    with (
        patch("shutil.copy2", side_effect=PermissionError("denied")),
        pytest.raises(WorkspaceError, match="denied"),
        Workspace(tmp_path, mode="copy"),
    ):
        pass


@pytest.mark.parametrize("ignored", ["build/cache", "nested/mod.pyc"])
def test_rollback_protects_ignored_files(tmp_path: Path, ignored: str) -> None:
    """回滚同名目录前，先验证忽略文件与其他受管文件都不会被部分删除。"""
    target = tmp_path / "note"
    target.write_bytes(b"old")
    ws = Workspace(tmp_path)
    target.unlink()
    cache = target / ignored
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"cache")
    added = ws.write_text("added.txt", "added")
    with pytest.raises(WorkspaceError, match="note"):
        ws.rollback()
    assert cache.read_bytes() == b"cache"
    assert added.read_bytes() == b"added"


def test_apply_protects_ignored_files(tmp_path: Path) -> None:
    """副本看不到源目录中的忽略文件，合回前应在源目录预检。"""
    target = tmp_path / "note"
    cache = target / ".basalt" / "memory.md"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"keep")
    managed = target / "managed.txt"
    managed.write_bytes(b"original")
    with Workspace(tmp_path, mode="copy") as ws:
        ws.delete_file("note/managed.txt")
        ws.write_text("note", "replacement")
        with pytest.raises(WorkspaceError, match="note"):
            ws.apply_to_source()
    assert cache.read_bytes() == b"keep"
    assert managed.read_bytes() == b"original"


def test_recreated_copy_is_not_applied_or_cleaned(tmp_path: Path) -> None:
    """副本被删除并原地重建时，即使文件系统复用 inode，也不能合回或清理新目录。"""
    source = tmp_path / "source"
    source.mkdir()
    note = source / "note.txt"
    note.write_bytes(b"keep")
    copy = tmp_path / "copy"
    copy.mkdir()
    with patch("tempfile.mkdtemp", return_value=str(copy)), Workspace(source, mode="copy") as ws:
        shutil.rmtree(copy)
        copy.mkdir()
        other = copy / "other.txt"
        other.write_bytes(b"unrelated")
        with pytest.raises(WorkspaceError):
            ws.apply_to_source()
    assert note.read_bytes() == b"keep"
    assert not (source / "other.txt").exists()
    assert other.read_bytes() == b"unrelated"


def test_cli_recovers_from_scan_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """扫描失败应显示错误并继续接收命令，恢复后可以正常创建快照。"""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        OpenAICompatModel, "from_env", classmethod(lambda cls, environ: _StubModel([]))
    )
    inputs = iter(["/diff", "/snapshot", "/snapshot recovered", "exit"])
    original = Path.read_bytes
    note = tmp_path / "note.txt"
    note.write_bytes(b"initial")

    def read_denied(path: Path) -> bytes:
        if path == note:
            raise PermissionError("temporary failure")
        return original(path)

    def fake_input(_prompt: str = "") -> str:
        cmd = next(inputs)
        monkeypatch.setattr(
            Path, "read_bytes", read_denied if cmd in ("/diff", "/snapshot") else original
        )
        return cmd

    monkeypatch.setattr("builtins.input", fake_input)
    assert cli.main(["--cwd", str(tmp_path), "--color", "never"]) == 0
    out = capsys.readouterr().out
    assert out.count("temporary failure") == 2
    assert "Created snapshot 'snap_0002' (recovered" in out
