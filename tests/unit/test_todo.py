"""TodoStore、TodoWriteTool 与 TodoStopHook 的离线单元测试。"""

import pytest

from basalt_harness import StopContext, TodoItem, TodoStopHook, TodoStore, TodoWriteTool


def test_todo_store_replace_summary_and_constraints() -> None:
    """TodoStore 应支持全量替换、进度汇总，并严格校验唯一性/上限/单进行中约束。"""
    store = TodoStore(max_items=3)
    assert store.items == ()
    assert store.is_all_completed()
    assert store.format_summary() == "(no todos)"

    updated = store.replace(
        [
            TodoItem(id=" 1 ", content=" first step ", status="completed"),
            TodoItem(id="2", content="second step", status="in_progress"),
            TodoItem(id="3", content="third step", status="pending"),
        ]
    )
    assert [item.id for item in updated] == ["1", "2", "3"]
    assert [item.content for item in updated] == ["first step", "second step", "third step"]
    assert not store.is_all_completed()
    assert [item.id for item in store.pending_items] == ["2", "3"]
    assert store.format_summary() == (
        "Todos (1/3 completed):\n[x] 1: first step\n[>] 2: second step\n[ ] 3: third step"
    )

    with pytest.raises(ValueError, match="max_items"):
        TodoStore(max_items=0)
    with pytest.raises(ValueError, match="Too many todo items"):
        store.replace(
            [
                TodoItem(id="1", content="a", status="pending"),
                TodoItem(id="2", content="b", status="pending"),
                TodoItem(id="3", content="c", status="pending"),
                TodoItem(id="4", content="d", status="pending"),
            ]
        )
    with pytest.raises(ValueError, match="empty 'id'"):
        store.replace([TodoItem(id="  ", content="a", status="pending")])
    with pytest.raises(ValueError, match="Duplicate todo id"):
        store.replace(
            [
                TodoItem(id="1", content="a", status="pending"),
                TodoItem(id="1", content="b", status="pending"),
            ]
        )
    with pytest.raises(ValueError, match="empty 'content'"):
        store.replace([TodoItem(id="1", content="   ", status="pending")])
    with pytest.raises(ValueError, match="Only one todo item can be 'in_progress'"):
        store.replace(
            [
                TodoItem(id="1", content="a", status="in_progress"),
                TodoItem(id="2", content="b", status="in_progress"),
            ]
        )


def test_todo_write_tool_executes_and_validates_arguments() -> None:
    """TodoWriteTool 应支持正常写入/清空，并将非法输入转化为 Error 文本。"""
    store = TodoStore()
    tool = TodoWriteTool(store=store)

    ok = tool.execute(
        {
            "todos": [
                {"id": "1", "content": "read code", "status": "completed"},
                {"id": "2", "content": "write tests", "status": "pending"},
            ]
        }
    )
    assert "Todos (1/2 completed):" in ok
    assert "[ ] 2: write tests" in ok

    cleared = tool.execute({"todos": []})
    assert cleared == "(no todos)"
    assert store.items == ()

    assert "Error: 'todos' must be a list" in tool.execute({"todos": "not a list"})
    assert "must be an object" in tool.execute({"todos": ["bad"]})
    assert "'id' must be a string" in tool.execute(
        {"todos": [{"id": 1, "content": "x", "status": "pending"}]}
    )
    assert "'content' must be a string" in tool.execute(
        {"todos": [{"id": "1", "content": 123, "status": "pending"}]}
    )
    assert "invalid status" in tool.execute(
        {"todos": [{"id": "1", "content": "x", "status": "blocked"}]}
    )
    assert "Only one todo item can be 'in_progress'" in tool.execute(
        {
            "todos": [
                {"id": "1", "content": "a", "status": "in_progress"},
                {"id": "2", "content": "b", "status": "in_progress"},
            ]
        }
    )


def test_todo_stop_hook_allows_empty_or_completed_and_blocks_unfinished() -> None:
    """TodoStopHook 在清单为空或全部完成时放行，存在未完成项时打回并列出条目。"""
    store = TodoStore()
    hook = TodoStopHook(store=store)
    ctx = StopContext(content="done", steps=1, stop_reason="completed", messages=())

    assert hook(ctx).allow_stop

    store.replace([TodoItem(id="1", content="pending task", status="pending")])
    blocked = hook(ctx)
    assert not blocked.allow_stop
    assert blocked.feedback is not None
    assert "[pending] 1: pending task" in blocked.feedback

    store.replace([TodoItem(id="1", content="pending task", status="completed")])
    assert hook(ctx).allow_stop


def test_todo_stop_hook_max_bounces_prevents_infinite_loop_and_resets() -> None:
    """P1-16: TodoStopHook 应校验 max_bounces >= 1，超限后放行并自动重置计数。"""
    store = TodoStore()
    with pytest.raises(ValueError, match="max_bounces"):
        TodoStopHook(store=store, max_bounces=0)
    with pytest.raises(ValueError, match="max_bounces"):
        TodoStopHook(store=store, max_bounces=-2)
    with pytest.raises(ValueError, match="max_bounces"):
        TodoStopHook(store=store, max_bounces=True)

    store.replace([TodoItem(id="1", content="unfinished", status="pending")])
    hook = TodoStopHook(store=store, max_bounces=2)
    ctx_s1 = StopContext(content="try 1", steps=1, stop_reason="completed", messages=())
    ctx_s2 = StopContext(content="try 2", steps=2, stop_reason="completed", messages=())
    ctx_s3 = StopContext(content="try 3", steps=3, stop_reason="completed", messages=())

    assert not hook(ctx_s1).allow_stop
    assert not hook(ctx_s2).allow_stop
    # 第 3 次触达 max_bounces=2 上限，允许停止并重置计数
    assert hook(ctx_s3).allow_stop

    # 下一轮运行应重新拥有完整 max_bounces 预算
    assert not hook(ctx_s1).allow_stop
    # 遭遇 max_steps 时应立即放行并重置计数
    ctx_max = StopContext(content="capped", steps=2, stop_reason="max_steps", messages=())
    assert hook(ctx_max).allow_stop
    assert not hook(ctx_s1).allow_stop
    assert not hook(ctx_s2).allow_stop
    assert hook(ctx_s3).allow_stop
