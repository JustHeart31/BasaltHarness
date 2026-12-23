"""内存任务清单组件：`TodoStore`、`TodoWriteTool` 与 `TodoStopHook`。"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from basalt_harness.hooks import StopContext, StopDecision
from basalt_harness.types import ToolSchema

TodoStatus: TypeAlias = Literal["pending", "in_progress", "completed"]

_STATUS_MARKERS: dict[TodoStatus, str] = {
    "pending": "[ ]",
    "in_progress": "[>]",
    "completed": "[x]",
}

_TODO_WRITE_SCHEMA = ToolSchema(
    name="todo_write",
    description=(
        "Replace the current in-memory todo list for multi-step task tracking. "
        "Always pass the full updated list; at most one item may be 'in_progress'."
    ),
    parameters={
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Full ordered list of todo items.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Unique non-empty identifier for the todo item.",
                        },
                        "content": {
                            "type": "string",
                            "description": "Non-empty description of the task step.",
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                            "description": "Current execution status of the todo item.",
                        },
                    },
                    "required": ["id", "content", "status"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["todos"],
        "additionalProperties": False,
    },
)


def _parse_status(value: Any) -> TodoStatus | None:
    """将输入值窄化校验为合法的 TodoStatus。"""
    if value == "pending":
        return "pending"
    if value == "in_progress":
        return "in_progress"
    if value == "completed":
        return "completed"
    return None


@dataclass(frozen=True, slots=True)
class TodoItem:
    """单条待办任务数据结构。"""

    id: str
    content: str
    status: TodoStatus


class TodoStore:
    """基于内存的任务清单状态容器，内含唯一性、数量上限与单进行中约束。"""

    def __init__(self, *, max_items: int = 20) -> None:
        if max_items <= 0:
            raise ValueError("max_items must be positive")
        self.max_items = max_items
        self._items: tuple[TodoItem, ...] = ()

    @property
    def items(self) -> tuple[TodoItem, ...]:
        """返回当前全部任务的只读快照。"""
        return self._items

    @property
    def pending_items(self) -> tuple[TodoItem, ...]:
        """返回尚未完成（pending 或 in_progress）的任务列表。"""
        return tuple(item for item in self._items if item.status != "completed")

    def is_all_completed(self) -> bool:
        """清单为空或所有任务均已标记为 completed 时返回 True。"""
        return not self.pending_items

    def replace(self, items: Sequence[TodoItem]) -> tuple[TodoItem, ...]:
        """全量校验并替换当前任务清单，返回规范化后的新快照。"""
        if len(items) > self.max_items:
            raise ValueError(f"Too many todo items ({len(items)} > max_items={self.max_items}).")

        seen_ids: set[str] = set()
        normalized: list[TodoItem] = []
        in_progress_count = 0

        for idx, item in enumerate(items):
            item_id = item.id.strip()
            if not item_id:
                raise ValueError(f"Todo item at index {idx} has an empty 'id'.")
            if item_id in seen_ids:
                raise ValueError(f"Duplicate todo id: '{item_id}'.")
            seen_ids.add(item_id)

            content = item.content.strip()
            if not content:
                raise ValueError(f"Todo item '{item_id}' has empty 'content'.")

            status = _parse_status(item.status)
            if status is None:
                raise ValueError(
                    f"Todo item '{item_id}' has invalid status '{item.status}'. "
                    "Expected 'pending', 'in_progress', or 'completed'."
                )
            if status == "in_progress":
                in_progress_count += 1
                if in_progress_count > 1:
                    raise ValueError("Only one todo item can be 'in_progress' at a time.")

            normalized.append(TodoItem(id=item_id, content=content, status=status))

        self._items = tuple(normalized)
        return self._items

    def format_summary(self) -> str:
        """格式化输出当前清单进度与各条目状态。"""
        if not self._items:
            return "(no todos)"

        completed = sum(1 for item in self._items if item.status == "completed")
        lines = [f"Todos ({completed}/{len(self._items)} completed):"]
        for item in self._items:
            marker = _STATUS_MARKERS[item.status]
            lines.append(f"{marker} {item.id}: {item.content}")
        return "\n".join(lines)


@dataclass(slots=True)
class TodoWriteTool:
    """供模型全量更新内存任务清单的 `todo_write` 工具。"""

    store: TodoStore = field(default_factory=TodoStore)
    _schema: ToolSchema = field(default=_TODO_WRITE_SCHEMA, init=False, repr=False)

    @property
    def schema(self) -> ToolSchema:
        """返回 todo_write 工具的 Schema 定义。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """校验参数并全量替换 TodoStore 内容，返回最新进度视图。"""
        raw_todos = arguments.get("todos")
        if not isinstance(raw_todos, list):
            return "Error: 'todos' must be a list of todo items."

        parsed: list[TodoItem] = []
        for idx, entry in enumerate(raw_todos):
            if not isinstance(entry, dict):
                return f"Error: todo item at index {idx} must be an object."
            raw_id = entry.get("id")
            raw_content = entry.get("content")
            raw_status = entry.get("status")
            if not isinstance(raw_id, str):
                return f"Error: todo item at index {idx} 'id' must be a string."
            if not isinstance(raw_content, str):
                return f"Error: todo item at index {idx} 'content' must be a string."
            status = _parse_status(raw_status)
            if status is None:
                return (
                    f"Error: todo item at index {idx} has invalid status {raw_status!r}. "
                    "Expected 'pending', 'in_progress', or 'completed'."
                )
            parsed.append(TodoItem(id=raw_id, content=raw_content, status=status))

        try:
            self.store.replace(parsed)
        except ValueError as exc:
            return f"Error: {exc}"
        return self.store.format_summary()


@dataclass(slots=True)
class TodoStopHook:
    """在 Agent 准备结束时检查 TodoStore；若仍有未完成项则打回续跑。"""

    store: TodoStore
    max_bounces: int = 3
    _bounces: int = field(default=0, init=False, repr=False)
    _last_steps: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if isinstance(self.max_bounces, bool) or self.max_bounces < 1:
            raise ValueError("max_bounces must be at least 1")

    def reset(self) -> None:
        """重置连续打回计数与步数游标。"""
        self._bounces = 0
        self._last_steps = 0

    def __call__(self, context: StopContext) -> StopDecision:
        """存在未完成待办事项时阻止提前停止，超过 max_bounces 后放行避免死循环。"""
        if context.stop_reason == "max_steps" or self.store.is_all_completed():
            self.reset()
            return StopDecision.stop()

        if context.steps < self._last_steps:
            self._bounces = 0
        self._last_steps = context.steps

        if self._bounces >= self.max_bounces:
            self.reset()
            return StopDecision.stop()

        self._bounces += 1
        remaining = "\n".join(
            f"- [{item.status}] {item.id}: {item.content}" for item in self.store.pending_items
        )
        return StopDecision.continue_with(
            "You still have unfinished todo items. Please complete them and update "
            f"todo_write before stopping:\n{remaining}"
        )
