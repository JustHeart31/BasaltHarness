"""内置工具实现与工具调度器导出。"""

from pathlib import Path

from basalt_harness.hooks import HookRegistry
from basalt_harness.memory.manager import MemoryManager
from basalt_harness.memory.tools import create_memory_tools
from basalt_harness.protocols import Tool
from basalt_harness.sandbox.manager import EnvironmentManager
from basalt_harness.skills import LoadSkillTool, SkillLoader
from basalt_harness.subagent import RunSubagentTool, SubagentRunner
from basalt_harness.todo import TodoStore, TodoWriteTool
from basalt_harness.tools.bash import BashTool
from basalt_harness.tools.files import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from basalt_harness.tools.handler import ToolHandler

__all__ = [
    "BashTool",
    "EditFileTool",
    "ListDirTool",
    "LoadSkillTool",
    "ReadFileTool",
    "SearchFilesTool",
    "TodoWriteTool",
    "ToolHandler",
    "WriteFileTool",
    "create_default_tool_handler",
]


def create_default_tool_handler(
    workspace: Path | None = None,
    *,
    hooks: HookRegistry | None = None,
    todo_store: TodoStore | None = None,
    skill_loader: SkillLoader | None = None,
    memory_manager: MemoryManager | None = None,
    subagent_runner: SubagentRunner | None = None,
    environment_manager: EnvironmentManager | None = None,
    environment_name: str | None = None,
    max_tool_output_chars: int | None = None,
) -> ToolHandler:
    """构建包含默认核心工具集的 ToolHandler；按需注册 load_skill、记忆、子 Agent 与执行环境。"""
    if max_tool_output_chars is not None and max_tool_output_chars <= 0:
        raise ValueError("max_tool_output_chars must be positive or None")
    output_limit = max_tool_output_chars if max_tool_output_chars is not None else 12_000
    store = todo_store if todo_store is not None else TodoStore()
    tools: list[Tool] = [
        BashTool(
            cwd=workspace,
            max_output_chars=output_limit,
            environment_manager=environment_manager,
            environment_name=environment_name,
        ),
        ReadFileTool(workspace=workspace, max_output_chars=output_limit),
        ListDirTool(workspace=workspace, max_output_chars=output_limit),
        SearchFilesTool(workspace=workspace, max_output_chars=output_limit),
        WriteFileTool(workspace=workspace),
        EditFileTool(workspace=workspace),
        TodoWriteTool(store=store),
    ]
    if skill_loader is not None:
        tools.append(LoadSkillTool(loader=skill_loader))
    if memory_manager is not None:
        tools.extend(create_memory_tools(memory_manager))
    if subagent_runner is not None:
        tools.append(RunSubagentTool(runner=subagent_runner))

    return ToolHandler(
        tools=tools,
        hooks=hooks,
    )
