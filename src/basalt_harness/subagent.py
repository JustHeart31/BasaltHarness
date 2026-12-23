"""同步 Subagent 委派机制：独立上下文与待办、继承安全 Hook、过程留痕与结果回传。"""

import json
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from basalt_harness.compaction import CompactionConfig, ContextCompactor
from basalt_harness.events import EventHandler
from basalt_harness.hooks import HookRegistry, PostToolHook, PreToolHook, StopHook
from basalt_harness.memory.manager import MemoryManager
from basalt_harness.memory.tools import (
    MemoryReadExtensionTool,
    MemoryReadTool,
    MemorySearchTool,
    create_memory_tools,
)
from basalt_harness.models.openai_compat import ModelError
from basalt_harness.protocols import Model, Tool
from basalt_harness.sandbox.manager import EnvironmentManager
from basalt_harness.skills import LoadSkillTool, SkillLoader
from basalt_harness.todo import TodoStopHook, TodoStore, TodoWriteTool
from basalt_harness.tools.bash import BashTool
from basalt_harness.tools.files import (
    EditFileTool,
    ListDirTool,
    ReadFileTool,
    SearchFilesTool,
    WriteFileTool,
)
from basalt_harness.tools.handler import ToolHandler
from basalt_harness.types import Message, StopReason, TokenUsage, ToolSchema

_RESEARCH_SYSTEM_PROMPT = (
    "You are a focused read-only research subagent inside BasaltHarness. "
    "Investigate the delegated task thoroughly using your read-only tools. "
    "Use list_dir or search_files to discover file paths before calling read_file; "
    "never guess non-existent filenames. "
    "Stay strictly scoped to the delegated task and do not load unrelated skills or memories "
    "unless explicitly asked. "
    "Do not attempt to modify files or execute destructive actions. "
    "Return a concise, strictly factual conclusion citing exact file paths and evidence."
)

_MAX_STEPS_WRAPUP_PROMPT = (
    "You have reached the maximum step limit and can no longer call tools. "
    "Provide a concise, strictly factual summary of everything you discovered so far, "
    "citing exact file paths and noting what remains unfinished."
)

_WORKER_SYSTEM_PROMPT = (
    "You are a focused execution subagent inside BasaltHarness. "
    "Complete the delegated task independently in the shared workspace, "
    "track multi-step work with your own todo list when useful, and run appropriate checks. "
    "Return a concise summary of changes made, verification results, and any remaining issues."
)

_RESEARCH_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "list_dir",
        "search_files",
        "memory_search",
        "memory_read",
        "memory_read_extension",
        "load_skill",
    }
)

_WORKER_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "bash",
        "read_file",
        "list_dir",
        "search_files",
        "write_file",
        "edit_file",
        "todo_write",
        "memory_search",
        "memory_read",
        "memory_read_extension",
        "memory_save",
        "memory_delete",
        "load_skill",
    }
)


def _truncate(text: str, max_chars: int) -> str:
    """超过字符上限时保留首尾片段，避免子 Agent 过长回复污染主上下文。"""
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head = max_chars // 2
    tail = max_chars - head
    return f"{text[:head]}\n... [truncated {omitted} chars] ...\n{text[-tail:]}"


def _make_subagent_id(profile_name: str) -> str:
    """生成带角色名、UTC 时间戳与随机后缀的唯一子 Agent 运行标识。"""
    safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in profile_name)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = uuid.uuid4().hex[:8]
    return f"subagent_{safe_name}_{stamp}_{suffix}"


def _last_non_empty_assistant_text(messages: Sequence[Message]) -> str:
    """从消息序列倒序提取最近一条非空 assistant 文本，作为 max_steps 兜底摘要。"""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return ""


def _last_assistant_had_tool_calls(messages: Sequence[Message]) -> bool:
    """判断消息序列中最近一条 assistant 回复是否包含工具调用。"""
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        return isinstance(tool_calls, list) and bool(tool_calls)
    return False


def _usage_to_dict(usage: TokenUsage | None) -> dict[str, int] | None:
    """将 TokenUsage 转换为可 JSON 序列化的字典。"""
    if usage is None:
        return None
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _build_subagent_prompt(task: str, context: str | None) -> str:
    """拼装发给子 Agent 独立上下文的初始任务提示词。"""
    cleaned_task = task.strip()
    if context is None or not context.strip():
        return cleaned_task
    return f"## Context\n{context.strip()}\n\n## Task\n{cleaned_task}"


@dataclass(frozen=True, slots=True)
class SubagentProfile:
    """子 Agent 角色档位定义：控制提示词、工具白名单、步数上限与可选独立模型。"""

    name: str
    description: str
    system_prompt: str
    allowed_tools: frozenset[str] | None = None
    max_steps: int = 16
    enable_todo: bool = False
    read_only_memory: bool = True
    model: Model | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SubagentProfile.name must be non-empty")
        if self.max_steps <= 0:
            raise ValueError("SubagentProfile.max_steps must be positive")


def create_default_subagent_profiles() -> dict[str, SubagentProfile]:
    """构建内置默认子 Agent 档位：`research`（只读调研）与 `worker`（可执行）。"""
    return {
        "research": SubagentProfile(
            name="research",
            description="Read-only research subagent for reading files, searching memories, and summarizing evidence.",
            system_prompt=_RESEARCH_SYSTEM_PROMPT,
            allowed_tools=_RESEARCH_ALLOWED_TOOLS,
            max_steps=16,
            enable_todo=False,
            read_only_memory=True,
        ),
        "worker": SubagentProfile(
            name="worker",
            description="Execution subagent allowed to edit files, run bash (under safety hooks), and track its own todos.",
            system_prompt=_WORKER_SYSTEM_PROMPT,
            allowed_tools=_WORKER_ALLOWED_TOOLS,
            max_steps=20,
            enable_todo=True,
            read_only_memory=False,
        ),
    }


@dataclass(frozen=True, slots=True)
class SubagentResult:
    """单次同步 Subagent 执行完成后的结构化结果与可选留痕路径。"""

    subagent_id: str
    profile: str
    task: str
    content: str
    stop_reason: StopReason
    steps: int
    tool_call_count: int
    elapsed_seconds: float
    usage: TokenUsage | None = None
    transcript_path: Path | None = None
    messages: tuple[Message, ...] = ()


class SubagentRunner:
    """按 SubagentProfile 组装完全隔离的 BasaltAgent 实例并同步执行。"""

    def __init__(
        self,
        model: Model,
        *,
        workspace: Path | None = None,
        profiles: Mapping[str, SubagentProfile] | None = None,
        pre_tool_hooks: Sequence[PreToolHook] = (),
        post_tool_hooks: Sequence[PostToolHook] = (),
        skill_loader: SkillLoader | None = None,
        memory_manager: MemoryManager | None = None,
        transcript_dir: Path | None = None,
        compaction_config: CompactionConfig | None = None,
        extra_tools: Sequence[Tool] = (),
        max_depth: int = 1,
        current_depth: int = 0,
        event_handler: EventHandler | None = None,
        environment_manager: EnvironmentManager | None = None,
        environment_name: str | None = None,
        max_tool_output_chars: int | None = None,
    ) -> None:
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")
        if current_depth < 0:
            raise ValueError("current_depth must be non-negative")
        if max_tool_output_chars is not None and max_tool_output_chars <= 0:
            raise ValueError("max_tool_output_chars must be positive or None")

        chosen_profiles = (
            dict(profiles) if profiles is not None else create_default_subagent_profiles()
        )
        if not chosen_profiles:
            raise ValueError("profiles must not be empty")
        for key, profile in chosen_profiles.items():
            if key != profile.name:
                raise ValueError(
                    f"Profile key '{key}' does not match profile.name '{profile.name}'"
                )

        self._model = model
        self._workspace = workspace
        self._profiles: dict[str, SubagentProfile] = chosen_profiles
        self._pre_tool_hooks: tuple[PreToolHook, ...] = tuple(pre_tool_hooks)
        self._post_tool_hooks: tuple[PostToolHook, ...] = tuple(post_tool_hooks)
        self._skill_loader = skill_loader
        self._memory_manager = memory_manager
        self._transcript_dir = (
            transcript_dir.expanduser().resolve() if transcript_dir is not None else None
        )
        self._compaction_config = compaction_config
        self._extra_tools: tuple[Tool, ...] = tuple(extra_tools)
        self._max_depth = max_depth
        self._current_depth = current_depth
        self._event_handler = event_handler
        self._environment_manager = environment_manager
        self._environment_name = environment_name
        self._max_tool_output_chars = max_tool_output_chars

    @property
    def profiles(self) -> dict[str, SubagentProfile]:
        """返回已注册子 Agent 档位字典的浅拷贝。"""
        return dict(self._profiles)

    @property
    def profile_names(self) -> tuple[str, ...]:
        """返回已注册子 Agent 档位名称元组。"""
        return tuple(self._profiles)

    @property
    def max_depth(self) -> int:
        """返回允许的最大委派嵌套深度。"""
        return self._max_depth

    @property
    def current_depth(self) -> int:
        """返回当前运行器所处的委派深度（主 Agent 为 0）。"""
        return self._current_depth

    def _build_tools(
        self,
        profile: SubagentProfile,
        sub_todo_store: TodoStore | None,
    ) -> list[Tool]:
        """按档位白名单构造隔离工具集，并强制剥离嵌套 `run_subagent`。"""
        output_limit = (
            self._max_tool_output_chars if self._max_tool_output_chars is not None else 12_000
        )
        candidates: list[Tool] = [
            BashTool(
                cwd=self._workspace,
                max_output_chars=output_limit,
                environment_manager=self._environment_manager,
                environment_name=self._environment_name,
            ),
            ReadFileTool(workspace=self._workspace, max_output_chars=output_limit),
            ListDirTool(workspace=self._workspace, max_output_chars=output_limit),
            SearchFilesTool(workspace=self._workspace, max_output_chars=output_limit),
            WriteFileTool(workspace=self._workspace),
            EditFileTool(workspace=self._workspace),
        ]
        if sub_todo_store is not None:
            candidates.append(TodoWriteTool(store=sub_todo_store))
        if self._skill_loader is not None:
            candidates.append(LoadSkillTool(loader=self._skill_loader))
        if self._memory_manager is not None:
            if profile.read_only_memory:
                candidates.extend(
                    [
                        MemorySearchTool(manager=self._memory_manager),
                        MemoryReadTool(manager=self._memory_manager),
                        MemoryReadExtensionTool(manager=self._memory_manager),
                    ]
                )
            else:
                candidates.extend(create_memory_tools(self._memory_manager))
        # 剥离外部注入的 run_subagent，防止未受深度约束的实例绕过 max_depth
        filtered_extra_tools = tuple(
            tool for tool in self._extra_tools if tool.schema.name != "run_subagent"
        )
        candidates.extend(filtered_extra_tools)

        allow_nested = (
            self._current_depth + 1 < self._max_depth
            and profile.allowed_tools is not None
            and "run_subagent" in profile.allowed_tools
        )
        if allow_nested:
            child_runner = SubagentRunner(
                model=self._model,
                workspace=self._workspace,
                profiles=self._profiles,
                pre_tool_hooks=self._pre_tool_hooks,
                post_tool_hooks=self._post_tool_hooks,
                skill_loader=self._skill_loader,
                memory_manager=self._memory_manager,
                transcript_dir=self._transcript_dir,
                compaction_config=self._compaction_config,
                extra_tools=filtered_extra_tools,
                max_depth=self._max_depth,
                current_depth=self._current_depth + 1,
                event_handler=self._event_handler,
                environment_manager=self._environment_manager,
                environment_name=self._environment_name,
                max_tool_output_chars=self._max_tool_output_chars,
            )
            candidates.append(RunSubagentTool(runner=child_runner))

        selected: list[Tool] = []
        seen_names: set[str] = set()
        for tool in candidates:
            name = tool.schema.name
            if name == "run_subagent" and not allow_nested:
                continue
            if profile.allowed_tools is not None and name not in profile.allowed_tools:
                continue
            if name in seen_names:
                continue
            seen_names.add(name)
            selected.append(tool)
        return selected

    def _write_transcript(
        self,
        *,
        subagent_id: str,
        profile: str,
        task: str,
        context: str | None,
        stop_reason: StopReason,
        steps: int,
        tool_call_count: int,
        elapsed_seconds: float,
        usage: TokenUsage | None,
        content: str,
        messages: Sequence[Message],
    ) -> Path | None:
        """若配置了 transcript_dir，则惰性建目录并保存子 Agent 完整运行轨迹 JSON；磁盘异常时降级返回 None。"""
        if self._transcript_dir is None:
            return None
        payload: dict[str, Any] = {
            "subagent_id": subagent_id,
            "profile": profile,
            "task": task,
            "context": context,
            "stop_reason": stop_reason,
            "steps": steps,
            "tool_call_count": tool_call_count,
            "elapsed_seconds": elapsed_seconds,
            "usage": _usage_to_dict(usage),
            "content": content,
            "messages": [dict(m) for m in messages],
        }
        try:
            self._transcript_dir.mkdir(parents=True, exist_ok=True)
            path = self._transcript_dir / f"{subagent_id}.json"
            path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            return path.resolve()
        except OSError:
            return None

    def run(
        self,
        task: str,
        *,
        profile: str = "research",
        context: str | None = None,
        max_steps: int | None = None,
    ) -> SubagentResult:
        """同步执行单个隔离的子 Agent 任务并返回结构化结果。"""
        if self._current_depth >= self._max_depth:
            raise ValueError(
                f"Subagent recursion depth limit reached "
                f"(current_depth={self._current_depth}, max_depth={self._max_depth})."
            )
        cleaned_task = task.strip()
        if not cleaned_task:
            raise ValueError("Subagent task must be non-empty.")

        selected = self._profiles.get(profile)
        if selected is None:
            available = ", ".join(self._profiles)
            raise ValueError(f"Unknown subagent profile '{profile}'. Available: {available}.")

        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive")
        effective_max_steps = max_steps if max_steps is not None else selected.max_steps

        sub_todo_store = TodoStore() if selected.enable_todo else None
        stop_hooks: list[StopHook] = (
            [TodoStopHook(sub_todo_store)] if sub_todo_store is not None else []
        )
        sub_hooks = HookRegistry(
            pre_tool=self._pre_tool_hooks,
            post_tool=self._post_tool_hooks,
            stop=stop_hooks,
        )
        sub_tools = self._build_tools(selected, sub_todo_store)
        sub_handler = ToolHandler(tools=sub_tools, hooks=sub_hooks)

        compactor: ContextCompactor | None = None
        if self._compaction_config is not None:
            compactor = ContextCompactor(self._compaction_config)
        elif self._transcript_dir is not None:
            compactor = ContextCompactor(CompactionConfig(transcript_dir=self._transcript_dir))

        # 延迟导入避免与 tools/__init__.py -> tools.handler <- agent.py 形成循环依赖
        from basalt_harness.agent import BasaltAgent

        active_model = selected.model if selected.model is not None else self._model
        sub_agent = BasaltAgent(
            model=active_model,
            tool_handler=sub_handler,
            skill_loader=self._skill_loader,
            memory_manager=self._memory_manager,
            compactor=compactor,
            system_prompt=selected.system_prompt,
            max_steps=effective_max_steps,
            event_handler=self._event_handler,
        )

        prompt = _build_subagent_prompt(cleaned_task, context)
        agent_result = sub_agent.run(prompt)
        final_content = agent_result.content
        final_usage = agent_result.usage
        final_elapsed = agent_result.elapsed_seconds
        final_messages: list[Message] = [dict(m) for m in agent_result.messages]

        # 触发 max_steps 且无正文或最后一步仍发起工具调用（含过程旁白）时，补一次无工具收尾总结
        if agent_result.stop_reason == "max_steps" and (
            not final_content.strip() or _last_assistant_had_tool_calls(final_messages)
        ):
            wrapup_content, wrapup_usage, wrapup_elapsed, synthesized = (
                self._synthesize_max_steps_summary(
                    model=active_model,
                    messages=sub_agent.context_manager.build_messages(),
                    raw_messages=final_messages,
                )
            )
            final_elapsed += wrapup_elapsed
            if wrapup_usage is not None:
                final_usage = wrapup_usage if final_usage is None else final_usage.add(wrapup_usage)
            if wrapup_content:
                final_content = wrapup_content
                if synthesized:
                    final_messages.append({"role": "user", "content": _MAX_STEPS_WRAPUP_PROMPT})
                    final_messages.append({"role": "assistant", "content": wrapup_content})

        subagent_id = _make_subagent_id(selected.name)
        transcript_path = self._write_transcript(
            subagent_id=subagent_id,
            profile=selected.name,
            task=cleaned_task,
            context=context,
            stop_reason=agent_result.stop_reason,
            steps=agent_result.steps,
            tool_call_count=agent_result.tool_call_count,
            elapsed_seconds=final_elapsed,
            usage=final_usage,
            content=final_content,
            messages=final_messages,
        )

        return SubagentResult(
            subagent_id=subagent_id,
            profile=selected.name,
            task=cleaned_task,
            content=final_content,
            stop_reason=agent_result.stop_reason,
            steps=agent_result.steps,
            tool_call_count=agent_result.tool_call_count,
            elapsed_seconds=final_elapsed,
            usage=final_usage,
            transcript_path=transcript_path,
            messages=tuple(final_messages),
        )

    @staticmethod
    def _synthesize_max_steps_summary(
        *,
        model: Model,
        messages: Sequence[Message],
        raw_messages: Sequence[Message],
    ) -> tuple[str, TokenUsage | None, float, bool]:
        """当子 Agent 触达 max_steps 时尝试无工具收尾摘要，失败则回退最近助手文本。"""
        wrapup_messages = [
            *(dict(m) for m in messages),
            {"role": "user", "content": _MAX_STEPS_WRAPUP_PROMPT},
        ]
        started = time.perf_counter()
        try:
            response = model.generate(wrapup_messages, tools=())
        except Exception:
            elapsed = time.perf_counter() - started
            return _last_non_empty_assistant_text(raw_messages), None, elapsed, False

        elapsed = (
            response.elapsed_seconds
            if response.elapsed_seconds is not None
            else (time.perf_counter() - started)
        )
        summary = (response.content or "").strip()
        if summary:
            return summary, response.usage, elapsed, True
        return _last_non_empty_assistant_text(raw_messages), response.usage, elapsed, False


def _build_run_subagent_schema(runner: SubagentRunner) -> ToolSchema:
    """根据已注册档位动态生成 `run_subagent` 工具 Schema。"""
    profile_descriptions = "; ".join(f"{p.name}: {p.description}" for p in runner.profiles.values())
    default_profile = "research" if "research" in runner.profiles else runner.profile_names[0]
    return ToolSchema(
        name="run_subagent",
        description=(
            "Delegate a focused subtask to an isolated subagent with its own fresh context "
            "and todo list. Use `research` for broad or unfamiliar read-only exploration; "
            "reuse its factual report instead of re-reading every file it already checked. "
            "Only the final result is returned to the main loop; full trace "
            "is archived when configured. "
            f"Profiles ({profile_descriptions})."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear, self-contained instruction for the subagent to complete.",
                },
                "profile": {
                    "type": "string",
                    "enum": list(runner.profile_names),
                    "description": f"Subagent profile to run (default '{default_profile}').",
                },
                "context": {
                    "type": "string",
                    "description": (
                        "Optional concise background and already-known findings passed to the "
                        "subagent (it does not see the main conversation)."
                    ),
                },
                "max_steps": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "Optional step limit override for this subagent run.",
                },
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    )


@dataclass(slots=True)
class RunSubagentTool:
    """向主循环暴露同步 Subagent 委派能力的工具封装。"""

    runner: SubagentRunner
    max_output_chars: int = 8_000
    _schema: ToolSchema = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.max_output_chars <= 0:
            raise ValueError("max_output_chars must be positive")
        self._schema = _build_run_subagent_schema(self.runner)

    @property
    def schema(self) -> ToolSchema:
        """返回 run_subagent 工具 Schema。"""
        return self._schema

    def execute(self, arguments: dict[str, Any]) -> str:
        """校验参数、同步执行子 Agent，并返回紧凑状态头与截断后的最终正文。"""
        raw_task = arguments.get("task")
        if not isinstance(raw_task, str) or not raw_task.strip():
            return "Error: 'task' must be a non-empty string."

        default_profile = (
            "research" if "research" in self.runner.profiles else self.runner.profile_names[0]
        )
        raw_profile = arguments.get("profile", default_profile)
        if not isinstance(raw_profile, str) or not raw_profile.strip():
            return "Error: 'profile' must be a non-empty string."
        profile_name = raw_profile.strip()

        raw_context = arguments.get("context")
        if raw_context is not None and not isinstance(raw_context, str):
            return "Error: 'context' must be a string."

        raw_max_steps = arguments.get("max_steps")
        max_steps: int | None = None
        if raw_max_steps is not None:
            if (
                isinstance(raw_max_steps, bool)
                or not isinstance(raw_max_steps, int)
                or not (1 <= raw_max_steps <= 50)
            ):
                return "Error: 'max_steps' must be an integer between 1 and 50."
            max_steps = raw_max_steps

        try:
            result = self.runner.run(
                raw_task,
                profile=profile_name,
                context=raw_context,
                max_steps=max_steps,
            )
        except (ValueError, ModelError) as exc:
            return f"Error: {exc}"

        meta_parts = [
            f"subagent: {result.profile}",
            f"status={result.stop_reason}",
            f"steps={result.steps}",
            f"tool_calls={result.tool_call_count}",
        ]
        if result.transcript_path is not None:
            meta_parts.append(f"transcript={result.transcript_path}")
        header = f"[{' | '.join(meta_parts)}]"

        body = result.content.strip() or "(subagent returned empty response)"
        if result.stop_reason == "max_steps":
            body = f"(reached max_steps={max_steps or self.runner.profiles[result.profile].max_steps}; partial result below)\n{body}"

        return f"{header}\n\n{_truncate(body, self.max_output_chars)}"
