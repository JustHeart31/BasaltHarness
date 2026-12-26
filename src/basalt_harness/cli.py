"""BasaltHarness 命令行入口。"""

import argparse
import contextlib
import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from basalt_harness.agent import DEFAULT_MAX_STEPS, DEFAULT_SYSTEM_PROMPT, BasaltAgent
from basalt_harness.compaction import CompactionConfig, ContextCompactor
from basalt_harness.context import ContextManager
from basalt_harness.display import ColorMode, DisplayConfig, TerminalDisplay
from basalt_harness.hooks import (
    HookRegistry,
    OutputFormatPostToolHook,
    PermissionPreToolHook,
)
from basalt_harness.memory.manager import MemoryManager, resolve_memory_slash_command
from basalt_harness.memory.store import MarkdownMemoryStore
from basalt_harness.models.openai_compat import ModelError, OpenAICompatModel
from basalt_harness.sandbox import (
    DockerEnvironment,
    DockerSandboxConfig,
    EnvironmentConfig,
    EnvironmentManager,
    LocalEnvironment,
    RuncEnvironment,
    RuncSandboxConfig,
    SessionLocalEnvironment,
)
from basalt_harness.skills import SkillLoader, resolve_skill_slash_command
from basalt_harness.subagent import SubagentRunner
from basalt_harness.todo import TodoStopHook, TodoStore
from basalt_harness.tools import create_default_tool_handler
from basalt_harness.types import TokenUsage
from basalt_harness.workspace import Workspace, WorkspaceError


def _model_environment() -> dict[str, str]:
    """优先使用用户配置，仅在未配置时读取当前目录的 .env，不向工具进程注入密钥。"""
    env = os.environ.copy()
    path = Path.home() / ".config" / "basalt-harness" / ".env"
    if not path.is_file():
        path = Path(".env")
    if not path.is_file():
        return env
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key:
            env.setdefault(key, value)
    return env


def _parse_color_mode(raw: str) -> ColorMode:
    """将命令行颜色参数窄化为合法的 ColorMode。"""
    if raw == "always":
        return "always"
    if raw == "never":
        return "never"
    return "auto"


def _sync_memory_pinned_constraints(
    context_manager: ContextManager,
    memory_manager: MemoryManager,
) -> None:
    """将 MemoryManager 的置顶记忆同步到 ContextManager（补齐新置顶、移除已删除/取消置顶）。"""
    desired = memory_manager.pinned_constraints()
    desired_set = set(desired)
    for existing in context_manager.pinned_constraints:
        if existing.startswith("[memory:") and existing not in desired_set:
            context_manager.unpin_constraint(existing)
    for constraint in desired:
        context_manager.pin_constraint(constraint)


def main(argv: Sequence[str] | None = None) -> int:
    """加载环境配置并启动配置好默认工具集、Hook 与终端展示器的 BasaltAgent。"""
    parser = argparse.ArgumentParser(description="启动 BasaltHarness 交互会话或执行单次任务。")
    parser.add_argument("prompt", nargs="?", help="单次运行的任务指令；留空则进入交互对话模式。")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help="单次运行允许的最大模型轮数。",
    )
    parser.add_argument(
        "--cwd",
        type=Path,
        default=None,
        help="工具执行与文件访问的工作区目录。",
    )
    parser.add_argument(
        "--skills-dir",
        action="append",
        type=Path,
        default=None,
        help="技能目录（可重复指定）；未指定时自动探测工作区下的 skills/ 目录。",
    )
    parser.add_argument(
        "--memory-dir",
        type=Path,
        default=None,
        help="覆盖工作区长期记忆目录（默认 <workspace>/.basalt/memory）。",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="禁用本次会话的跨会话长期记忆。",
    )
    parser.add_argument(
        "--no-subagent",
        action="store_true",
        help="禁用同步 Subagent 委派工具（run_subagent）。",
    )
    parser.add_argument(
        "--env",
        choices=("session", "local", "docker", "runc"),
        default="session",
        help=(
            "主 Agent 的 Shell 执行模式：session 为有状态持久终端（默认），"
            "local 为无状态子进程，docker 为 Docker 容器沙箱，runc 为 OCI/runc 沙箱。"
        ),
    )
    parser.add_argument(
        "--docker-image",
        default="python:3.12-slim",
        help="使用 --env docker 时的容器镜像（默认 python:3.12-slim）。",
    )
    parser.add_argument(
        "--docker-runtime",
        default=None,
        help="使用 --env docker 时指定的 OCI Runtime（例如 runsc 启用 gVisor 强隔离）。",
    )
    parser.add_argument(
        "--runc-rootfs",
        type=Path,
        default=None,
        help="使用 --env runc 时指定的 OCI 容器 rootfs 目录路径。",
    )
    parser.add_argument(
        "--runc-rootful",
        action="store_true",
        help="使用 --env runc 时切换为 rootful 模式并默认启用 cgroups（默认 rootless）。",
    )
    parser.add_argument(
        "--allow-network",
        action="store_true",
        help="容器沙箱模式允许访问网络（默认禁网 --network=none）。",
    )
    parser.add_argument(
        "--read-only-workspace",
        action="store_true",
        help="以只读模式挂载工作区进入容器沙箱。",
    )
    parser.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="终端 ANSI 彩色输出策略（默认 auto，自动检测 TTY 与 NO_COLOR）。",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="完整展开工具输出与推理详情。",
    )
    parser.add_argument(
        "--show-thinking",
        action="store_true",
        help="展开模型返回的推理思考内容（reasoning）。",
    )
    parser.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="安静模式：隐藏过程动画与元信息，仅输出最终回复正文。",
    )
    args = parser.parse_args(argv)

    display_config = DisplayConfig(
        color_mode=_parse_color_mode(str(args.color)),
        verbose=bool(args.verbose),
        show_thinking=bool(args.show_thinking),
        quiet=bool(args.quiet),
    )
    display = TerminalDisplay(display_config, stream=sys.stdout)

    if args.max_steps <= 0:
        display.render_error("--max-steps must be a positive integer.")
        return 1

    try:
        workspace = (args.cwd or Path.cwd()).expanduser().resolve()
    except OSError as exc:
        display.render_error(f"Invalid --cwd path: {exc}")
        return 1
    if args.cwd is not None:
        if not workspace.exists():
            display.render_error(f"--cwd directory does not exist: {workspace}")
            return 1
        if not workspace.is_dir():
            display.render_error(f"--cwd path is not a directory: {workspace}")
            return 1

    runc_rootfs: Path | None = None
    if args.runc_rootfs is not None:
        try:
            runc_rootfs = args.runc_rootfs.expanduser().resolve()
        except OSError as exc:
            display.render_error(f"Invalid --runc-rootfs path: {exc}")
            return 1
    if args.env == "runc":
        if runc_rootfs is None:
            display.render_error("--runc-rootfs is required when --env runc is selected.")
            return 1
        if not runc_rootfs.exists():
            display.render_error(f"--runc-rootfs directory does not exist: {runc_rootfs}")
            return 1
        if not runc_rootfs.is_dir():
            display.render_error(f"--runc-rootfs path is not a directory: {runc_rootfs}")
            return 1

    try:
        model = OpenAICompatModel.from_env(_model_environment())
    except (ModelError, ValueError, OSError) as exc:
        display.render_error(str(exc))
        return 1

    todo_store = TodoStore()

    try:
        skill_dirs = args.skills_dir if args.skills_dir is not None else [workspace / "skills"]
        candidate_loader = SkillLoader(directories=skill_dirs)
        active_skill_loader = (
            candidate_loader
            if (args.skills_dir is not None or candidate_loader.list_skills())
            else None
        )

        memory_manager: MemoryManager | None = None
        if not args.no_memory:
            user_memory_dir = Path.home() / ".config" / "basalt-harness" / "memory"
            workspace_memory_dir = (
                args.memory_dir.expanduser().resolve()
                if args.memory_dir is not None
                else workspace / ".basalt" / "memory"
            )
            memory_store = MarkdownMemoryStore(
                user_dir=user_memory_dir,
                workspace_dir=workspace_memory_dir,
            )
            memory_manager = MemoryManager(store=memory_store)

        compaction_config = CompactionConfig(transcript_dir=workspace / ".transcripts")
        # 启用 ContextCompactor 时放宽工具与 PostToolHook 硬截断上限，
        # 让超大单条输出流向 Step 1 (tool_result_budget) 无损落盘至 .transcripts/
        compactor_tool_ceiling = max(12_000, compaction_config.tool_result_max_chars * 4)

        hooks = HookRegistry(
            pre_tool=[PermissionPreToolHook()],
            post_tool=[OutputFormatPostToolHook(max_chars=compactor_tool_ceiling)],
            stop=[TodoStopHook(todo_store)],
        )
        docker_sandbox_config = DockerSandboxConfig(
            image=str(args.docker_image),
            runtime=str(args.docker_runtime) if args.docker_runtime else None,
        )
        runc_sandbox_config = RuncSandboxConfig(
            rootfs=runc_rootfs,
            rootless=not bool(args.runc_rootful),
        )
        environment_manager = EnvironmentManager(
            base_config=EnvironmentConfig(
                workspace=workspace,
                allow_network=bool(args.allow_network),
                read_only_workspace=bool(args.read_only_workspace),
            )
        )
        environment_manager.register_factory(
            "session",
            SessionLocalEnvironment,
            default=(args.env == "session"),
        )
        environment_manager.register_factory(
            "local",
            LocalEnvironment,
            default=(args.env == "local"),
        )
        environment_manager.register_factory(
            "docker",
            lambda: DockerEnvironment(docker_sandbox_config),
            default=(args.env == "docker"),
        )
        environment_manager.register_factory(
            "runc",
            lambda: RuncEnvironment(runc_sandbox_config),
            default=(args.env == "runc"),
        )
    except (WorkspaceError, ValueError, OSError) as exc:
        display.render_error(str(exc))
        return 1

    with environment_manager:
        try:
            # 容器沙箱模式下子 Agent 同样保持在同一沙箱内；session 模式下子 Agent 走无状态 local 避免污染主终端
            subagent_env_name = str(args.env) if args.env in {"docker", "runc"} else "local"
            subagent_runner: SubagentRunner | None = None
            if not args.no_subagent:
                subagent_runner = SubagentRunner(
                    model=model,
                    workspace=workspace,
                    pre_tool_hooks=hooks.pre_tool_hooks,
                    post_tool_hooks=hooks.post_tool_hooks,
                    skill_loader=active_skill_loader,
                    memory_manager=memory_manager,
                    transcript_dir=workspace / ".transcripts",
                    compaction_config=compaction_config,
                    environment_manager=environment_manager,
                    environment_name=subagent_env_name,
                    max_tool_output_chars=compactor_tool_ceiling,
                )
            tool_handler = create_default_tool_handler(
                workspace=workspace,
                hooks=hooks,
                todo_store=todo_store,
                skill_loader=active_skill_loader,
                memory_manager=memory_manager,
                subagent_runner=subagent_runner,
                environment_manager=environment_manager,
                max_tool_output_chars=compactor_tool_ceiling,
            )
            compactor = ContextCompactor(compaction_config)
            if args.env == "session":
                env_note = (
                    "\nThe bash tool runs in a persistent shell session: working directory (cd) "
                    "and exported environment variables persist across calls."
                )
            elif args.env == "docker":
                env_note = (
                    f"\nThe bash tool runs inside an isolated Docker container "
                    f"(image={docker_sandbox_config.image}, workdir={docker_sandbox_config.container_workdir})."
                )
            elif args.env == "runc":
                env_note = (
                    f"\nThe bash tool runs inside an isolated OCI/runc container "
                    f"(rootfs={runc_rootfs}, workdir={runc_sandbox_config.container_workdir}, "
                    f"rootless={runc_sandbox_config.rootless})."
                )
            else:
                env_note = ""
            agent = BasaltAgent(
                model=model,
                system_prompt=(
                    DEFAULT_SYSTEM_PROMPT
                    + "\nBash and file tools share the workspace root. Use relative paths from there."
                    + env_note
                ),
                tool_handler=tool_handler,
                skill_loader=active_skill_loader,
                memory_manager=memory_manager,
                event_handler=display,
                compactor=compactor,
                max_steps=args.max_steps,
            )
        except (WorkspaceError, ValueError, OSError) as exc:
            display.render_error(str(exc))
            return 1

        if args.prompt:
            memory_resolution = resolve_memory_slash_command(args.prompt, memory_manager)
            if memory_resolution.action == "local_reply":
                if memory_resolution.is_error:
                    display.render_error(memory_resolution.text)
                else:
                    display.render_info(memory_resolution.text)
                return 1 if memory_resolution.is_error else 0

            resolution = resolve_skill_slash_command(args.prompt, active_skill_loader)
            if resolution.action == "local_reply":
                if resolution.is_error:
                    display.render_error(resolution.text)
                else:
                    display.render_info(resolution.text)
                return 1 if resolution.is_error else 0
            if resolution.action == "run_prompt" and resolution.skill_id is not None:
                display.render_skill_badge(resolution.skill_id)
            try:
                result = agent.run(resolution.text)
            except ModelError as exc:
                display.stop_spinner()
                display.render_error(str(exc))
                return 1
            except KeyboardInterrupt:
                display.stop_spinner()
                display.render_warning("Interrupted.")
                return 1
            finally:
                display.stop_spinner()
            return 0 if result.stop_reason == "completed" else 1

        try:
            workspace_state = Workspace(workspace, mode="direct")
            skill_count = (
                len(active_skill_loader.list_skills()) if active_skill_loader is not None else 0
            )
            memory_count = len(memory_manager.list_metas()) if memory_manager is not None else 0
        except (WorkspaceError, ValueError, OSError) as exc:
            display.render_error(str(exc))
            return 1

        with contextlib.suppress(ImportError):
            importlib.import_module("readline")

        display.render_banner(
            model_name=model.model,
            workspace=workspace,
            skill_count=skill_count,
            tool_count=len(tool_handler.names),
            memory_count=memory_count,
        )

        turns = 0
        total_steps = 0
        total_tool_calls = 0
        total_elapsed = 0.0
        total_thinking = 0.0
        total_usage: TokenUsage | None = None

        while True:
            try:
                user_input = input(display.format_prompt()).strip()
            except (EOFError, KeyboardInterrupt):
                display.render_info("")
                break
            if not user_input:
                continue

            lowered = user_input.lower()
            if lowered in {"exit", "quit"}:
                break
            if lowered == "/help":
                display.render_help()
                continue
            if lowered == "/status":
                display.render_status(
                    model_name=model.model,
                    workspace=workspace,
                    turns=turns,
                    total_steps=total_steps,
                    total_tool_calls=total_tool_calls,
                    total_elapsed=total_elapsed,
                    total_thinking=total_thinking,
                    total_usage=total_usage,
                    todo_summary=todo_store.format_summary(),
                )
                continue
            if lowered == "/verbose":
                display_config.verbose = not display_config.verbose
                display.render_info(f"verbose: {'on' if display_config.verbose else 'off'}")
                continue
            if lowered == "/thinking":
                display_config.show_thinking = not display_config.show_thinking
                display.render_info(
                    f"show_thinking: {'on' if display_config.show_thinking else 'off'}"
                )
                continue
            if lowered == "/clear":
                display.clear_screen()
                continue
            if lowered == "/diff":
                try:
                    display.render_info(workspace_state.diff().format_summary(include_diff=True))
                except WorkspaceError as exc:
                    display.render_error(str(exc))
                continue
            if lowered == "/snapshot" or lowered.startswith("/snapshot "):
                label = user_input[len("/snapshot") :].strip()
                try:
                    snap = workspace_state.snapshot(label)
                except WorkspaceError as exc:
                    display.render_error(str(exc))
                    continue
                display.render_info(
                    f"Created snapshot '{snap.snapshot_id}' ({snap.label}, {snap.file_count} files)."
                )
                continue
            if lowered == "/rollback" or lowered.startswith("/rollback "):
                snap_id = user_input[len("/rollback") :].strip() or None
                try:
                    undone = workspace_state.rollback(snap_id)
                except WorkspaceError as exc:
                    display.render_error(str(exc))
                else:
                    if not undone.has_changes:
                        display.render_info(
                            f"Already matches snapshot '{undone.base_snapshot_id}'."
                        )
                    else:
                        display.render_info(
                            f"Rolled back to '{undone.base_snapshot_id}':\n"
                            f"{undone.format_summary()}"
                        )
                continue

            memory_resolution = resolve_memory_slash_command(user_input, memory_manager)
            if memory_resolution.action == "local_reply":
                if memory_resolution.is_error:
                    display.render_error(memory_resolution.text)
                else:
                    if memory_manager is not None:
                        _sync_memory_pinned_constraints(agent.context_manager, memory_manager)
                    display.render_info(memory_resolution.text)
                continue

            resolution = resolve_skill_slash_command(user_input, active_skill_loader)
            if resolution.action == "local_reply":
                if resolution.is_error:
                    display.render_error(resolution.text)
                else:
                    display.render_info(resolution.text)
                continue
            if resolution.action == "run_prompt" and resolution.skill_id is not None:
                display.render_skill_badge(resolution.skill_id)

            try:
                result = agent.run(resolution.text)
            except ModelError as exc:
                display.stop_spinner()
                display.render_error(str(exc))
                continue
            except KeyboardInterrupt:
                display.stop_spinner()
                display.render_warning("Interrupted.")
                continue
            finally:
                display.stop_spinner()

            turns += 1
            total_steps += result.steps
            total_tool_calls += result.tool_call_count
            total_elapsed += result.elapsed_seconds
            total_thinking += result.thinking_seconds
            if result.usage is not None:
                total_usage = result.usage if total_usage is None else total_usage.add(result.usage)

        return 0
