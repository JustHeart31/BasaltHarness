"""统一执行环境管理器：多环境注册、按需启动、依赖注入、统一执行与资源回收。"""

import contextlib
import time
from dataclasses import dataclass, replace
from types import TracebackType

from basalt_harness.sandbox.base import (
    EnvironmentConfig,
    EnvironmentFactory,
    ExecutionEnvironment,
    ExecutionRequest,
    ExecutionResult,
    SandboxEnvironmentError,
    merge_environment_config,
)


@dataclass(slots=True)
class _EnvironmentEntry:
    """内部注册项：记录工厂/实例、专属配置及当前已生效配置。"""

    name: str
    factory: EnvironmentFactory | None
    instance: ExecutionEnvironment | None
    config: EnvironmentConfig | None
    effective_config: EnvironmentConfig | None = None


class EnvironmentManager:
    """统一管理多个执行环境（local / worktree / docker / ssh 等）的生命周期与调用入口。"""

    def __init__(self, *, base_config: EnvironmentConfig | None = None) -> None:
        self._base_config = base_config if base_config is not None else EnvironmentConfig()
        self._entries: dict[str, _EnvironmentEntry] = {}
        self._default_name: str | None = None

    @property
    def base_config(self) -> EnvironmentConfig:
        """返回管理器级默认依赖配置。"""
        return self._base_config

    @property
    def names(self) -> tuple[str, ...]:
        """返回全部已注册环境名称元组。"""
        return tuple(self._entries)

    @property
    def active_names(self) -> tuple[str, ...]:
        """返回当前已处于启动状态的环境名称元组。"""
        return tuple(
            name
            for name, entry in self._entries.items()
            if entry.instance is not None and entry.instance.is_started
        )

    @property
    def default_name(self) -> str | None:
        """返回当前默认环境名称；尚未注册环境时为 None。"""
        return self._default_name

    def is_stateful(self, env_name: str | None = None) -> bool:
        """无副作用探测目标环境（未指定时取默认环境）是否为有状态持久会话。"""
        target = self._default_name if env_name is None else env_name
        if target is None:
            return False
        entry = self._entries.get(target)
        if entry is None:
            return False
        if entry.instance is not None:
            return bool(getattr(entry.instance, "is_stateful", False))
        if entry.factory is not None:
            return bool(getattr(entry.factory, "is_stateful", False))
        return False

    def _validate_new_name(self, name: str) -> str:
        cleaned = name.strip()
        if not cleaned:
            raise ValueError("Environment name must be non-empty.")
        if cleaned in self._entries:
            raise ValueError(f"Environment '{cleaned}' is already registered.")
        return cleaned

    def register_factory(
        self,
        name: str,
        factory: EnvironmentFactory,
        *,
        config: EnvironmentConfig | None = None,
        default: bool = False,
    ) -> None:
        """注册一个按需实例化的环境工厂及专属依赖配置。"""
        cleaned = self._validate_new_name(name)
        self._entries[cleaned] = _EnvironmentEntry(
            name=cleaned,
            factory=factory,
            instance=None,
            config=config,
        )
        if default or self._default_name is None:
            self._default_name = cleaned

    def register_instance(
        self,
        environment: ExecutionEnvironment,
        *,
        name: str | None = None,
        config: EnvironmentConfig | None = None,
        default: bool = False,
    ) -> None:
        """直接纳管一个外部创建的执行环境实例。"""
        target_name = environment.name if name is None else name
        cleaned = self._validate_new_name(target_name)
        self._entries[cleaned] = _EnvironmentEntry(
            name=cleaned,
            factory=None,
            instance=environment,
            config=config,
        )
        if default or self._default_name is None:
            self._default_name = cleaned

    def set_default(self, name: str) -> None:
        """切换默认执行环境名称。"""
        if name not in self._entries:
            available = ", ".join(self._entries) or "(none)"
            raise SandboxEnvironmentError(
                f"Unknown environment '{name}'. Registered environments: {available}."
            )
        self._default_name = name

    def unregister(self, name: str) -> bool:
        """关闭并移除指定环境注册；不存在时返回 False。"""
        entry = self._entries.get(name)
        if entry is None:
            return False
        if entry.instance is not None and entry.instance.is_started:
            entry.instance.close()
        del self._entries[name]
        if self._default_name == name:
            self._default_name = next(iter(self._entries), None)
        return True

    def _resolve_entry(self, name: str | None) -> _EnvironmentEntry:
        target = name if name is not None else self._default_name
        if target is None:
            raise SandboxEnvironmentError("No default execution environment is registered.")
        entry = self._entries.get(target)
        if entry is None:
            available = ", ".join(self._entries) or "(none)"
            raise SandboxEnvironmentError(
                f"Unknown environment '{target}'. Registered environments: {available}."
            )
        return entry

    def _compute_effective_config(
        self,
        entry: _EnvironmentEntry,
        override: EnvironmentConfig | None = None,
    ) -> EnvironmentConfig:
        merged = merge_environment_config(self._base_config, entry.config)
        return merge_environment_config(merged, override)

    def acquire(
        self,
        name: str | None = None,
        *,
        config: EnvironmentConfig | None = None,
    ) -> ExecutionEnvironment:
        """按需创建并启动目标环境，注入合并后的依赖配置并执行 setup_commands。"""
        entry = self._resolve_entry(name)
        if entry.instance is None:
            if entry.factory is None:
                raise SandboxEnvironmentError(
                    f"Environment '{entry.name}' has no factory or active instance."
                )
            entry.instance = entry.factory()

        env = entry.instance
        effective_config = self._compute_effective_config(entry, config)

        if not env.is_started:
            try:
                env.start(effective_config)
                if not getattr(env, "handles_setup_commands", False):
                    for setup_cmd in effective_config.setup_commands:
                        setup_request = ExecutionRequest(
                            command=setup_cmd,
                            env=effective_config.env,
                            timeout=effective_config.default_timeout,
                        )
                        setup_result = env.execute(setup_request)
                        if not setup_result.ok:
                            details = setup_result.format_output(max_output_chars=1_000)
                            raise SandboxEnvironmentError(
                                f"Setup command failed in environment '{entry.name}': "
                                f"{setup_cmd}\n{details}"
                            )
            except SandboxEnvironmentError:
                with contextlib.suppress(Exception):
                    env.close()
                entry.effective_config = None
                if entry.factory is not None:
                    entry.instance = None
                raise
            except Exception as exc:
                with contextlib.suppress(Exception):
                    env.close()
                entry.effective_config = None
                if entry.factory is not None:
                    entry.instance = None
                raise SandboxEnvironmentError(
                    f"Failed to start environment '{entry.name}': {exc}"
                ) from exc
            entry.effective_config = effective_config
        elif entry.effective_config is None:
            entry.effective_config = effective_config

        return env

    def execute(
        self,
        request: ExecutionRequest | str,
        *,
        env_name: str | None = None,
        config: EnvironmentConfig | None = None,
    ) -> ExecutionResult:
        """在指定或默认环境中统一执行命令、注入运行依赖并返回归一化 ExecutionResult。"""
        exec_request = ExecutionRequest(command=request) if isinstance(request, str) else request
        entry = self._resolve_entry(env_name)
        env = self.acquire(entry.name, config=config)

        base_effective = (
            entry.effective_config
            if entry.effective_config is not None
            else self._compute_effective_config(entry)
        )
        effective_config = (
            merge_environment_config(base_effective, config)
            if config is not None
            else base_effective
        )

        merged_env = dict(effective_config.env)
        merged_env.update(exec_request.env)
        effective_timeout = (
            exec_request.timeout
            if exec_request.timeout is not None
            else effective_config.default_timeout
        )
        prepared_request = replace(
            exec_request,
            env=merged_env,
            timeout=effective_timeout,
        )

        started_at = time.perf_counter()
        result = env.execute(prepared_request)
        elapsed = time.perf_counter() - started_at

        resolved_env_name = result.environment or entry.name
        resolved_elapsed = result.elapsed_seconds if result.elapsed_seconds > 0 else elapsed
        if resolved_env_name == result.environment and resolved_elapsed == result.elapsed_seconds:
            return result
        return replace(
            result,
            environment=resolved_env_name,
            elapsed_seconds=resolved_elapsed,
        )

    def close(self, name: str) -> None:
        """幂等关闭单个已启动环境；工厂注册项关闭后可再次按需启动。"""
        entry = self._entries.get(name)
        if entry is None:
            return
        env = entry.instance
        entry.effective_config = None
        if entry.factory is not None:
            entry.instance = None
        if env is not None and env.is_started:
            env.close()

    def close_all(self) -> None:
        """遍历关闭全部已启动环境；单个关闭失败不阻塞其余资源清理。"""
        errors: list[str] = []
        for name in list(self._entries):
            try:
                self.close(name)
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if errors:
            raise SandboxEnvironmentError(f"Errors while closing environments: {'; '.join(errors)}")

    def __enter__(self) -> "EnvironmentManager":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close_all()
