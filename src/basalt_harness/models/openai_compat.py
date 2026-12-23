"""零外部依赖的 OpenAI 兼容 Chat Completions 模型适配器。"""

import http.client
import json
import math
import os
import ssl
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib import error, request

from basalt_harness.types import Message, ModelResponse, TokenUsage, ToolCall, ToolSchema


class ModelError(RuntimeError):
    """模型请求失败或响应格式无法解析时抛出的异常。"""


def _reject_json_constant(value: str) -> Any:
    """拒绝非标准 JSON 浮点常量（NaN / Infinity / -Infinity）。"""
    raise ValueError(f"non-standard JSON constant: {value}")


def _extract_int(mapping: dict[str, Any], *keys: str) -> int | None:
    """从字典中按优先级提取非布尔的整数值。"""
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def parse_openai_usage(raw_usage: Any) -> TokenUsage | None:
    """将 OpenAI 兼容接口返回的 usage 字典解析为 TokenUsage。"""
    if not isinstance(raw_usage, dict):
        return None
    prompt = _extract_int(raw_usage, "prompt_tokens", "input_tokens")
    completion = _extract_int(raw_usage, "completion_tokens", "output_tokens")
    total = _extract_int(raw_usage, "total_tokens")
    if prompt is None and completion is None and total is None:
        return None
    prompt_val = prompt or 0
    completion_val = completion or 0
    total_val = total if total is not None else prompt_val + completion_val
    return TokenUsage(
        prompt_tokens=prompt_val,
        completion_tokens=completion_val,
        total_tokens=total_val,
    )


def parse_openai_message(
    raw_message: dict[str, Any],
    *,
    usage: TokenUsage | None = None,
    elapsed_seconds: float | None = None,
) -> ModelResponse:
    """将 OpenAI Chat Completions 返回的 message 字典解析为 ModelResponse。"""
    raw_content = raw_message.get("content")
    content = raw_content if isinstance(raw_content, str) else None

    raw_reasoning = raw_message.get("reasoning_content")
    if not isinstance(raw_reasoning, str) or not raw_reasoning.strip():
        raw_reasoning = raw_message.get("reasoning")
    reasoning_content = (
        raw_reasoning if isinstance(raw_reasoning, str) and raw_reasoning.strip() else None
    )

    raw_calls = raw_message.get("tool_calls") or []
    if not isinstance(raw_calls, list):
        raise ModelError(f"Expected 'tool_calls' list, got {type(raw_calls).__name__}")

    parsed_calls: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            raise ModelError(f"Invalid tool_call entry at index {idx}")
        call_id = str(item.get("id") or f"call_{idx}")
        func = item.get("function") or {}
        if not isinstance(func, dict):
            raise ModelError(f"Invalid function payload in tool_call {call_id}")
        name = str(func.get("name") or "")
        raw_args = func.get("arguments")
        raw_args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args or {})

        parsed_args: dict[str, Any] = {}
        parse_error: str | None = None
        if raw_args_str.strip():
            try:
                loaded = json.loads(raw_args_str, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as exc:
                # 保留格式错误信息交由主循环回传给模型，而不是在此直接崩溃
                parse_error = f"invalid JSON arguments: {exc.msg}"
            except ValueError as exc:
                parse_error = f"invalid JSON arguments: {exc}"
            else:
                if isinstance(loaded, dict):
                    parsed_args = loaded
                else:
                    parse_error = (
                        f"expected JSON object for tool arguments, got {type(loaded).__name__}"
                    )

        parsed_calls.append(
            ToolCall(
                id=call_id,
                name=name,
                arguments=parsed_args,
                raw_arguments=raw_args_str,
                parse_error=parse_error,
            )
        )

    return ModelResponse(
        content=content,
        tool_calls=tuple(parsed_calls),
        reasoning_content=reasoning_content,
        usage=usage,
        elapsed_seconds=elapsed_seconds,
    )


def _resolve_endpoint(base_url: str) -> str:
    """规范化 base_url，自动补全 `/chat/completions` 路径。"""
    cleaned = base_url.rstrip("/")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _is_non_retryable_ssl_error(exc: BaseException) -> bool:
    """判断异常（含 URLError.reason 包装）是否为不可重试的证书校验失败。"""
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    return isinstance(exc, error.URLError) and isinstance(exc.reason, ssl.SSLCertVerificationError)


@dataclass(slots=True)
class OpenAICompatModel:
    """通过 Python 标准库调用任意 OpenAI 兼容 `/chat/completions` 接口。"""

    model: str
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    timeout_seconds: float = 60.0
    max_retries: int = 2
    temperature: float | None = None
    user_agent: str = "basalt-harness/0.1.0"

    def __post_init__(self) -> None:
        if (
            isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be a positive finite number")
        if isinstance(self.max_retries, bool) or self.max_retries < 0:
            raise ValueError("max_retries must be a non-negative integer")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "OpenAICompatModel":
        """从指定的配置快照构造模型客户端，省略时使用进程环境变量。"""
        env = os.environ if environ is None else environ
        api_key = env.get("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ModelError("OPENAI_API_KEY is not set.")

        model = (env.get("BASALT_HARNESS_MODEL") or env.get("OPENAI_MODEL") or "").strip()
        if not model:
            raise ModelError("BASALT_HARNESS_MODEL (or OPENAI_MODEL) is not set.")

        base_url = (
            env.get("OPENAI_BASE_URL") or env.get("OPENAI_API_BASE") or "https://api.openai.com/v1"
        ).strip()
        return cls(model=model, api_key=api_key, base_url=base_url)

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        """发送一次对话补全请求并返回解析后的 ModelResponse。"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
        }
        if tools:
            payload["tools"] = [tool.to_openai_tool() for tool in tools]
        if self.temperature is not None:
            payload["temperature"] = self.temperature

        started = time.perf_counter()
        data = self._post_json(payload)
        elapsed = time.perf_counter() - started
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ModelError(f"Unexpected response without choices: {data}")
        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise ModelError(f"Unexpected choice payload: {first_choice}")
        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise ModelError(f"Unexpected choice message payload: {first_choice}")
        usage = parse_openai_usage(data.get("usage"))
        return parse_openai_message(message, usage=usage, elapsed_seconds=elapsed)

    def _post_json(self, payload: dict[str, Any]) -> dict[str, Any]:
        """发送 POST JSON 请求，对限流与临时网络/服务端异常做指数退避重试。"""
        endpoint = _resolve_endpoint(self.base_url)
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": self.user_agent,
        }

        for attempt in range(self.max_retries + 1):
            try:
                req = request.Request(endpoint, data=body, headers=headers, method="POST")
                with request.urlopen(req, timeout=self.timeout_seconds) as resp:
                    raw_bytes = resp.read()
                raw = raw_bytes.decode("utf-8")
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ModelError(f"Expected JSON object response, got {type(parsed).__name__}")
                return parsed
            except ModelError:
                raise
            except error.HTTPError as exc:
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except OSError:
                    err_body = ""
                # 仅对限流（429）与服务端临时错误（5xx）重试；鉴权/参数错误直接抛出
                retryable = exc.code in {429, 500, 502, 503, 504}
                if not retryable or attempt == self.max_retries:
                    raise ModelError(f"HTTP {exc.code} from {endpoint}: {err_body}") from exc
            except ssl.SSLCertVerificationError as exc:
                raise ModelError(
                    f"SSL certificate verification failed for {endpoint}: {exc}"
                ) from exc
            except error.URLError as exc:
                if _is_non_retryable_ssl_error(exc):
                    raise ModelError(
                        f"SSL certificate verification failed for {endpoint}: {exc.reason}"
                    ) from exc
                if attempt == self.max_retries:
                    raise ModelError(f"Request to {endpoint} failed: {exc.reason}") from exc
            except (http.client.HTTPException, OSError) as exc:
                if attempt == self.max_retries:
                    raise ModelError(f"Request to {endpoint} failed: {exc}") from exc
            except UnicodeDecodeError as exc:
                raise ModelError(f"Response from {endpoint} is not valid UTF-8: {exc}") from exc
            except json.JSONDecodeError as exc:
                raise ModelError(f"Response from {endpoint} is not valid JSON: {exc.msg}") from exc
            except ValueError as exc:
                raise ModelError(f"Invalid request to {endpoint}: {exc}") from exc
            time.sleep(2**attempt)

        raise ModelError(f"Request to {endpoint} failed after retries")
