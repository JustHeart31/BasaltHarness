"""OpenAICompatModel 消息解析与请求组装的离线单元测试。"""

import http.client
import io
import json
import ssl
import time
from typing import Any
from urllib import error, request

import pytest

from basalt_harness.models.openai_compat import (
    ModelError,
    OpenAICompatModel,
    parse_openai_message,
    parse_openai_usage,
)
from basalt_harness.types import TokenUsage, ToolCall, ToolSchema


def test_parse_openai_message_text_only() -> None:
    """无工具调用时应只解析文本内容。"""
    resp = parse_openai_message({"role": "assistant", "content": "hello"})

    assert resp.content == "hello"
    assert resp.tool_calls == ()


def test_parse_openai_message_handles_valid_and_malformed_tool_calls() -> None:
    """合法与畸形 JSON 参数的工具调用均应安全解析，不抛出异常。"""
    resp = parse_openai_message(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_ok",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                },
                {
                    "id": "call_bad",
                    "type": "function",
                    "function": {"name": "bash", "arguments": "{broken"},
                },
            ],
        }
    )

    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].arguments == {"command": "ls"}
    assert resp.tool_calls[0].parse_error is None
    assert resp.tool_calls[1].parse_error is not None
    assert "invalid JSON arguments" in resp.tool_calls[1].parse_error


def test_openai_compat_model_generate_formats_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """generate() 应向规范化后的接口路径发送正确的 JSON 请求体。"""
    captured: dict[str, Any] = {}

    class FakeHTTPResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "FakeHTTPResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: request.Request, timeout: float = 0.0) -> FakeHTTPResponse:
        captured["url"] = req.full_url
        captured["timeout"] = timeout
        captured["user_agent"] = req.get_header("User-agent")
        captured["accept"] = req.get_header("Accept")
        assert isinstance(req.data, bytes)
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "all set",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    model = OpenAICompatModel(
        model="gpt-test",
        api_key="sk-test",
        base_url="https://example.com/v1/",
    )
    schema = ToolSchema(
        name="bash",
        description="run bash",
        parameters={"type": "object", "properties": {"command": {"type": "string"}}},
    )
    resp = model.generate([{"role": "user", "content": "hi"}], tools=[schema])

    assert captured["url"] == "https://example.com/v1/chat/completions"
    assert captured["user_agent"] == "basalt-harness/0.1.0"
    assert captured["accept"] == "application/json"
    assert captured["body"]["model"] == "gpt-test"
    assert captured["body"]["tools"][0]["function"]["name"] == "bash"
    assert resp.content == "all set"
    assert resp.tool_calls == ()


def test_from_env_uses_openai_api_base_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """未设置 OPENAI_BASE_URL 时应自动回退读取 OPENAI_API_BASE。"""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://proxy.example/v1")
    monkeypatch.setenv("BASALT_HARNESS_MODEL", "deepseek-chat")

    model = OpenAICompatModel.from_env()
    assert model.api_key == "sk-env"
    assert model.base_url == "https://proxy.example/v1"
    assert model.model == "deepseek-chat"

    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ModelError, match="OPENAI_API_KEY"):
        OpenAICompatModel.from_env()


def test_parse_openai_message_extracts_reasoning_and_usage() -> None:
    """应兼容 reasoning_content 与 reasoning 回退，并正确解析 TokenUsage。"""
    usage = parse_openai_usage({"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150})
    resp_primary = parse_openai_message(
        {
            "role": "assistant",
            "content": "done",
            "reasoning_content": "step-by-step thinking",
            "reasoning": "ignored fallback",
        },
        usage=usage,
        elapsed_seconds=1.25,
    )
    assert resp_primary.reasoning_content == "step-by-step thinking"
    assert resp_primary.usage == TokenUsage(120, 30, 150)
    assert resp_primary.elapsed_seconds == 1.25

    resp_fallback = parse_openai_message(
        {"role": "assistant", "content": "ok", "reasoning": "fallback thought"}
    )
    assert resp_fallback.reasoning_content == "fallback thought"

    # 忽略空白推理内容与布尔值污染
    resp_blank = parse_openai_message(
        {"role": "assistant", "content": "ok", "reasoning_content": "   "}
    )
    assert resp_blank.reasoning_content is None
    assert parse_openai_usage({"input_tokens": 10, "output_tokens": 5}) == TokenUsage(10, 5, 15)
    assert parse_openai_usage({"prompt_tokens": True}) is None


def test_openai_compat_model_generate_records_usage_and_elapsed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """generate() 应记录调用耗时并解析响应中的 usage 与 reasoning_content。"""

    class FakeHTTPResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> "FakeHTTPResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: request.Request, timeout: float = 0.0) -> FakeHTTPResponse:
        return FakeHTTPResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "final",
                            "reasoning_content": "deep check",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    model = OpenAICompatModel(model="deepseek-reasoner", api_key="sk-test")
    resp = model.generate([{"role": "user", "content": "hi"}])

    assert resp.content == "final"
    assert resp.reasoning_content == "deep check"
    assert resp.usage == TokenUsage(50, 12, 62)
    assert resp.elapsed_seconds is not None
    assert resp.elapsed_seconds >= 0.0


def test_openai_compat_model_retries_remote_disconnected_and_wraps_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """遇到 RemoteDisconnected 等瞬时连接异常时应重试，耗尽后包装为 ModelError。"""
    attempts = 0

    def always_disconnect(req: request.Request, timeout: float = 0.0) -> object:
        nonlocal attempts
        del req, timeout
        attempts += 1
        raise http.client.RemoteDisconnected("Remote end closed connection without response")

    monkeypatch.setattr(request, "urlopen", always_disconnect)
    monkeypatch.setattr(time, "sleep", lambda _sec: None)

    model = OpenAICompatModel(model="test-model", api_key="sk-test", max_retries=2)
    with pytest.raises(ModelError, match="Remote end closed connection"):
        model.generate([{"role": "user", "content": "hi"}])

    assert attempts == 3


def test_parse_openai_message_rejects_non_standard_json_constants() -> None:
    """parse_openai_message 应拒绝 NaN / Infinity / -Infinity 并转为 parse_error。"""
    resp = parse_openai_message(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_nan",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"timeout": NaN}'},
                },
                {
                    "id": "call_inf",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"timeout": Infinity}'},
                },
                {
                    "id": "call_ninf",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"timeout": -Infinity}'},
                },
            ],
        }
    )

    assert len(resp.tool_calls) == 3
    for call, token in zip(resp.tool_calls, ("NaN", "Infinity", "-Infinity"), strict=True):
        assert call.arguments == {}
        assert call.parse_error is not None
        assert "invalid JSON arguments" in call.parse_error
        assert token in call.parse_error

        # 回放序列化必须产出严格合法的 JSON（不含裸 NaN/Infinity）
        serialized = call.to_openai_dict()["function"]["arguments"]
        parsed = json.loads(
            serialized,
            parse_constant=lambda bad: (_ for _ in ()).throw(ValueError(bad)),
        )
        assert parsed == {"_invalid_arguments": call.raw_arguments}


def test_tool_call_to_openai_dict_sanitizes_invalid_and_empty_arguments() -> None:
    """ToolCall.to_openai_dict 对解析错误、空字符串与正常参数均应输出合法 JSON。"""
    broken = ToolCall(
        id="c_broken",
        name="read_file",
        raw_arguments='{"path": "a.txt"',
        parse_error="invalid JSON arguments: Expecting ',' delimiter",
    )
    assert json.loads(broken.to_openai_dict()["function"]["arguments"]) == {
        "_invalid_arguments": '{"path": "a.txt"'
    }

    empty_err = ToolCall(
        id="c_empty_err",
        name="read_file",
        raw_arguments="",
        parse_error="invalid JSON arguments: empty",
    )
    assert empty_err.to_openai_dict()["function"]["arguments"] == "{}"

    empty_ok = ToolCall(id="c_empty_ok", name="list_dir", arguments={}, raw_arguments="")
    assert empty_ok.to_openai_dict()["function"]["arguments"] == "{}"

    valid = ToolCall(
        id="c_valid",
        name="bash",
        arguments={"command": "ls"},
        raw_arguments='{"command": "ls"}',
    )
    assert valid.to_openai_dict()["function"]["arguments"] == '{"command": "ls"}'


def test_openai_compat_model_validates_config_in_post_init() -> None:
    """P1-14: __post_init__ 应拒绝非法 timeout_seconds 与 max_retries。"""
    for bad_timeout in (0, -1.5, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="timeout_seconds"):
            OpenAICompatModel(model="m", api_key="k", timeout_seconds=bad_timeout)

    for bad_retries in (-1, -5, True):
        with pytest.raises(ValueError, match="max_retries"):
            OpenAICompatModel(model="m", api_key="k", max_retries=bad_retries)

    # 边界合法值应正常构造
    ok = OpenAICompatModel(model="m", api_key="k", timeout_seconds=0.5, max_retries=0)
    assert ok.timeout_seconds == 0.5
    assert ok.max_retries == 0


def test_openai_compat_model_retries_transient_oserror_during_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-14: resp.read() 遇到 SSLEOFError / ConnectionResetError 等瞬时 OSError 应重试并可恢复。"""
    attempts = 0

    class _FlakyReadResponse:
        def __init__(self, attempt_num: int) -> None:
            self._attempt_num = attempt_num

        def read(self) -> bytes:
            if self._attempt_num == 1:
                raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
            if self._attempt_num == 2:
                raise ConnectionResetError("Connection reset by peer")
            return json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": "recovered"}}]}
            ).encode("utf-8")

        def __enter__(self) -> "_FlakyReadResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: request.Request, timeout: float = 0.0) -> _FlakyReadResponse:
        nonlocal attempts
        del req, timeout
        attempts += 1
        return _FlakyReadResponse(attempts)

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    monkeypatch.setattr(time, "sleep", lambda _sec: None)

    model = OpenAICompatModel(model="m", api_key="k", max_retries=2)
    resp = model.generate([{"role": "user", "content": "hi"}])
    assert resp.content == "recovered"
    assert attempts == 3


def test_openai_compat_model_skips_retry_on_ssl_cert_verification_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-14: 证书校验失败（直抛或包装在 URLError 中）属于永久错误，不得重试。"""
    monkeypatch.setattr(time, "sleep", lambda _sec: None)

    for exc_factory in (
        lambda: ssl.SSLCertVerificationError("certificate verify failed"),
        lambda: error.URLError(ssl.SSLCertVerificationError("certificate verify failed")),
    ):
        attempts = 0

        def fail_cert(
            req: request.Request,
            timeout: float = 0.0,
            factory: Any = exc_factory,
        ) -> object:
            nonlocal attempts
            del req, timeout
            attempts += 1
            raise factory()

        monkeypatch.setattr(request, "urlopen", fail_cert)
        model = OpenAICompatModel(model="m", api_key="k", max_retries=3)
        with pytest.raises(ModelError, match="SSL certificate verification failed"):
            model.generate([{"role": "user", "content": "hi"}])
        assert attempts == 1


def test_openai_compat_model_wraps_decode_json_url_and_bad_choices_in_model_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-14: 非 UTF-8、非 JSON、非法 URL 与 choices[0] 非字典均应直接包装为 ModelError。"""
    monkeypatch.setattr(time, "sleep", lambda _sec: None)

    # 1. 非法 URL -> 立即抛 ModelError（不重试）
    bad_url_model = OpenAICompatModel(
        model="m", api_key="k", base_url="not-a-valid-url", max_retries=2
    )
    with pytest.raises(ModelError, match="Invalid request"):
        bad_url_model.generate([{"role": "user", "content": "hi"}])

    class _RawBytesResponse:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_RawBytesResponse":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    for payload_bytes, expected_match in (
        (b"\xff\xfe\xfd", "not valid UTF-8"),
        (b"<html>502 Bad Gateway</html>", "not valid JSON"),
        (json.dumps({"choices": [None]}).encode("utf-8"), "Unexpected choice payload"),
    ):
        attempts = 0

        def fake_urlopen(
            req: request.Request,
            timeout: float = 0.0,
            raw: bytes = payload_bytes,
        ) -> _RawBytesResponse:
            nonlocal attempts
            del req, timeout
            attempts += 1
            return _RawBytesResponse(raw)

        monkeypatch.setattr(request, "urlopen", fake_urlopen)
        model = OpenAICompatModel(model="m", api_key="k", max_retries=2)
        with pytest.raises(ModelError, match=expected_match):
            model.generate([{"role": "user", "content": "hi"}])
        assert attempts == 1
