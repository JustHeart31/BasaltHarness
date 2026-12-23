"""四步渐进式上下文压缩引擎（compaction.py）的离线单元测试。"""

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from basalt_harness import (
    CompactionConfig,
    ContextCompactor,
    ModelResponse,
    ToolSchema,
    apply_tool_result_budget,
    compact_history,
    estimate_messages_chars,
    micro_compact,
    snip_compact,
)
from basalt_harness.types import Message


class _SummaryFakeModel:
    """模拟用于 Step 4 摘要生成的假模型。"""

    def __init__(self, responses: list[ModelResponse] | None = None, *, fail: bool = False) -> None:
        self._responses = list(responses or [])
        self._fail = fail
        self.calls: list[tuple[list[Message], list[ToolSchema]]] = []

    def generate(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSchema] = (),
    ) -> ModelResponse:
        self.calls.append(([dict(m) for m in messages], list(tools)))
        if self._fail:
            raise RuntimeError("summary endpoint unavailable")
        if not self._responses:
            return ModelResponse(content="")
        return self._responses.pop(0)


def _assistant_tool_call(call_id: str, name: str = "bash") -> Message:
    """构造带单个工具调用的 assistant 消息。"""
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }
        ],
    }


def _tool_result(call_id: str, content: str) -> Message:
    """构造 tool 返回消息。"""
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def test_compaction_config_validation() -> None:
    """应使用合理的默认阈值，并在遇到非法阈值配置时抛出 ValueError。"""
    defaults = CompactionConfig()
    assert defaults.tool_result_max_chars == 40_000
    assert defaults.tool_result_offload_min_chars == 30_000
    assert defaults.tool_result_preview_chars == 2_000
    assert defaults.snip_trigger_messages == 50
    assert defaults.snip_target_messages == 30
    assert defaults.snip_keep_head == 3
    assert defaults.context_char_limit == 160_000
    assert defaults.micro_keep_recent_read_results == 3
    assert defaults.micro_min_result_chars == 120
    assert defaults.micro_target_ratio == pytest.approx(0.8)
    assert defaults.summary_max_input_chars == 100_000
    assert defaults.max_preserved_directives == 20
    assert defaults.max_directive_chars == 300

    with pytest.raises(ValueError, match="tool_result_max_chars"):
        CompactionConfig(tool_result_max_chars=0)
    with pytest.raises(ValueError, match="tool_result_preview_chars"):
        CompactionConfig(tool_result_offload_min_chars=2_000, tool_result_preview_chars=2_000)
    with pytest.raises(ValueError, match="tool_result_preview_chars"):
        CompactionConfig(tool_result_offload_min_chars=2_000, tool_result_preview_chars=2_500)
    with pytest.raises(ValueError, match="max_preserved_directives"):
        CompactionConfig(max_preserved_directives=0)
    with pytest.raises(ValueError, match="max_directive_chars"):
        CompactionConfig(max_directive_chars=0)
    with pytest.raises(ValueError, match="snip_target_messages"):
        CompactionConfig(snip_trigger_messages=50, snip_target_messages=4, snip_keep_head=3)
    with pytest.raises(ValueError, match="snip_trigger_messages"):
        CompactionConfig(snip_trigger_messages=30, snip_target_messages=30)
    with pytest.raises(ValueError, match="micro_target_ratio"):
        CompactionConfig(micro_target_ratio=1.5)


def test_step1_tool_result_budget_offloads_largest_over_threshold(tmp_path: Path) -> None:
    """Step 1 应按长度降序仅转存超过阈值的最新一批 tool_result，并保留预览与路径。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        tool_result_max_chars=45_000,
        tool_result_offload_min_chars=30_000,
        tool_result_preview_chars=2_000,
    )
    small_payload = "S" * 10_000
    medium_payload = "M" * 35_000
    huge_payload = "H" * 40_000

    messages: list[Message] = [
        {"role": "user", "content": "run batch"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                {"id": "c3", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
            ],
        },
        _tool_result("c1", small_payload),
        _tool_result("c2", medium_payload),
        _tool_result("c3", huge_payload),
    ]

    # 总长 85,000 > 45,000，先转存 40,000 -> 剩余 10k + 35k + ~2.1k = ~47.1k > 45k -> 再转存 35,000
    offloaded, paths = apply_tool_result_budget(messages, config)
    assert offloaded == 2
    assert len(paths) == 2
    assert paths[0].read_text(encoding="utf-8") == huge_payload
    assert paths[1].read_text(encoding="utf-8") == medium_payload

    # 未超单条阈值 30,000 的 small_payload 应保持原样
    assert messages[2]["content"] == small_payload
    assert str(paths[1]) in messages[3]["content"]
    assert "M" * 2_000 in messages[3]["content"]
    assert len(messages[3]["content"]) < 2_300
    assert str(paths[0]) in messages[4]["content"]
    assert "H" * 2_000 in messages[4]["content"]

    # 满足预算后再次调用不再重复转存
    offloaded_again, paths_again = apply_tool_result_budget(messages, config)
    assert offloaded_again == 0
    assert paths_again == []


def test_step1_stops_early_once_budget_satisfied(tmp_path: Path) -> None:
    """Step 1 转存最大条目后若批总长已满足预算，不应转存其余候选条目。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        tool_result_max_chars=40_000,
        tool_result_offload_min_chars=30_000,
        tool_result_preview_chars=2_000,
    )
    first = "A" * 31_000
    second = "B" * 45_000
    messages: list[Message] = [
        _assistant_tool_call("c1"),
        _tool_result("c1", first),
        _tool_result("c2", second),
    ]

    offloaded, paths = apply_tool_result_budget(messages, config)
    assert offloaded == 1
    assert len(paths) == 1
    assert paths[0].read_text(encoding="utf-8") == second
    assert messages[1]["content"] == first


def test_step2_snip_compact_archives_and_preserves_tool_pairs(tmp_path: Path) -> None:
    """Step 2 应先完整写 .transcripts/，再保留系统消息、头尾与归档标记，且不拆断工具配对。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        snip_trigger_messages=50,
        snip_target_messages=30,
        snip_keep_head=3,
    )

    # 构造 52 条 body 消息，特意让第 3 条（下标 2）是 assistant(tool_calls)、第 4 条是 tool，
    # 且尾部第 26 条边界也落在 assistant(tool_calls) 与 tool 之间，检验配对完整性保护。
    messages: list[Message] = [{"role": "system", "content": "sys"}]
    messages.append({"role": "user", "content": "head_0"})
    messages.append({"role": "assistant", "content": "head_1"})
    messages.append(_assistant_tool_call("head_call"))
    messages.append(_tool_result("head_call", "head_tool_out"))

    for i in range(11):
        messages.append(_assistant_tool_call(f"mid_{i}"))
        messages.append(_tool_result(f"mid_{i}", f"mid_out_{i}"))

    # 尾部 26 条（13 对 tool_call + tool_result，第 26 个消息正好落在 pair 内部）
    for i in range(13):
        messages.append(_assistant_tool_call(f"tail_{i}"))
        messages.append(_tool_result(f"tail_{i}", f"tail_out_{i}"))

    assert len(messages) == 53  # 1 system + 52 body

    original_snapshot = [dict(m) for m in messages]
    snipped, transcript_path = snip_compact(messages, config)

    assert snipped > 0
    assert transcript_path is not None
    assert transcript_path.is_file()
    saved = json.loads(transcript_path.read_text(encoding="utf-8"))
    assert saved == original_snapshot

    # 必须保留开头 system 与头部完整 pair（4 条），加 1 条归档标记，加完整尾部 26 条 -> 共 32 条
    assert messages[0] == {"role": "system", "content": "sys"}
    assert messages[1]["content"] == "head_0"
    assert messages[3]["tool_calls"][0]["id"] == "head_call"
    assert messages[4]["tool_call_id"] == "head_call"
    assert "[Archived " in messages[5]["content"]
    assert str(transcript_path) in messages[5]["content"]

    # 校验剩余消息中所有 assistant(tool_calls) 与 tool 严格成对，绝无孤立 tool 或悬空 tool_calls
    for idx, msg in enumerate(messages):
        if msg.get("role") == "tool":
            assert idx > 0
            assert messages[idx - 1].get("role") in {"assistant", "tool"}
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            assert idx + 1 < len(messages)
            assert messages[idx + 1].get("role") == "tool"


def test_step3_micro_compact_shortens_older_read_results_until_80_percent(tmp_path: Path) -> None:
    """Step 3 仅缩短模型已读过的早期 >120 字符工具结果，保留最近 3 条与未读结果。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        context_char_limit=1_000,
        micro_keep_recent_read_results=3,
        micro_min_result_chars=120,
        micro_target_ratio=0.8,
    )
    short_old = "short"  # <= 120 不缩短
    old_1 = "1" * 400
    old_2 = "2" * 400
    recent_1 = "R1" * 100
    recent_2 = "R2" * 100
    recent_3 = "R3" * 100
    unread_new = "U" * 300  # 位于最后一条 assistant 之后，尚未被模型读取

    messages: list[Message] = [
        {"role": "user", "content": "start"},
        _assistant_tool_call("t0"),
        _tool_result("t0", short_old),
        _assistant_tool_call("t1"),
        _tool_result("t1", old_1),
        _assistant_tool_call("t2"),
        _tool_result("t2", old_2),
        _assistant_tool_call("t3"),
        _tool_result("t3", recent_1),
        _assistant_tool_call("t4"),
        _tool_result("t4", recent_2),
        _assistant_tool_call("t5"),
        _tool_result("t5", recent_3),
        _assistant_tool_call("t_unread"),
        _tool_result("t_unread", unread_new),
    ]

    assert estimate_messages_chars(messages) > config.context_char_limit
    compacted_count, paths = micro_compact(messages, config)

    assert compacted_count == 2
    assert len(paths) == 2
    assert paths[0].read_text(encoding="utf-8") == old_1
    assert paths[1].read_text(encoding="utf-8") == old_2

    # 太短的旧结果、最近 3 条已读结果、末尾未读结果均保持完整
    assert messages[2]["content"] == short_old
    assert "[Compacted tool result:" in messages[4]["content"]
    assert str(paths[0]) in messages[4]["content"]
    assert "[Compacted tool result:" in messages[6]["content"]
    assert messages[8]["content"] == recent_1
    assert messages[10]["content"] == recent_2
    assert messages[12]["content"] == recent_3
    assert messages[14]["content"] == unread_new


def test_step4_compact_history_separates_request_and_has_fallback(tmp_path: Path) -> None:
    """Step 4 应写入完整历史、调用模型生成事实摘要并分离当前请求，异常时安全兜底。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        context_char_limit=200,
    )
    messages: list[Message] = [
        {"role": "system", "content": "system policy"},
        {"role": "user", "content": "old task"},
        {"role": "assistant", "content": "done editing foo.py " + ("x" * 220)},
        {"role": "user", "content": "current active goal"},
        _assistant_tool_call("c_now"),
        _tool_result("c_now", "latest unread observation"),
    ]
    summary_model = _SummaryFakeModel([ModelResponse(content="- Edited foo.py successfully.")])

    did_compact, path = compact_history(
        messages,
        config,
        model=summary_model,
        current_user_prompt="current active goal",
    )

    assert did_compact
    assert path is not None and path.is_file()
    assert len(summary_model.calls) == 1
    assert summary_model.calls[0][1] == []  # 摘要请求不传 tools
    assert messages[0] == {"role": "system", "content": "system policy"}
    assert messages[1]["role"] == "user"
    compacted_text = messages[1]["content"]
    assert "[Compacted]" in compacted_text
    assert "## Factual State Summary\n- Edited foo.py successfully." in compacted_text
    assert "## Current User Request\ncurrent active goal" in compacted_text
    assert str(path) in compacted_text
    # 末尾未读工具调用原子组应保留在 [Compacted] 消息之后
    assert messages[2]["tool_calls"][0]["id"] == "c_now"
    assert messages[3]["content"] == "latest unread observation"

    # 测试摘要模型抛出异常时的确定性本地兜底
    failing_messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "fix bug"},
        {"role": "assistant", "content": "working on bar.py " + ("y" * 220)},
    ]
    failing_model = _SummaryFakeModel(fail=True)
    did_fallback, fallback_path = compact_history(
        failing_messages,
        config,
        model=failing_model,
        current_user_prompt="fix bug",
    )
    assert did_fallback
    assert fallback_path is not None and fallback_path.is_file()
    assert "## Factual State Summary" in failing_messages[1]["content"]
    assert "Compacted 2 historical messages" in failing_messages[1]["content"]
    assert "## Current User Request\nfix bug" in failing_messages[1]["content"]


def test_context_compactor_orchestrates_four_steps(tmp_path: Path) -> None:
    """ContextCompactor.prepare() 应按 Step1 -> Step2 -> Step3 -> Step4 条件递进执行。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        tool_result_max_chars=500,
        tool_result_offload_min_chars=300,
        tool_result_preview_chars=50,
        snip_trigger_messages=14,
        snip_target_messages=10,
        snip_keep_head=4,
        context_char_limit=1_200,
        micro_keep_recent_read_results=1,
        micro_min_result_chars=120,
        micro_target_ratio=0.8,
    )
    compactor = ContextCompactor(config)
    summary_model = _SummaryFakeModel([ModelResponse(content="- Fact A\n- Fact B")])

    messages: list[Message] = [{"role": "system", "content": "sys"}]
    # 添加多轮超长正文：前两轮保留在头部（其中第 1 条工具结果将被 Step3 缩短），
    # 中间轮次被 Step2 裁剪，最后一轮超长工具结果由 Step1 转存，且总字符仍触发 Step4
    for i in range(6):
        messages.append({"role": "user", "content": f"goal {i}: " + ("Z" * 300)})
        messages.append(_assistant_tool_call(f"id_{i}"))
        messages.append(_tool_result(f"id_{i}", "R" * 600))

    report = compactor.prepare(
        messages,
        model=summary_model,
        current_user_prompt="final target",
    )

    assert report.ran_steps == (
        "tool_result_budget",
        "snip_compact",
        "micro_compact",
        "compact_history",
    )
    assert report.offloaded_tool_results == 1
    assert report.snipped_messages > 0
    assert report.compacted_history
    assert len(report.transcript_paths) >= 3
    assert report.chars_after < report.chars_before
    assert messages[0] == {"role": "system", "content": "sys"}
    assert "[Compacted]" in messages[1]["content"]
    assert "## Current User Request\nfinal target" in messages[1]["content"]


def test_snip_compact_preserves_mid_directives_across_repeated_compactions(tmp_path: Path) -> None:
    """连续多次 snip_compact 时，中间区段的用户约束应链式继承，绝不越压越少。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        snip_trigger_messages=10,
        snip_target_messages=6,
        snip_keep_head=2,
        max_preserved_directives=10,
        max_directive_chars=80,
    )
    messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "head goal"},
        {"role": "assistant", "content": "ack"},
        {"role": "user", "content": "CONSTRAINT_A: never modify public API"},
        {"role": "assistant", "content": "ok A"},
        _assistant_tool_call("c1"),
        _tool_result("c1", "log 1"),
        _assistant_tool_call("c2"),
        _tool_result("c2", "log 2"),
        _assistant_tool_call("c3"),
        _tool_result("c3", "log 3"),
        {"role": "user", "content": "tail task"},
    ]

    snipped1, _ = snip_compact(
        messages,
        config,
        pinned_constraints=("P0_PINNED: stay offline",),
    )
    assert snipped1 > 0
    archive_msg = next(m for m in messages if str(m.get("content", "")).startswith("[Archived "))
    assert "P0_PINNED: stay offline" in archive_msg["content"]
    assert "CONSTRAINT_A: never modify public API" in archive_msg["content"]

    # 模拟继续长对话，将第一次的 [Archived ...] 推入中间区段，再次触发 snip_compact
    messages.extend(
        [
            {"role": "user", "content": "CONSTRAINT_B: keep strict typing"},
            {"role": "assistant", "content": "ok B"},
            _assistant_tool_call("c4"),
            _tool_result("c4", "log 4"),
            _assistant_tool_call("c5"),
            _tool_result("c5", "log 5"),
            {"role": "user", "content": "latest step"},
        ]
    )

    snipped2, _ = snip_compact(
        messages,
        config,
        pinned_constraints=("P0_PINNED: stay offline",),
    )
    assert snipped2 > 0
    archive_msg2 = next(m for m in messages if str(m.get("content", "")).startswith("[Archived "))
    assert "P0_PINNED: stay offline" in archive_msg2["content"]
    assert "CONSTRAINT_A: never modify public API" in archive_msg2["content"]
    assert "CONSTRAINT_B: keep strict typing" in archive_msg2["content"]
    assert all(
        set(msg.keys()) <= {"role", "content", "tool_calls", "tool_call_id"} for msg in messages
    )


def test_compact_history_hard_preserves_pinned_and_truncated_directives(tmp_path: Path) -> None:
    """即使摘要模型遗漏约束或走本地兜底，P0 置顶约束与限幅后的 P1 历史指令仍确定性保留。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        context_char_limit=200,
        max_preserved_directives=2,
        max_directive_chars=25,
    )
    long_p0 = "P0_FULL_CONSTRAINT_MUST_NOT_BE_TRUNCATED_" + ("X" * 60)
    messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "INITIAL_USER_GOAL_SHOULD_SURVIVE"},
        {"role": "assistant", "content": "step 1 " + ("A" * 180)},
        {"role": "user", "content": "MIDDLE_VERBOSE_LOG_" + ("B" * 80)},
        {"role": "user", "content": "RECENT_RULE_DO_NOT_PUSH"},
        {"role": "user", "content": "current goal"},
    ]

    # 摘要模型故意遗漏所有约束，验证硬保活区段不依赖模型自觉
    forgetful_model = _SummaryFakeModel([ModelResponse(content="- Edited one file.")])
    did_compact, _ = compact_history(
        messages,
        config,
        model=forgetful_model,
        current_user_prompt="current goal",
        pinned_constraints=(long_p0,),
    )

    assert did_compact
    compacted_content = messages[1]["content"]
    assert "## User Constraints & Directives (Must Follow)" in compacted_content
    # P0 置顶约束原文完整保留（不被 max_directive_chars 截断，也不受 max_preserved_directives 限制）
    assert long_p0 in compacted_content
    # P1 历史指令保留首条与最新一条，并按 max_directive_chars=25 截断
    assert "INITIAL_USER_GOAL_SHOULD_" in compacted_content
    assert "RECENT_RULE_DO_NOT_PUSH" in compacted_content
    assert "MIDDLE_VERBOSE_LOG_" not in compacted_content
    assert "## Factual State Summary\n- Edited one file." in compacted_content
    assert "## Current User Request\ncurrent goal" in compacted_content


def test_step1_parallel_medium_tool_results_fallback_offload(tmp_path: Path) -> None:
    """并发多条中等 tool_result 均未超 offload_min_chars 但总长超预算时，兜底轮应降阈转存至预算内。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        tool_result_max_chars=40_000,
        tool_result_offload_min_chars=30_000,
        tool_result_preview_chars=2_000,
    )
    tool_calls = [
        {"id": f"c{i}", "type": "function", "function": {"name": "bash", "arguments": "{}"}}
        for i in range(8)
    ]
    messages: list[Message] = [
        {"role": "user", "content": "parallel reads"},
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        *(_tool_result(f"c{i}", chr(ord("A") + i) * 25_000) for i in range(8)),
    ]

    offloaded, paths = apply_tool_result_budget(messages, config)
    remaining_batch_chars = sum(len(str(m["content"])) for m in messages[2:])

    assert offloaded >= 7
    assert len(paths) == offloaded
    assert remaining_batch_chars <= config.tool_result_max_chars
    assert all(p.is_file() and len(p.read_text(encoding="utf-8")) == 25_000 for p in paths)


def test_step3_micro_compact_skips_when_placeholder_would_inflate_context(tmp_path: Path) -> None:
    """归档路径过深导致占位符不短于原文时，micro_compact 应跳过替换避免上下文反向膨胀。"""
    deep_dir = tmp_path / ("very_deep_workspace_segment_" * 6) / ".transcripts"
    config = CompactionConfig(
        transcript_dir=deep_dir,
        context_char_limit=200,
        micro_keep_recent_read_results=0,
        micro_min_result_chars=120,
        micro_target_ratio=0.5,
    )
    original_tool_output = "X" * 160
    messages: list[Message] = [
        {"role": "user", "content": "check"},
        _assistant_tool_call("c1"),
        _tool_result("c1", original_tool_output),
        {"role": "assistant", "content": "done " + ("Y" * 120)},
    ]

    chars_before = estimate_messages_chars(messages)
    compacted_count, paths = micro_compact(messages, config)

    assert compacted_count == 0
    assert paths == []
    assert messages[2]["content"] == original_tool_output
    assert estimate_messages_chars(messages) == chars_before
    assert not deep_dir.exists()


def test_step4_receives_pre_micro_messages_when_triggered_after_step3(tmp_path: Path) -> None:
    """Step 3 micro_compact 后若紧接触发 Step 4，摘要模型应看到原始工具结果而非占位符。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        context_char_limit=600,
        micro_keep_recent_read_results=0,
        micro_min_result_chars=120,
        micro_target_ratio=0.5,
    )
    compactor = ContextCompactor(config)
    summary_model = _SummaryFakeModel([ModelResponse(content="- Verified FACT_SECRET_42.")])
    fact_payload = "FACT_SECRET_42 " + ("D" * 320)

    messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "investigate bug"},
        _assistant_tool_call("c1"),
        _tool_result("c1", fact_payload),
        {"role": "assistant", "content": "analysis notes: " + ("N" * 650)},
        {"role": "user", "content": "continue"},
    ]

    report = compactor.prepare(
        messages,
        model=summary_model,
        current_user_prompt="continue",
    )

    assert "micro_compact" in report.ran_steps
    assert "compact_history" in report.ran_steps
    assert len(summary_model.calls) == 1
    summary_prompt = str(summary_model.calls[0][0][1]["content"])
    assert "FACT_SECRET_42" in summary_prompt
    assert "[Compacted tool result:" not in summary_prompt


def test_step4_wave2_preserves_turn1_request_directive(tmp_path: Path) -> None:
    """连续两波 Step 4 压缩时，第 1 轮在 Current User Request 中的指令应被第 2 波继承保留。"""
    config = CompactionConfig(
        transcript_dir=tmp_path / ".transcripts",
        context_char_limit=220,
    )
    summary_model = _SummaryFakeModel(
        [
            ModelResponse(content="- Wave 1 summary."),
            ModelResponse(content="- Wave 2 summary."),
            ModelResponse(content="- Wave 3 summary."),
        ]
    )

    # Wave 1：Turn 1 仅有一条 user 指令，落入 ## Current User Request
    messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "TURN1_RULE: never modify schema"},
        {"role": "assistant", "content": "worked on turn 1 " + ("A" * 240)},
    ]
    did1, _ = compact_history(
        messages,
        config,
        model=summary_model,
        current_user_prompt="TURN1_RULE: never modify schema",
    )
    assert did1
    assert "## Current User Request\nTURN1_RULE: never modify schema" in messages[1]["content"]

    # Wave 2：进入 Turn 2，Wave 1 的 Current User Request 必须晋升到 User Constraints & Directives
    messages.append({"role": "user", "content": "TURN2_TASK: write offline tests"})
    messages.append({"role": "assistant", "content": "worked on turn 2 " + ("B" * 240)})
    did2, _ = compact_history(
        messages,
        config,
        model=summary_model,
        current_user_prompt="TURN2_TASK: write offline tests",
    )
    assert did2
    wave2_content = str(messages[1]["content"])
    assert "## User Constraints & Directives (Must Follow)" in wave2_content
    assert "- TURN1_RULE: never modify schema" in wave2_content
    assert "## Current User Request\nTURN2_TASK: write offline tests" in wave2_content

    # 验证占位符 `(no active user request recorded)` 不会被误继承为指令
    no_req_messages: list[Message] = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": (
                "[Compacted] Full transcript saved to: /tmp/w1.json\n\n"
                "## Factual State Summary\n- Old work\n\n"
                "## Current User Request\n(no active user request recorded)"
            ),
        },
        {"role": "assistant", "content": "more work " + ("C" * 240)},
        {"role": "user", "content": "real request"},
    ]
    did3, _ = compact_history(
        no_req_messages,
        config,
        model=summary_model,
        current_user_prompt="real request",
    )
    assert did3
    assert "(no active user request recorded)" not in str(no_req_messages[1]["content"])
