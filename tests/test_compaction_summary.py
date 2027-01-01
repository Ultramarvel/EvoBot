"""压缩阶段 2 测试：首尾保留中段摘要、迭代更新、失败冷却占位与 tool_calls 配对修复。"""

from __future__ import annotations

from evobot.agent.compaction.compressor import ContextCompressor, sanitize_tool_pairs
from evobot.agent.llm_client import FakeLLM
from tests.conftest import make_response, make_tool_call


def _long_conversation() -> list[dict]:
    msgs = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Initial goal: migrate payment service to v2."},
        {"role": "assistant", "content": "Understood, starting migration."},
    ]
    for i in range(6):
        msgs.append({"role": "user", "content": f"Middle step {i}: " + ("context details " * 40)})
        msgs.append({"role": "assistant", "content": f"Completed middle step {i}: " + ("analysis " * 40)})
    msgs.append({"role": "user", "content": "Latest user request: verify checkout endpoint."})
    msgs.append({"role": "assistant", "content": "Checking checkout endpoint now."})
    return msgs


def test_stage2_preserves_head_and_tail_and_iteratively_updates_summary() -> None:
    summary_v1 = (
        "## Goal\nMigrate payment service to v2.\n"
        "## Completed Actions\n- Steps 0..5 done.\n"
        "## Active State\nReady for checkout."
    )
    summary_v2 = (
        "## Goal\nMigrate payment service to v2.\n"
        "## Completed Actions\n- Steps 0..5 and extra rounds done.\n"
        "## Active State\nFinal rollout."
    )
    llm = FakeLLM(aux_script=[make_response(content=summary_v1), make_response(content=summary_v2)])
    comp = ContextCompressor(client=llm, context_length=2000, threshold_percent=0.50, protect_first_n=3)

    msgs = _long_conversation()
    res1 = comp.compress(msgs, force=True)
    assert res1.stage == "summary"
    assert len(llm.aux_calls) == 1
    # 头部前 3 条原样保留
    assert res1.messages[:3] == msgs[:3]
    # 尾部最新问答原样保留
    assert res1.messages[-2:] == msgs[-2:]
    # 中段变成 1 条摘要消息且含 Goal
    assert "## Goal" in res1.messages[3]["content"]
    assert "REFERENCE ONLY" in res1.messages[3]["content"]

    # 追加几轮后第二次压缩：必须把上一次摘要以 Previous Summary Snapshot 传入迭代更新
    extra = list(res1.messages) + [
        {"role": "user", "content": "Extra round 1 " + ("x " * 120)},
        {"role": "assistant", "content": "Extra reply 1 " + ("y " * 120)},
        {"role": "user", "content": "Extra round 2 " + ("z " * 120)},
        {"role": "assistant", "content": "Extra reply 2 " + ("w " * 120)},
        {"role": "user", "content": "Final check"},
        {"role": "assistant", "content": "All green"},
    ]
    res2 = comp.compress(extra, force=True)
    assert res2.stage == "summary"
    assert len(llm.aux_calls) == 2
    second_prompt = llm.aux_calls[1]["messages"][1]["content"]
    assert "## Previous Summary Snapshot" in second_prompt
    assert "Migrate payment service to v2." in second_prompt


def test_summarizer_failure_enters_cooldown_and_uses_fallback() -> None:
    llm = FakeLLM(aux_script=[RuntimeError("aux 503"), make_response(content="should not be called")])
    comp = ContextCompressor(
        client=llm,
        context_length=2000,
        threshold_percent=0.50,
        summary_failure_cooldown_seconds=600.0,
    )
    msgs = _long_conversation()
    res1 = comp.compress(msgs, force=True, now_monotonic=100.0)
    assert res1.used_fallback is True
    assert "omitted to save context" in (res1.summary_text or "")

    # 冷却期内自动压缩被阻止
    allowed, reason = comp.should_compress(1500, now_monotonic=200.0)
    assert allowed is False and reason is not None and reason.startswith("cooldown:")

    # 即使强制压缩，冷却期内也不再调用 LLM
    res2 = comp.compress(msgs, force=True, now_monotonic=200.0)
    assert res2.used_fallback is True
    assert len(llm.aux_calls) == 1


def test_sanitize_tool_pairs_repairs_orphans_and_missing_results() -> None:
    broken = [
        {"role": "user", "content": "hi"},
        {"role": "tool", "tool_call_id": "orphan_0", "content": "orphan"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                make_tool_call("c1", "read_file", {"path": "a.py"}),
                make_tool_call("c2", "read_file", {"path": "b.py"}),
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "ok"},
        {"role": "tool", "tool_call_id": "stray_9", "content": "stray"},
        {"role": "user", "content": "next"},
    ]
    fixed = sanitize_tool_pairs(broken)
    tool_ids = [m["tool_call_id"] for m in fixed if m["role"] == "tool"]
    assert tool_ids == ["c1", "c2"]
    c2_msg = next(m for m in fixed if m.get("tool_call_id") == "c2")
    assert "compacted" in c2_msg["content"]
