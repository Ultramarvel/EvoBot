"""压缩阶段 1 测试：无 LLM 确定性工具结果剪枝与技能重载标记保留。"""

from __future__ import annotations

import json

from evobot.agent.compaction.compressor import ContextCompressor
from evobot.agent.compaction.prune import prune_old_tool_results, skill_pruned_marker
from evobot.agent.llm_client import FakeLLM
from tests.conftest import make_tool_call


def test_stage1_prune_preserves_order_and_skill_marker_without_llm() -> None:
    huge_terminal = json.dumps({"exit_code": 0, "output": "\n".join(f"line {i}: ok" for i in range(400)), "timed_out": False})
    huge_skill = json.dumps({"name": "docker-debug", "content": "# Docker Debug\n" + ("step detail " * 300)})

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Initial goal: fix docker build"},
        {"role": "assistant", "content": "Checking build."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [make_tool_call("t1", "terminal", {"command": "pytest -vv"})],
        },
        {"role": "tool", "tool_call_id": "t1", "name": "terminal", "content": huge_terminal},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [make_tool_call("t2", "skill_view", {"name": "docker-debug"})],
        },
        {"role": "tool", "tool_call_id": "t2", "name": "skill_view", "content": huge_skill},
        {"role": "assistant", "content": "Got the output."},
        {"role": "user", "content": "Now fix the dockerfile."},
        {"role": "assistant", "content": "Working on it."},
    ]

    pruned, count = prune_old_tool_results(messages, protect_first_n=3, tail_start=7)
    assert count == 2
    assert len(pruned) == len(messages)
    assert pruned[4]["tool_call_id"] == "t1"
    assert "[terminal] ran `pytest -vv` -> exit 0, 400 lines output" == pruned[4]["content"]
    assert pruned[6]["tool_call_id"] == "t2"
    assert pruned[6]["content"] == skill_pruned_marker("docker-debug")

    # 接入 ContextCompressor：当阶段 1 剪枝后已低于阈值，必须零 LLM 调用直接返回 prune_only
    llm = FakeLLM()
    comp = ContextCompressor(client=llm, context_length=4000, threshold_percent=0.50)
    res = comp.compress(messages, force=False)
    assert res.stage == "prune_only"
    assert res.pruned_count == 2
    assert len(llm.calls) == 0
    assert len(llm.aux_calls) == 0
