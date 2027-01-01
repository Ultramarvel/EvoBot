"""后台异步审查测试：10次工具迭代触发、共享前缀缓存、白名单强制与不污染主会话。"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from evobot.agent.ai_agent import EvoBot
from evobot.agent.llm_client import FakeLLM
from evobot.config import AppConfig
from evobot.state.session_db import SessionDB
from tests.conftest import make_response, make_tool_call


def test_background_skill_review_triggers_at_10_tool_iterations(
    tmp_home: Path, app_config: AppConfig
) -> None:
    app_config.skills.creation_nudge_interval = 10
    app_config.memory.nudge_interval = 0
    app_config.compression.enabled = False

    work_file = tmp_home / "hello.txt"
    work_file.write_text("hello world\n", encoding="utf-8")

    # 构造 10 次工具迭代（10 个 read_file tool_call + 1 个最终文本回复）
    # 随后后台审查 fork 会收到同一 client 的下两步：
    # 1) 尝试调用非白名单工具 terminal（必须被拒绝）+ 调用 skill_manage create
    # 2) 返回完成说明
    script = [
        make_response(tool_calls=[make_tool_call(f"tc_{i}", "read_file", {"path": str(work_file)})])
        for i in range(10)
    ]
    script.append(make_response(content="All 10 checks complete."))
    script.append(
        make_response(
            tool_calls=[
                make_tool_call("bg_bad", "terminal", {"command": "echo forbidden"}),
                make_tool_call(
                    "bg_ok",
                    "skill_manage",
                    {
                        "action": "create",
                        "name": "file-audit-flow",
                        "category": "ops",
                        "content": "---\nname: file-audit-flow\ndescription: Standard file inspection checklist\n---\n1. Read target file.",
                    },
                ),
            ]
        )
    )
    script.append(make_response(content="Saved skill file-audit-flow."))

    db = SessionDB(tmp_home / "state.db")
    llm = FakeLLM(script)
    agent = EvoBot(config=app_config, client=llm, db=db, cwd=tmp_home)

    turn = agent.run_conversation("Inspect hello.txt thoroughly.")
    assert turn.tool_iterations == 10
    assert turn.final_text == "All 10 checks complete."
    assert agent._iters_since_skill == 0  # 触发后清零
    assert agent._bg_review_thread is not None

    main_msgs_before = copy.deepcopy(agent.messages)
    main_sp_before = agent._cached_system_prompt

    agent._bg_review_thread.join(timeout=5.0)
    assert not agent._bg_review_thread.is_alive()

    # 1) 技能已写入磁盘
    skill_md = tmp_home / "skills" / "ops" / "file-audit-flow" / "SKILL.md"
    assert skill_md.exists()

    # 2) 主会话消息与 system prompt 字节级不变
    assert agent.messages == main_msgs_before
    assert agent._cached_system_prompt == main_sp_before

    # 3) 后台 fork 复用了父缓存的 system prompt（共享前缀缓存）
    bg_first_call = llm.calls[11]
    assert bg_first_call["messages"][0]["content"] == main_sp_before

    # 4) 分发侧白名单拒绝了 terminal，允许了 skill_manage
    bg_second_call = llm.calls[12]
    tool_msgs = [m for m in bg_second_call["messages"] if m.get("role") == "tool"]
    bad_res = next(json.loads(m["content"]) for m in tool_msgs if m.get("tool_call_id") == "bg_bad")
    assert "not permitted" in bad_res["error"]

    # 5) 通知队列收到了后台审查提示
    notes = agent.drain_notifications()
    assert any("file-audit-flow" in n for n in notes)
    db.close()


def test_background_review_nothing_to_save(tmp_home: Path, app_config: AppConfig) -> None:
    app_config.skills.creation_nudge_interval = 1
    app_config.memory.nudge_interval = 0
    work_file = tmp_home / "a.txt"
    work_file.write_text("hi", encoding="utf-8")

    llm = FakeLLM(
        [
            make_response(tool_calls=[make_tool_call("c1", "read_file", {"path": str(work_file)})]),
            make_response(content="Done."),
            make_response(content="Nothing to save."),
        ]
    )
    agent = EvoBot(config=app_config, client=llm, cwd=tmp_home)
    agent.run_conversation("Read a.txt")
    assert agent._bg_review_thread is not None
    agent._bg_review_thread.join(timeout=5.0)

    assert not (tmp_home / "skills").exists() or not list((tmp_home / "skills").rglob("SKILL.md"))
    assert agent.drain_notifications() == []
