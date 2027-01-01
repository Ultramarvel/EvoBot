"""Prompt Cache 协同测试：会话内 system prompt 逐字节不变、续接复用、压缩后才刷新。"""

from __future__ import annotations

from pathlib import Path

from evobot.agent.ai_agent import EvoBot
from evobot.agent.llm_client import FakeLLM
from evobot.config import AppConfig
from evobot.state.session_db import SessionDB
from tests.conftest import make_response, make_tool_call


def test_system_prompt_byte_stable_within_session_and_on_resume(
    tmp_home: Path, app_config: AppConfig
) -> None:
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0

    db = SessionDB(tmp_home / "state.db")
    llm = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "c1",
                        "memory",
                        {"action": "add", "target": "user", "content": "User is a backend Go/Python engineer."},
                    )
                ]
            ),
            make_response(content="Noted!"),
            make_response(
                tool_calls=[
                    make_tool_call(
                        "c2",
                        "skill_manage",
                        {
                            "action": "create",
                            "name": "deploy-check",
                            "category": "devops",
                            "content": "---\nname: deploy-check\ndescription: Verify deployment health\n---\nCheck pods.",
                        },
                    )
                ]
            ),
            make_response(content="Skill saved!"),
            make_response(content="Third turn reply."),
        ]
    )

    agent = EvoBot(config=app_config, client=llm, db=db)
    agent.run_conversation("Remember I am a backend engineer.")
    agent.run_conversation("Save a deploy check skill.")
    agent.run_conversation("What next?")

    # 同一会话内 5 次 API 调用的 system prompt 必须逐字节完全相同（命中前缀缓存）
    sys_prompts = [call["messages"][0]["content"] for call in llm.calls]
    assert len(sys_prompts) == 5
    assert len(set(sys_prompts)) == 1
    assert "backend Go/Python engineer" not in sys_prompts[0]
    assert "deploy-check" not in sys_prompts[0]

    # 从 DB 续接同一会话：依然复用 DB 缓存的 system prompt
    llm2 = FakeLLM([make_response(content="Resumed!")])
    resumed = EvoBot(config=app_config, client=llm2, db=db, session_id=agent.session_id)
    resumed.run_conversation("Continue please.")
    assert llm2.calls[0]["messages"][0]["content"] == sys_prompts[0]

    # 开启新会话后，冻结快照与技能索引刷新，新记忆与新技能才进入 system prompt
    resumed.start_new_session()
    llm2.push(make_response(content="Fresh session!"))
    resumed.run_conversation("Hi in new session.")
    new_sp = llm2.calls[1]["messages"][0]["content"]
    assert new_sp != sys_prompts[0]
    assert "backend Go/Python engineer" in new_sp
    assert "deploy-check" in new_sp
    db.close()
