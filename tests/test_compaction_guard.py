"""压缩阶段 3 测试：防震荡熔断器、会话血缘继承、/new 重置与手动 /compress 绕过。"""

from __future__ import annotations

from pathlib import Path

from evobot.agent.ai_agent import EvoBot
from evobot.agent.compaction.compressor import ContextCompressor
from evobot.agent.llm_client import FakeLLM
from evobot.config import AppConfig
from evobot.state.session_db import SessionDB
from tests.conftest import make_response


def _make_dense_messages() -> list[dict]:
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "Goal"},
        {"role": "assistant", "content": "Ack"},
    ]
    for i in range(4):
        msgs.append({"role": "user", "content": f"Step {i} " + ("a " * 40)})
        msgs.append({"role": "assistant", "content": f"Done {i} " + ("b " * 40)})
    msgs.append({"role": "user", "content": "Now finish"})
    msgs.append({"role": "assistant", "content": "On it"})
    return msgs


def test_anti_thrash_breaker_trips_after_two_low_savings_and_resets_on_new_session(
    tmp_home: Path, app_config: AppConfig
) -> None:
    db = SessionDB(tmp_home / "state.db")
    sid = db.create_session(model="m")

    # 故意让摘要模型返回超长文本，使得 savings_pct < 10%
    bloated_summary = "bloated summary " * 400
    llm = FakeLLM(aux_script=[make_response(content=bloated_summary), make_response(content=bloated_summary)])
    comp = ContextCompressor(
        client=llm,
        context_length=1200,
        threshold_percent=0.50,
        min_savings_pct=10.0,
        breaker_strikes=2,
        db=db,
        session_id=sid,
    )

    msgs = _make_dense_messages()
    r1 = comp.compress(msgs, force=True, manual=False)
    assert r1.savings_pct < 10.0
    assert comp.ineffective_compression_count == 1
    assert comp.should_compress(800) == (True, None)

    r2 = comp.compress(msgs, force=True, manual=False)
    assert r2.savings_pct < 10.0
    assert comp.ineffective_compression_count == 2
    assert comp.should_compress(800) == (False, "ineffective")
    assert db.get_compression_ineffective_count(sid) == 2

    # 手动 /compress 绕过熔断
    assert comp.should_compress(800, ignore_guard=True) == (True, None)

    # 压缩拆分出的子 session 继承熔断计数
    child_sid = db.create_session(model="m", parent_session_id=sid)
    assert db.get_compression_ineffective_count(child_sid) == 2

    # /new（新会话）重置熔断计数
    fresh_sid = db.create_session(model="m")
    comp.on_session_reset(fresh_sid)
    assert comp.ineffective_compression_count == 0
    assert comp.should_compress(800) == (True, None)
    db.close()


def test_agent_compression_splits_session_and_refreshes_system_prompt(
    tmp_home: Path, app_config: AppConfig
) -> None:
    app_config.model.context_length = 1200
    app_config.compression.threshold = 0.50
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0

    db = SessionDB(tmp_home / "state.db")
    llm = FakeLLM(
        script=[make_response(content="Reply after manual compress")],
        aux_script=[make_response(content="## Goal\nCompact test.\n## Active State\nClean.")],
    )
    agent = EvoBot(config=app_config, client=llm, db=db)
    old_sid = agent.session_id
    sp_before = agent.ensure_system_prompt()

    # 写入新记忆，压缩前 system prompt 不变
    assert agent.memory_store is not None
    agent.memory_store.add("memory", "Fresh fact added mid-session.")
    assert agent.ensure_system_prompt() == sp_before

    # 填充分段可压缩的消息并执行压缩
    agent.messages = _make_dense_messages()[1:]
    res = agent.compress_now(force=True, manual=True)
    assert res.stage == "summary"

    # 拆分了新 session，且血缘指向旧 session
    assert agent.session_id != old_sid
    assert db.get_session(agent.session_id)["parent_session_id"] == old_sid

    # 压缩后刷新了 system prompt，新记忆现在可见
    sp_after = agent.ensure_system_prompt()
    assert sp_after != sp_before
    assert "Fresh fact added mid-session." in sp_after
    db.close()
