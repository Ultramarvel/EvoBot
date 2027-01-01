"""端到端主循环测试：工具执行、ContextTooLongError 强制压缩重试、中断恢复、session_search 与 CLI。"""

from __future__ import annotations

import json
from pathlib import Path

from evobot.agent.ai_agent import EvoBot
from evobot.agent.llm_client import ContextTooLongError, FakeLLM
from evobot.cli import main as cli_main
from evobot.config import AppConfig
from evobot.state.session_db import SessionDB
from tests.conftest import make_response, make_tool_call


def test_agent_loop_tool_call_and_session_search(tmp_home: Path, app_config: AppConfig) -> None:
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0
    db = SessionDB(tmp_home / "state.db")

    # 历史会话
    old_sid = db.create_session(model="m")
    db.append_message(old_sid, "user", content="We chose Kafka partitioning by tenant_id.")
    db.append_message(old_sid, "assistant", content="Recorded Kafka partitioning strategy.")

    llm = FakeLLM(
        [
            make_response(
                tool_calls=[make_tool_call("s1", "session_search", {"query": "Kafka tenant_id"})],
                prompt_tokens=500,
                cached_tokens=400,
            ),
            make_response(
                content="Last time we decided to partition Kafka by tenant_id.",
                prompt_tokens=600,
                cached_tokens=480,
            ),
        ]
    )
    agent = EvoBot(config=app_config, client=llm, db=db)
    turn = agent.run_conversation("How did we decide to partition Kafka?")
    assert "tenant_id" in turn.final_text
    assert agent.usage_totals.prompt_tokens == 1100
    assert agent.usage_totals.cached_tokens == 880
    assert "80.0%" in agent.format_usage_summary()

    tool_msg = next(m for m in agent.messages if m["role"] == "tool")
    parsed = json.loads(tool_msg["content"])
    assert parsed["results"][0]["session_id"] == old_sid
    db.close()


def test_context_too_long_error_triggers_forced_compression_and_retry(
    tmp_home: Path, app_config: AppConfig
) -> None:
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0
    app_config.compression.enabled = False  # 关闭前置触发，仅测试 Provider 溢出兜底

    llm = FakeLLM(
        script=[
            ContextTooLongError("maximum context length exceeded"),
            make_response(content="Recovered after forced compaction!"),
        ],
        aux_script=[make_response(content="## Goal\nRecover from overflow.")],
    )
    db = SessionDB(tmp_home / "state.db")
    agent = EvoBot(config=app_config, client=llm, db=db)
    agent.messages = [
        {"role": "user", "content": "Start " + ("x " * 40)},
        {"role": "assistant", "content": "Ack " + ("y " * 40)},
        {"role": "user", "content": "Step 1 " + ("a " * 80)},
        {"role": "assistant", "content": "Done 1 " + ("b " * 80)},
        {"role": "user", "content": "Step 2 " + ("c " * 80)},
        {"role": "assistant", "content": "Done 2 " + ("d " * 80)},
    ]
    turn = agent.run_conversation("Final question")
    assert turn.final_text == "Recovered after forced compaction!"
    assert len(turn.compressions) == 1
    assert len(llm.calls) == 2
    db.close()


def test_keyboard_interrupt_fills_missing_tool_placeholder(tmp_home: Path, app_config: AppConfig) -> None:
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0

    def _interrupt_on_tool(name: str, args: dict) -> None:
        raise KeyboardInterrupt()

    llm = FakeLLM([make_response(tool_calls=[make_tool_call("c_int", "read_file", {"path": "x.txt"})])])
    agent = EvoBot(config=app_config, client=llm, on_tool_call=_interrupt_on_tool)
    turn = agent.run_conversation("Read x.txt")
    assert turn.interrupted is True
    assert agent.messages[-1]["role"] == "tool"
    assert agent.messages[-1]["tool_call_id"] == "c_int"
    assert "interrupted" in agent.messages[-1]["content"]


def test_cli_subcommands_smoke(tmp_home: Path) -> None:
    assert cli_main(["--home", str(tmp_home), "curator", "status"]) == 0
    assert cli_main(["--home", str(tmp_home), "curator", "run", "--dry-run"]) == 0
    assert cli_main(["--home", str(tmp_home), "skills", "list"]) == 0


def test_streaming_text_deltas_and_stream_tool_call_accumulation(
    tmp_home: Path, app_config: AppConfig
) -> None:
    from types import SimpleNamespace
    from evobot.agent.llm_client import OpenAICompatClient

    # 1) EvoBot 流式文本回调
    app_config.skills.creation_nudge_interval = 0
    app_config.memory.nudge_interval = 0
    chunks: list[str] = []
    llm = FakeLLM([make_response(content="Hello streaming world!")])
    agent = EvoBot(config=app_config, client=llm, on_text_delta=chunks.append)
    turn = agent.run_conversation("Hi")
    assert turn.streamed is True
    assert "".join(chunks) == "Hello streaming world!"
    assert len(chunks) >= 2
    assert llm.calls[0]["stream"] is True

    # 2) OpenAICompatClient._consume_stream 正确聚合流式 tool_calls 与 Gemini thought_signature
    class _ChunkTC:
        def __init__(self, payload: dict) -> None:
            self._p = payload
            self.index = payload.get("index")
            self.id = payload.get("id")
            self.type = payload.get("type")
            fn = payload.get("function") or {}
            self.function = SimpleNamespace(name=fn.get("name"), arguments=fn.get("arguments"))
            self.extra_content = payload.get("extra_content")

        def model_dump(self, exclude_none: bool = True) -> dict:
            return dict(self._p)

    fake_stream = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            _ChunkTC(
                                {
                                    "index": 0,
                                    "id": "call_s1",
                                    "type": "function",
                                    "function": {"name": "web_fetch", "arguments": '{"url":'},
                                    "extra_content": {"google": {"thought_signature": "sig_stream"}},
                                }
                            )
                        ],
                    ),
                )
            ],
            usage=None,
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            _ChunkTC({"index": 0, "function": {"arguments": '"https://wttr.in/Beijing"}'}}),
                        ],
                    ),
                )
            ],
            usage=SimpleNamespace(prompt_tokens=42, completion_tokens=11, prompt_tokens_details=None),
        ),
    ]
    res = OpenAICompatClient._consume_stream(fake_stream)
    assert len(res.tool_calls) == 1
    assert res.tool_calls[0]["id"] == "call_s1"
    assert res.tool_calls[0]["function"]["name"] == "web_fetch"
    assert res.tool_calls[0]["function"]["arguments"] == '{"url":"https://wttr.in/Beijing"}'
    assert res.tool_calls[0]["extra_content"]["google"]["thought_signature"] == "sig_stream"
    assert res.usage.prompt_tokens == 42 and res.usage.completion_tokens == 11
