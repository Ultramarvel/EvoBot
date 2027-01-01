"""pytest 公共夹具：临时 EVOBOT_HOME、FakeLLM、工具调用辅助构造函数。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evobot.agent.llm_client import FakeLLM, LLMResponse, Usage
from evobot.config import AppConfig, load_config


def make_tool_call(call_id: str, name: str, arguments: dict[str, Any] | str) -> dict[str, Any]:
    arg_str = arguments if isinstance(arguments, str) else json.dumps(arguments, ensure_ascii=False)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arg_str},
    }


def make_response(
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    cached_tokens: int = 0,
) -> LLMResponse:
    return LLMResponse(
        content=content,
        tool_calls=tool_calls or [],
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
        ),
    )


@pytest.fixture()
def tmp_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "EVOBOT_home"
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("EVOBOT_HOME", str(home))
    return home


@pytest.fixture()
def app_config(tmp_home: Path) -> AppConfig:
    return load_config(tmp_home)


@pytest.fixture()
def fake_llm() -> FakeLLM:
    return FakeLLM()
