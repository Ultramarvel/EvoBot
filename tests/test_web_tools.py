"""web_search 与 web_fetch 离线单元测试（Mock HTTP，不依赖外网）。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evobot.config import AppConfig
from evobot.tools import web_tools
from evobot.tools.registry import ToolContext, ToolRegistry


def test_web_search_parses_ddg_html_and_unwraps_url(
    tmp_home: Path, app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_html = """
    <html><body>
      <div class="result">
        <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwttr.in%2FBeijing">Beijing Weather</a>
        <a class="result__snippet">Sunny 12C in Beijing today.</a>
      </div>
    </body></html>
    """
    monkeypatch.setattr(web_tools, "_http_get", lambda url, timeout=10.0: (200, "text/html", sample_html))

    reg = ToolRegistry()
    web_tools.register_web_tools(reg)
    ctx = ToolContext(session_id="s1", home=tmp_home, config=app_config)

    res = json.loads(reg.dispatch("web_search", {"query": "Beijing weather", "limit": 3}, ctx))
    assert res["count"] == 1
    assert res["results"][0]["title"] == "Beijing Weather"
    assert res["results"][0]["url"] == "https://wttr.in/Beijing"
    assert "Sunny 12C" in res["results"][0]["snippet"]


def test_web_fetch_strips_scripts_and_validates_scheme(
    tmp_home: Path, app_config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample_html = "<html><head><script>alert(1)</script><style>p{}</style></head><body><h1>Hello</h1><p>World</p></body></html>"
    monkeypatch.setattr(web_tools, "_http_get", lambda url, timeout=10.0: (200, "text/html; charset=utf-8", sample_html))

    reg = ToolRegistry()
    web_tools.register_web_tools(reg)
    ctx = ToolContext(session_id="s1", home=tmp_home, config=app_config)

    ok = json.loads(reg.dispatch("web_fetch", {"url": "https://example.com"}, ctx))
    assert ok["status"] == 200
    assert "Hello" in ok["content"] and "World" in ok["content"]
    assert "alert(1)" not in ok["content"]

    bad = json.loads(reg.dispatch("web_fetch", {"url": "file:///etc/passwd"}, ctx))
    assert "error" in bad


def test_parse_response_preserves_gemini_thought_signature() -> None:
    from types import SimpleNamespace
    from evobot.agent.llm_client import OpenAICompatClient

    class _FakeTC:
        id = "call_1"
        type = "function"
        function = SimpleNamespace(name="web_fetch", arguments='{"url":"https://wttr.in/Beijing?format=3"}')

        def model_dump(self, exclude_none: bool = True) -> dict:
            return {
                "id": self.id,
                "type": self.type,
                "function": {"name": self.function.name, "arguments": self.function.arguments},
                "extra_content": {"google": {"thought_signature": "sig_abc"}},
            }

    raw = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="tool_calls", message=SimpleNamespace(content=None, tool_calls=[_FakeTC()]))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, prompt_tokens_details=None),
    )
    parsed = OpenAICompatClient._parse_response(raw)
    assert parsed.tool_calls[0]["extra_content"]["google"]["thought_signature"] == "sig_abc"
