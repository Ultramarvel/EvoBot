"""ToolRegistry 单元测试：确定性排序、分发侧白名单、异常捕获。"""

from __future__ import annotations

import json
from pathlib import Path

from evobot.config import AppConfig
from evobot.tools.registry import ToolContext, ToolRegistry


def _dummy_handler(args: dict, ctx: ToolContext) -> str:
    return json.dumps({"echo": args})


def _boom_handler(args: dict, ctx: ToolContext) -> str:
    raise RuntimeError("kaboom")


def test_tool_schemas_sorted_by_name() -> None:
    reg = ToolRegistry()
    for name in ("zeta", "alpha", "middle"):
        reg.register(
            name=name,
            toolset="test",
            schema={"name": name, "description": name, "parameters": {"type": "object", "properties": {}}},
            handler=_dummy_handler,
        )
    schemas = reg.get_tool_schemas()
    names = [s["function"]["name"] for s in schemas]
    assert names == ["alpha", "middle", "zeta"]


def test_dispatch_enforces_whitelist(tmp_home: Path, app_config: AppConfig) -> None:
    reg = ToolRegistry()
    reg.register(
        name="terminal",
        toolset="terminal",
        schema={"name": "terminal", "description": "", "parameters": {"type": "object", "properties": {}}},
        handler=_dummy_handler,
    )
    reg.register(
        name="memory",
        toolset="memory",
        schema={"name": "memory", "description": "", "parameters": {"type": "object", "properties": {}}},
        handler=_dummy_handler,
    )
    ctx = ToolContext(session_id="s1", home=tmp_home, config=app_config)

    denied = json.loads(reg.dispatch("terminal", {"command": "ls"}, ctx, allowed={"memory"}))
    assert "not permitted" in denied["error"]

    ok = json.loads(reg.dispatch("memory", {"action": "add"}, ctx, allowed={"memory"}))
    assert ok == {"echo": {"action": "add"}}


def test_dispatch_catches_exceptions(tmp_home: Path, app_config: AppConfig) -> None:
    reg = ToolRegistry()
    reg.register(
        name="boom",
        toolset="test",
        schema={"name": "boom", "description": "", "parameters": {"type": "object", "properties": {}}},
        handler=_boom_handler,
    )
    ctx = ToolContext(session_id="s1", home=tmp_home, config=app_config)
    res = json.loads(reg.dispatch("boom", {}, ctx))
    assert "RuntimeError" in res["error"]
    assert "kaboom" in res["error"]
