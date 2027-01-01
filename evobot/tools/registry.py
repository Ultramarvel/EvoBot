"""工具注册表与分发侧白名单守卫。"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from evobot.agent.ai_agent import evobot
    from evobot.config import AppConfig
    from evobot.state.session_db import SessionDB
    from evobot.tools.memory_tool import MemoryStore

logger = logging.getLogger(__name__)


@dataclass
class ToolContext:
    session_id: str
    home: Path
    config: AppConfig
    memory_store: MemoryStore | None = None
    session_db: SessionDB | None = None
    skills_dir: Path | None = None
    agent: evobot | None = None
    background_review: bool = False
    curator_mode: bool = False
    cwd: Path = field(default_factory=Path.cwd)


@dataclass
class ToolEntry:
    name: str
    toolset: str
    schema: dict[str, Any]  # OpenAI function schema (不含外层 {"type": "function"})
    handler: Callable[[dict[str, Any], ToolContext], str]
    check_fn: Callable[[], bool] | None = None

    def is_available(self) -> bool:
        if self.check_fn is None:
            return True
        try:
            return bool(self.check_fn())
        except Exception:
            return False


class ToolRegistry:
    """统一管理所有工具定义、确定性排序的 schema 导出，以及分发侧白名单。"""

    def __init__(self) -> None:
        self._entries: dict[str, ToolEntry] = {}

    def register(
        self,
        *,
        name: str,
        toolset: str,
        schema: dict[str, Any],
        handler: Callable[[dict[str, Any], ToolContext], str],
        check_fn: Callable[[], bool] | None = None,
    ) -> None:
        self._entries[name] = ToolEntry(
            name=name,
            toolset=toolset,
            schema=schema,
            handler=handler,
            check_fn=check_fn,
        )

    def has(self, name: str) -> bool:
        return name in self._entries

    def available_names(
        self,
        enabled: set[str] | None = None,
        allowed: set[str] | None = None,
    ) -> list[str]:
        names: list[str] = []
        for name in sorted(self._entries):
            if enabled is not None and name not in enabled:
                continue
            if allowed is not None and name not in allowed:
                continue
            if self._entries[name].is_available():
                names.append(name)
        return names

    def get_tool_schemas(
        self,
        enabled: set[str] | None = None,
        allowed: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """返回按工具名升序排列的 OpenAI function tool schemas，保证前缀缓存稳定。"""
        schemas: list[dict[str, Any]] = []
        for name in self.available_names(enabled=enabled, allowed=allowed):
            entry = self._entries[name]
            schemas.append({"type": "function", "function": entry.schema})
        return schemas

    def dispatch(
        self,
        name: str,
        args: dict[str, Any] | str | None,
        ctx: ToolContext,
        allowed: set[str] | None = None,
    ) -> str:
        """分发工具调用；严格在分发侧校验白名单，并将任何异常转为 JSON 错误。"""
        if allowed is not None and name not in allowed:
            return json.dumps(
                {"error": f"tool '{name}' not permitted in this context"},
                ensure_ascii=False,
            )

        entry = self._entries.get(name)
        if entry is None:
            return json.dumps({"error": f"unknown tool '{name}'"}, ensure_ascii=False)
        if not entry.is_available():
            return json.dumps({"error": f"tool '{name}' is currently unavailable"}, ensure_ascii=False)

        parsed_args: dict[str, Any]
        if args is None:
            parsed_args = {}
        elif isinstance(args, str):
            text = args.strip()
            if not text:
                parsed_args = {}
            else:
                try:
                    loaded = json.loads(text)
                    parsed_args = loaded if isinstance(loaded, dict) else {"value": loaded}
                except json.JSONDecodeError as exc:
                    return json.dumps(
                        {"error": f"invalid JSON arguments for tool '{name}': {exc}"},
                        ensure_ascii=False,
                    )
        elif isinstance(args, dict):
            parsed_args = args
        else:
            return json.dumps(
                {"error": f"invalid arguments type for tool '{name}': {type(args).__name__}"},
                ensure_ascii=False,
            )

        try:
            result = entry.handler(parsed_args, ctx)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            logger.exception("Tool '%s' raised an exception", name)
            return json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
