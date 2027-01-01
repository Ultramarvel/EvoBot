"""session_search 工具：基于 SQLite FTS5 的跨会话历史检索（排除当前压缩血缘链）。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from evobot.tools.registry import ToolContext, ToolRegistry


def _fmt_ts(ts: float | None) -> str:
    if not ts:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def handle_session_search(args: dict[str, Any], ctx: ToolContext) -> str:
    db = ctx.session_db
    if db is None:
        return json.dumps({"error": "session database unavailable"}, ensure_ascii=False)

    query = str(args.get("query") or "").strip()
    try:
        limit = max(1, min(int(args.get("limit", 5) or 5), 20))
    except (TypeError, ValueError):
        limit = 5
    role_filter = args.get("role_filter")
    if role_filter not in ("user", "assistant"):
        role_filter = None

    excluded = db.lineage_ids(ctx.session_id)

    if not query:
        sessions = db.recent_sessions(limit=limit, exclude_session_ids=excluded)
        return json.dumps(
            {
                "mode": "recent_sessions",
                "sessions": [
                    {
                        "session_id": s["id"],
                        "title": s.get("title") or "(untitled)",
                        "started_at": _fmt_ts(s.get("started_at")),
                        "message_count": s.get("message_count", 0),
                    }
                    for s in sessions
                ],
            },
            ensure_ascii=False,
        )

    rows = db.search_messages(
        query,
        limit=limit * 4,
        exclude_session_ids=excluded,
        role_filter=role_filter,
    )
    grouped: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for row in rows:
        sid = row["session_id"]
        if sid not in grouped:
            if len(order) >= limit:
                continue
            order.append(sid)
            grouped[sid] = {
                "session_id": sid,
                "title": row.get("title") or "(untitled)",
                "started_at": _fmt_ts(row.get("started_at")),
                "matches": [],
            }
        if len(grouped[sid]["matches"]) < 3:
            grouped[sid]["matches"].append(
                {
                    "role": row["role"],
                    "snippet": row["snippet"],
                }
            )

    return json.dumps(
        {
            "mode": "search",
            "query": query,
            "fts5": db.fts5_available,
            "results": [grouped[sid] for sid in order],
        },
        ensure_ascii=False,
    )


SESSION_SEARCH_SCHEMA: dict[str, Any] = {
    "name": "session_search",
    "description": (
        "Search past conversations stored in SQLite FTS5 by keywords, or omit query to list recent "
        "past sessions. Automatically excludes the current session and its compaction lineage."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Keywords to search across past conversations."},
            "limit": {"type": "integer", "description": "Max sessions to return (default 5, max 20)."},
            "role_filter": {
                "type": "string",
                "enum": ["user", "assistant"],
                "description": "Optional filter to match only user or assistant messages.",
            },
        },
        "required": [],
    },
}


def register_session_search_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="session_search",
        toolset="session_search",
        schema=SESSION_SEARCH_SCHEMA,
        handler=handle_session_search,
    )
