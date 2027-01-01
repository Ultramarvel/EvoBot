"""skills_list 与 skill_view 工具：渐进式技能按需加载。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evobot.constants import (
    SKILL_STATE_ACTIVE,
    SKILL_STATE_ARCHIVED,
    SKILL_SUPPORT_DIRS,
    SKILL_VIEW_MAX_CHARS,
    get_skills_dir,
)
from evobot.tools import skill_usage
from evobot.tools.registry import ToolContext, ToolRegistry


def _resolve_skills_dir(ctx: ToolContext) -> Path:
    return ctx.skills_dir if ctx.skills_dir is not None else get_skills_dir(ctx.home)


def _list_linked_files(skill_dir: Path) -> list[str]:
    linked: list[str] = []
    for sub in SKILL_SUPPORT_DIRS:
        sub_dir = skill_dir / sub
        if sub_dir.exists() and sub_dir.is_dir():
            for p in sorted(sub_dir.rglob("*")):
                if p.is_file():
                    linked.append(p.relative_to(skill_dir).as_posix())
    return linked


def handle_skills_list(args: dict[str, Any], ctx: ToolContext) -> str:
    skills_dir = _resolve_skills_dir(ctx)
    category_filter = str(args.get("category") or "").strip() or None
    include_archived = bool(args.get("include_archived", False))

    usage = skill_usage.load_usage(skills_dir)
    items = skill_usage.discover_skills(skills_dir, include_archived=include_archived)
    rows: list[dict[str, Any]] = []
    for item in items:
        if category_filter and item["category"] != category_filter:
            continue
        rec = usage.get(item["name"], {})
        state = SKILL_STATE_ARCHIVED if item["archived"] else rec.get("state", SKILL_STATE_ACTIVE)
        if not include_archived and state == SKILL_STATE_ARCHIVED:
            continue
        rows.append(
            {
                "name": item["name"],
                "category": item["category"],
                "description": item["description"] if item["valid"] else "(invalid SKILL.md)",
                "valid": item["valid"],
                "state": state,
                "pinned": bool(rec.get("pinned", False)),
                "created_by": rec.get("created_by", "user"),
                "use_count": int(rec.get("use_count", 0) or 0),
            }
        )
    return json.dumps({"skills": rows, "count": len(rows)}, ensure_ascii=False)


def handle_skill_view(args: dict[str, Any], ctx: ToolContext) -> str:
    skills_dir = _resolve_skills_dir(ctx)
    name = str(args.get("name") or "").strip()
    if not name:
        return json.dumps({"error": "name is required"}, ensure_ascii=False)

    item = skill_usage.find_skill(skills_dir, name, include_archived=False)
    if item is None:
        return json.dumps({"error": f"skill '{name}' not found"}, ensure_ascii=False)

    skill_dir: Path = item["skill_dir"]
    file_path = str(args.get("file_path") or "").strip()
    if file_path:
        rel = Path(file_path)
        if rel.is_absolute() or ".." in rel.parts or not rel.parts or rel.parts[0] not in SKILL_SUPPORT_DIRS:
            return json.dumps(
                {
                    "error": (
                        f"file_path must be a relative path under one of {SKILL_SUPPORT_DIRS}; "
                        f"got '{file_path}'"
                    )
                },
                ensure_ascii=False,
            )
        target = (skill_dir / rel).resolve()
        if not target.is_relative_to(skill_dir.resolve()):
            return json.dumps({"error": "path traversal detected"}, ensure_ascii=False)
        if not target.exists() or not target.is_file():
            return json.dumps({"error": f"support file not found: {file_path}"}, ensure_ascii=False)
        content = target.read_text(encoding="utf-8", errors="replace")
    else:
        content = item["path"].read_text(encoding="utf-8", errors="replace")

    truncated = False
    if len(content) > SKILL_VIEW_MAX_CHARS:
        content = (
            content[:SKILL_VIEW_MAX_CHARS]
            + f"\n...[truncated at {SKILL_VIEW_MAX_CHARS} chars; use file_path to read linked files]..."
        )
        truncated = True

    skill_usage.bump_view(skills_dir, item["name"])
    return json.dumps(
        {
            "name": item["name"],
            "category": item["category"],
            "file_path": file_path or "SKILL.md",
            "truncated": truncated,
            "content": content,
            "linked_files": _list_linked_files(skill_dir),
        },
        ensure_ascii=False,
    )


SKILLS_LIST_SCHEMA: dict[str, Any] = {
    "name": "skills_list",
    "description": "List available skills (live state from disk) with name, category, description, and lifecycle state.",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {"type": "string", "description": "Optional category filter."},
            "include_archived": {"type": "boolean", "description": "Include archived skills (default false)."},
        },
        "required": [],
    },
}

SKILL_VIEW_SCHEMA: dict[str, Any] = {
    "name": "skill_view",
    "description": (
        "Load the full SKILL.md instructions for a skill by name, or read one of its supporting "
        "files under references/, templates/, or scripts/."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Skill name (or category/name)."},
            "file_path": {
                "type": "string",
                "description": "Optional relative path under references/, templates/, or scripts/.",
            },
        },
        "required": ["name"],
    },
}


def register_skills_read_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="skills_list",
        toolset="skills",
        schema=SKILLS_LIST_SCHEMA,
        handler=handle_skills_list,
    )
    registry.register(
        name="skill_view",
        toolset="skills",
        schema=SKILL_VIEW_SCHEMA,
        handler=handle_skill_view,
    )
