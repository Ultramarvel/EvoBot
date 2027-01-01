"""稳定前缀 System Prompt 构建器、各类工具引导文案与紧凑技能索引。"""

from __future__ import annotations

import platform
from datetime import date
from pathlib import Path

from evobot.constants import (
    AGENTS_MD_MAX_CHARS,
    SKILL_PROMPT_DESC_LIMIT,
    SKILL_STATE_ACTIVE,
    SKILL_STATE_ARCHIVED,
)
from evobot.tools import skill_usage
from evobot.tools.memory_tool import MemoryStore

DEFAULT_AGENT_IDENTITY = (
    "You are EvoBot, a self-improving AI agent. Be direct: match the length of your reply to the weight of the ask "
    "— a one-line question gets a one-line answer, and finished work gets a short report of what changed, what's "
    "verified, and what's left, never a replay of the process. No filler (\"Great question,\" \"I'd be happy to\"), "
    "no restating the request back, no re-summarizing what you already said, no narrating tool calls the user can "
    "see. Plain claims over adjectives; when unsure, say so plainly. Agree because it's right, not because the user "
    "said it. Depth is earned — give it when the user asks for detail, teaches, or the stakes demand it, not by default."
)

SESSION_SEARCH_GUIDANCE = (
    "When the user references something from a past conversation or you suspect relevant cross-session "
    "context exists, use session_search to recall it before asking them to repeat themselves."
)

SKILLS_GUIDANCE = "When you work out a non-trivial workflow, record it with skill_manage for future reuse."


def build_memory_guidance(
    memory_enabled: bool = True,
    profile_enabled: bool = True,
    *,
    skill_manage_available: bool = True,
) -> str:
    if not memory_enabled and not profile_enabled:
        return ""
    if memory_enabled:
        frame = (
            "You have persistent memory, carried across sessions and loaded "
            "into each new session's context; the memory tool's schema defines what belongs there. "
        )
    else:
        frame = (
            "You have a persistent user profile, carried across sessions and "
            "loaded into each new session's context; save durable facts about the user with the "
            "memory tool (target='user') — the built-in notes store is disabled, so never target='memory'. "
        )
    skill_routing = (
        "Skills come first: when you learn something while doing a task — a "
        "procedure, a pitfall, and the user's preferences and corrections "
        "for that kind of work — record it in the skill you used or built "
        "for the task (skill_manage), where it loads only when relevant. "
        if skill_manage_available
        else "Task-specific knowledge — procedures, pitfalls, and the user's preferences "
        "and corrections for that kind of work — belongs in skills, not in memory, "
        "even when skill writing is unavailable. "
    )
    return frame + skill_routing + (
        "Memory is the narrow exception for facts that apply to EVERY "
        "session regardless of task (who the user is, environment facts, "
        "standing conventions with no task home); it has a hard character "
        "budget, so when it fills, replace or consolidate stale entries "
        "rather than skipping the save. Write entries as declarative facts, "
        "not instructions to yourself: 'User prefers concise responses' ✓ — "
        "'Always respond concisely' ✗ (imperative phrasing gets re-read as "
        "a directive in later sessions and can override the user's current "
        "request). A fact stale within a week belongs in session history; "
        "procedures and workflows belong in skills."
    )


def _truncate_desc(desc: str, limit: int = SKILL_PROMPT_DESC_LIMIT) -> str:
    clean = " ".join((desc or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(1, limit - 1)].rstrip() + "…"


def build_skills_index(skills_dir: Path, *, desc_limit: int = SKILL_PROMPT_DESC_LIMIT) -> str:
    """构建注入 System Prompt 的紧凑技能索引（渐进式披露：仅名称 + 60 字符描述）。"""
    skills_dir = Path(skills_dir)
    if not skills_dir.exists():
        return ""

    usage = skill_usage.load_usage(skills_dir)
    items = skill_usage.discover_skills(skills_dir, include_archived=False)
    by_category: dict[str, list[tuple[str, str]]] = {}
    for item in items:
        if not item["valid"]:
            continue
        rec = usage.get(item["name"], {})
        state = rec.get("state", SKILL_STATE_ACTIVE)
        if state == SKILL_STATE_ARCHIVED:
            continue
        by_category.setdefault(item["category"], []).append(
            (item["name"], _truncate_desc(item["description"], desc_limit))
        )

    if not by_category:
        return ""

    lines: list[str] = []
    for cat in sorted(by_category):
        lines.append(f"  {cat}:")
        for name, desc in sorted(by_category[cat], key=lambda pair: pair[0]):
            lines.append(f"    - {name}: {desc}")

    return (
        "## Skills (mandatory)\n"
        "Before replying, scan the skills below. If one clearly matches or is even partially relevant "
        "to your task, load it with skill_view(name) and follow its instructions. Skills are the user's "
        "accumulated know-how; prefer them over improvising.\n"
        "<available_skills>\n"
        + "\n".join(lines)
        + "\n</available_skills>"
    )


def _load_project_agents_md(cwd: Path | None) -> str:
    if cwd is None:
        return ""
    candidate = Path(cwd) / "AGENTS.md"
    if not candidate.exists() or not candidate.is_file():
        return ""
    try:
        text = candidate.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if not text:
        return ""
    if len(text) > AGENTS_MD_MAX_CHARS:
        text = text[:AGENTS_MD_MAX_CHARS] + "\n...[AGENTS.md truncated]..."
    return f"## Project Context (AGENTS.md)\n{text}"


def build_system_prompt(
    *,
    available_tools: set[str],
    memory_store: MemoryStore | None,
    skills_dir: Path | None,
    model: str,
    memory_enabled: bool = True,
    user_profile_enabled: bool = True,
    cwd: Path | None = None,
    today: date | None = None,
) -> str:
    """按严格固定顺序构建稳定前缀 System Prompt（不含时分秒、不含随机 ID）。"""
    blocks: list[str] = [DEFAULT_AGENT_IDENTITY]

    guidance_parts: list[str] = []
    if "memory" in available_tools:
        mem_guidance = build_memory_guidance(
            memory_enabled=memory_enabled,
            profile_enabled=user_profile_enabled,
            skill_manage_available="skill_manage" in available_tools,
        )
        if mem_guidance:
            guidance_parts.append(mem_guidance)
    if "session_search" in available_tools:
        guidance_parts.append(SESSION_SEARCH_GUIDANCE)
    if "skill_manage" in available_tools:
        guidance_parts.append(SKILLS_GUIDANCE)
    if guidance_parts:
        blocks.append("\n\n".join(guidance_parts))

    if memory_store is not None:
        mem_snap = memory_store.format_for_system_prompt("memory")
        if mem_snap:
            blocks.append(mem_snap)
        user_snap = memory_store.format_for_system_prompt("user")
        if user_snap:
            blocks.append(user_snap)

    if skills_dir is not None and "skill_view" in available_tools:
        idx = build_skills_index(skills_dir)
        if idx:
            blocks.append(idx)

    agents_md = _load_project_agents_md(cwd)
    if agents_md:
        blocks.append(agents_md)

    day_str = (today or date.today()).isoformat()
    blocks.append(f"Session metadata: date={day_str} | model={model} | platform={platform.system()}")
    return "\n\n".join(blocks)
