"""后台记忆与技能审查：turn 结束后异步派生守护线程 fork Agent，共享前缀缓存与分发侧白名单。"""

from __future__ import annotations

import atexit
import copy
import json
import logging
import threading
from typing import TYPE_CHECKING, Any

from evobot.constants import REVIEW_JOIN_TIMEOUT_SECONDS, REVIEW_MAX_ITERATIONS

if TYPE_CHECKING:
    from evobot.agent.ai_agent import EvoBot

logger = logging.getLogger(__name__)

REVIEW_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"memory", "skill_manage", "skill_view", "skills_list"}
)

_MEMORY_ROUTING_BLOCK = (
    "two bounded stores — target='user' (USER.md: who the user is, standing preferences across ALL tasks) "
    "and target='memory' (MEMORY.md: environment facts, tool quirks, project conventions, config gotchas).\n\n"
    "One fact goes to ONE store, never both. Save only facts GROUNDED in this conversation — a user message "
    "or tool result you can point to. Never infer traits or turn a one-off request into a standing preference "
    "unless the user marked it general ('always', 'from now on', 'remember'). Write declarative facts, not "
    "imperative directives. If unsure, leave it out.\n\n"
)

_MEMORY_REVIEW_PROMPT = (
    "Review the conversation above and consider saving to memory if appropriate.\n\n"
    "Memory has " + _MEMORY_ROUTING_BLOCK +
    "If something stands out, save it once, in the right store, using the memory tool with the "
    "matching target. If nothing is worth saving, just say 'Nothing to save.' and stop."
)

_LESSON_LAYER_BLOCK = (
    "What a skill IS: class-level instructions for doing a kind of task efficiently and correctly — "
    "procedure first (concrete commands, tool calls, order, decision points), pitfalls attached as "
    "imperative rules + one clause of WHY (never incident narration, PR/issue numbers, or dates). "
    "The same lesson learned twice is ONE rule; fix wrong lines in place rather than appending 'UPDATE:'. "
    "Do not duplicate repo AGENTS.md or tool schemas. Always-on rules live in SKILL.md; topical depth "
    "lives in references/<topic>.md (never per-session files).\n\n"
)

_DO_NOT_CAPTURE_BLOCK = (
    "Do NOT save as a skill:\n"
    "  - Environment-dependent failures (missing binaries, 'command not found', unconfigured credentials).\n"
    "  - Negative claims about tools ('X tool is broken', 'cannot use Y').\n"
    "  - Session-specific transient errors that resolved on retry.\n"
    "  - One-off task narratives ('summarize today's report').\n"
    "  - Unresolved failures where no working method was validated.\n\n"
)

_SKILL_REVIEW_PROMPT = (
    "Review the conversation above and update the skill library. Be ACTIVE — capture genuinely reusable "
    "workflows, user corrections, and pitfalls. Target CLASS-LEVEL skills, not narrow one-session notes.\n\n"
    + _LESSON_LAYER_BLOCK
    + "Preference order (pick the earliest that fits):\n"
    "  1. UPDATE A CURRENTLY-LOADED SKILL: if a skill loaded via skill_view covers this area, re-read it "
    "with skill_view and patch it.\n"
    "  2. UPDATE AN EXISTING UMBRELLA (via skills_list + skill_view): patch an existing class-level skill.\n"
    "  3. ADD A SUPPORT FILE under an existing umbrella via skill_manage(action='write_file') under "
    "references/, templates/, or scripts/.\n"
    "  4. CREATE A NEW CLASS-LEVEL SKILL via skill_manage(action='create') only if no existing skill fits.\n\n"
    + "Read-before-write: before patching or editing an existing skill, call skill_view(name) first.\n\n"
    + _DO_NOT_CAPTURE_BLOCK
    + "If nothing reusable emerged, just say 'Nothing to save.' and stop."
)

_COMBINED_REVIEW_PROMPT = (
    "Review the conversation above and update two things:\n\n"
    "**Memory**: " + _MEMORY_ROUTING_BLOCK +
    "**Skills**: procedures, workflows, and task-specific preferences belong in skills, NOT memory. "
    "Memory is only for cross-cutting facts with no task home — never duplicate a fact in both.\n\n"
    + _LESSON_LAYER_BLOCK
    + "Preference order for skills:\n"
    "  1. Patch a currently-loaded skill (call skill_view first).\n"
    "  2. Patch an existing class-level umbrella (skills_list + skill_view).\n"
    "  3. Add a topical support file under references/, templates/, or scripts/.\n"
    "  4. Create a new class-level skill only if none fits.\n\n"
    + _DO_NOT_CAPTURE_BLOCK
    + "If nothing is worth saving in either store, just say 'Nothing to save.' and stop."
)

_ACTIVE_THREADS: list[threading.Thread] = []
_ACTIVE_THREADS_LOCK = threading.Lock()


def _wait_active_reviews_on_exit() -> None:
    with _ACTIVE_THREADS_LOCK:
        threads = [t for t in _ACTIVE_THREADS if t.is_alive()]
    for t in threads:
        t.join(timeout=REVIEW_JOIN_TIMEOUT_SECONDS)


atexit.register(_wait_active_reviews_on_exit)


def decide_reviews(agent: EvoBot) -> tuple[bool, bool]:
    """判断本 turn 结束时是否触发后台记忆/技能审查，并在触发时清零对应计数器。"""
    review_memory = (
        agent._memory_nudge_interval > 0
        and agent._turns_since_memory >= agent._memory_nudge_interval
        and "memory" in agent.valid_tool_names
    )
    if review_memory:
        agent._turns_since_memory = 0

    review_skills = (
        agent._skill_nudge_interval > 0
        and agent._iters_since_skill >= agent._skill_nudge_interval
        and "skill_manage" in agent.valid_tool_names
    )
    if review_skills:
        agent._iters_since_skill = 0

    return review_memory, review_skills


def _select_prompt(review_memory: bool, review_skills: bool) -> str:
    if review_memory and review_skills:
        return _COMBINED_REVIEW_PROMPT
    if review_skills:
        return _SKILL_REVIEW_PROMPT
    return _MEMORY_REVIEW_PROMPT


def _summarize_writes(events: list[tuple[str, dict[str, Any], str]]) -> str | None:
    notes: list[str] = []
    for name, args, raw_result in events:
        if name not in ("skill_manage", "memory"):
            continue
        try:
            data = json.loads(raw_result)
        except json.JSONDecodeError:
            continue
        if not data.get("success"):
            continue
        if name == "skill_manage":
            act = data.get("action", args.get("action", "update"))
            sname = data.get("name", args.get("name", "?"))
            notes.append(f"技能({act}): {sname}")
        elif name == "memory":
            act = data.get("action", args.get("action", "update"))
            tgt = data.get("target", args.get("target", "memory"))
            notes.append(f"记忆({act}/{tgt})")
    if not notes:
        return None
    return "💾 后台审查：" + "，".join(notes)


def spawn_background_review(
    agent: EvoBot,
    messages_snapshot: list[dict[str, Any]],
    *,
    review_memory: bool,
    review_skills: bool,
) -> threading.Thread | None:
    """在守护线程中派生审查 fork Agent（复用主会话缓存的 system prompt，不触碰主会话消息）。"""
    if not (review_memory or review_skills) or agent.is_fork:
        return None

    prompt = _select_prompt(review_memory, review_skills)
    snapshot_copy = copy.deepcopy(messages_snapshot)
    cached_sp = agent._cached_system_prompt

    def _run() -> None:
        from evobot.agent.ai_agent import EvoBot

        write_events: list[tuple[str, dict[str, Any], str]] = []

        def _on_tool_result(tool_name: str, tool_args: dict[str, Any], result_str: str) -> None:
            write_events.append((tool_name, tool_args, result_str))

        try:
            aux_cfg = agent.config.auxiliary.for_task("review")
            aux_task = "review" if (aux_cfg.model or aux_cfg.base_url) else None
            fork = EvoBot(
                config=agent.config,
                client=agent.client,
                registry=agent.registry,
                db=None,  # 后台审查不写入会话数据库
                memory_store=agent.memory_store,
                skills_dir=agent.skills_dir,
                allowed_tools=set(REVIEW_ALLOWED_TOOLS),
                quiet=True,
                is_fork=True,
                background_review=True,
                max_iterations=REVIEW_MAX_ITERATIONS,
                cached_system_prompt=cached_sp,  # 共享父前缀缓存
                aux_task=aux_task,
                cwd=agent.cwd,
                on_tool_result=_on_tool_result,
            )
            fork.messages = snapshot_copy
            fork.run_conversation(prompt)
            summary = _summarize_writes(write_events)
            if summary:
                agent.push_notification(summary)
        except Exception:
            logger.exception("Background review fork failed")

    thread = threading.Thread(target=_run, daemon=True, name="evobot-bg-review")
    with _ACTIVE_THREADS_LOCK:
        _ACTIVE_THREADS[:] = [t for t in _ACTIVE_THREADS if t.is_alive()]
        _ACTIVE_THREADS.append(thread)
    agent._bg_review_thread = thread
    thread.start()
    return thread
