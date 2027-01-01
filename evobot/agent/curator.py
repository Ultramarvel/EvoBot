"""Curator 离线周期技能治理：空闲触发、确定性活跃度状态流转、可选 LLM 伞形合并与报告生成。"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from evobot.config import AppConfig
from evobot.constants import (
    CURATOR_CLAIM_STALE_SECONDS,
    CURATOR_DEFAULT_ARCHIVE_AFTER_DAYS,
    CURATOR_DEFAULT_CONSOLIDATE,
    CURATOR_DEFAULT_INTERVAL_HOURS,
    CURATOR_DEFAULT_MIN_IDLE_HOURS,
    CURATOR_DEFAULT_STALE_AFTER_DAYS,
    CURATOR_MAX_ITERATIONS,
    SKILL_PROMPT_DESC_LIMIT,
    SKILL_STATE_ACTIVE,
    SKILL_STATE_ARCHIVED,
    SKILL_STATE_STALE,
    get_skills_dir,
)
from evobot.tools import skill_usage
from evobot.utils import atomic_json_write, atomic_write, file_lock, now_iso, parse_iso

if TYPE_CHECKING:
    from evobot.agent.llm_client import LLMClient
    from evobot.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

_CURATOR_LOCK = threading.Lock()

CURATOR_DRY_RUN_BANNER = (
    "==============================================================\n"
    "DRY-RUN — REPORT ONLY. DO NOT MUTATE THE SKILL LIBRARY.\n"
    "==============================================================\n"
    "This is a PREVIEW pass. Do NOT call skill_manage. You may read with skills_list and skill_view.\n"
    "Describe the exact umbrella consolidations and archive actions you WOULD take.\n"
    "=============================================================="
)

CURATOR_REVIEW_PROMPT = (
    "You are running as EvoBot's background skill CURATOR. This is an UMBRELLA-BUILDING consolidation "
    "pass, not a passive audit.\n\n"
    "The goal of the skill library is a collection of CLASS-LEVEL INSTRUCTIONS AND EXPERIENTIAL "
    "KNOWLEDGE. Hundreds of narrow one-session skills are a FAILURE — an agent matches on descriptions "
    "(the system prompt skill index shows {desc_limit} chars of each description; keep the trigger class "
    "inside that window). One broad umbrella skill with labeled subsections beats five narrow siblings.\n\n"
    "Hard rules — do not violate:\n"
    "1. Only touch curator-managed candidate skills listed below.\n"
    "2. NEVER physically delete any skill. Calling skill_manage(action='delete') archives it recoverably "
    "under skills/.archive/.\n"
    "3. NEVER modify pinned skills.\n"
    "4. Judge overlap by CONTENT, not use_count. Distill absorbed siblings into crisp rules (imperative + "
    "one clause of why) inside the umbrella skill via skill_manage(action='patch'), then archive each "
    "absorbed sibling via skill_manage(action='delete').\n\n"
    "Inspect overlapping skills with skill_view before editing. End with a concise Markdown summary of "
    "all consolidations made (or recommended in dry-run)."
)

_CURATOR_SYSTEM_PROMPT = (
    "You are EvoBot's offline Skill Curator. Your sole responsibility is maintaining a clean, "
    "class-level skill library by consolidating overlapping agent-created skills into umbrella skills "
    "and archiving absorbed duplicates. Never touch pinned skills."
)


def _state_file(skills_dir: Path) -> Path:
    return Path(skills_dir) / ".curator_state"


def _state_lock_path(skills_dir: Path) -> Path:
    return Path(skills_dir) / ".curator.lock"


def _reports_dir(skills_dir: Path) -> Path:
    return Path(skills_dir) / ".curator_reports"


def _default_state() -> dict[str, Any]:
    return {
        "last_run_at": None,
        "last_run_duration_seconds": None,
        "last_run_summary": None,
        "last_run_summary_shown_at": None,
        "last_report_path": None,
        "paused": False,
        "run_count": 0,
        "_claim_ts": None,
    }


def load_state(skills_dir: Path) -> dict[str, Any]:
    base = _default_state()
    path = _state_file(skills_dir)
    if not path.exists():
        return base
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("Failed to read curator state: %s", exc)
        return base
    if isinstance(data, dict):
        for k, v in data.items():
            if k in base or k.startswith("_"):
                base[k] = v
    return base


def save_state(skills_dir: Path, state: dict[str, Any]) -> None:
    atomic_json_write(_state_file(skills_dir), state)


def set_paused(skills_dir: Path, paused: bool) -> dict[str, Any]:
    with file_lock(_state_lock_path(skills_dir), thread_lock=_CURATOR_LOCK):
        state = load_state(skills_dir)
        state["paused"] = bool(paused)
        save_state(skills_dir, state)
        return state


def claim_run(skills_dir: Path, *, now_epoch: float | None = None) -> bool:
    """尝试原子认领本轮治理执行权；若已有未过期的活跃认领则返回 False。"""
    now_ts = time.time() if now_epoch is None else now_epoch
    with file_lock(_state_lock_path(skills_dir), thread_lock=_CURATOR_LOCK):
        state = load_state(skills_dir)
        existing = state.get("_claim_ts")
        if isinstance(existing, (int, float)) and (now_ts - float(existing)) < CURATOR_CLAIM_STALE_SECONDS:
            return False
        state["_claim_ts"] = now_ts
        save_state(skills_dir, state)
        return True


def release_claim(skills_dir: Path) -> None:
    with file_lock(_state_lock_path(skills_dir), thread_lock=_CURATOR_LOCK):
        state = load_state(skills_dir)
        state["_claim_ts"] = None
        save_state(skills_dir, state)


def should_run_now(
    config: AppConfig,
    skills_dir: Path,
    *,
    now: datetime | None = None,
    idle_for_seconds: float | None = None,
) -> tuple[bool, str]:
    """检查是否满足空闲周期触发条件；首次无 last_run_at 时自动播种并跳过。"""
    cur_cfg = config.curator
    if not cur_cfg.enabled:
        return False, "disabled"

    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    with file_lock(_state_lock_path(skills_dir), thread_lock=_CURATOR_LOCK):
        state = load_state(skills_dir)
        if state.get("paused"):
            return False, "paused"

        min_idle_s = float(cur_cfg.min_idle_hours or CURATOR_DEFAULT_MIN_IDLE_HOURS) * 3600.0
        if idle_for_seconds is not None and idle_for_seconds < min_idle_s:
            return False, "not_idle_enough"

        last_dt = parse_iso(state.get("last_run_at"))
        if last_dt is None:
            # 首次运行：仅播种基线时间，避免刚初始化就归档技能
            state["last_run_at"] = now_dt.isoformat()
            save_state(skills_dir, state)
            return False, "seeded_initial"

        interval_h = float(cur_cfg.interval_hours or CURATOR_DEFAULT_INTERVAL_HOURS)
        if (now_dt - last_dt) < timedelta(hours=interval_h):
            return False, "interval_not_elapsed"

    return True, "due"


def apply_automatic_transitions(
    skills_dir: Path,
    *,
    stale_after_days: int = CURATOR_DEFAULT_STALE_AFTER_DAYS,
    archive_after_days: int = CURATOR_DEFAULT_ARCHIVE_AFTER_DAYS,
    now: datetime | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """确定性生命周期状态流转（active <-> stale -> archived）。"""
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    stale_cutoff = now_dt - timedelta(days=int(stale_after_days))
    archive_cutoff = now_dt - timedelta(days=int(archive_after_days))

    counts: dict[str, int] = {
        "marked_stale": 0,
        "archived": 0,
        "reactivated": 0,
        "checked": 0,
        "seeded": 0,
    }
    actions: list[dict[str, str]] = []

    for row in skill_usage.curated_report(skills_dir):
        counts["checked"] += 1
        name = row["name"]
        if row.get("pinned"):
            continue
        if not row.get("_persisted", True):
            if not dry_run:
                skill_usage.seed_record_if_missing(skills_dir, name, created_by="agent")
            counts["seeded"] += 1
            actions.append({"skill": name, "transition": "seeded"})
            continue

        anchor = parse_iso(row.get("last_activity_at")) or parse_iso(row.get("created_at")) or now_dt
        current = row.get("state", SKILL_STATE_ACTIVE)
        use_count = int(row.get("use_count", 0) or 0)

        # use_count == 0 属于“缺乏证据”，不等于陈旧；年轻技能绝不归档
        if use_count == 0 and anchor > stale_cutoff:
            if current == SKILL_STATE_STALE:
                if not dry_run:
                    skill_usage.set_state(skills_dir, name, SKILL_STATE_ACTIVE)
                counts["reactivated"] += 1
                actions.append({"skill": name, "transition": "stale -> active"})
            continue

        if anchor <= archive_cutoff and current != SKILL_STATE_ARCHIVED:
            ok = True
            if not dry_run:
                ok, _ = skill_usage.archive_skill(skills_dir, name)
            if ok:
                counts["archived"] += 1
                actions.append({"skill": name, "transition": f"{current} -> archived"})
        elif anchor <= stale_cutoff and current == SKILL_STATE_ACTIVE:
            if not dry_run:
                skill_usage.set_state(skills_dir, name, SKILL_STATE_STALE)
            counts["marked_stale"] += 1
            actions.append({"skill": name, "transition": "active -> stale"})
        elif anchor > stale_cutoff and current == SKILL_STATE_STALE:
            if not dry_run:
                skill_usage.set_state(skills_dir, name, SKILL_STATE_ACTIVE)
            counts["reactivated"] += 1
            actions.append({"skill": name, "transition": "stale -> active"})

    return {"counts": counts, "actions": actions, "dry_run": dry_run}


def run_curator_review(
    *,
    config: AppConfig,
    client: LLMClient,
    registry: ToolRegistry,
    skills_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """可选 LLM 伞形合并阶段：独立 fork Agent，绝不触碰主会话 Prompt Cache。"""
    from evobot.agent.ai_agent import EvoBot

    candidates = [
        {
            "name": row["name"],
            "category": row["category"],
            "description": row["description"],
            "state": row["state"],
            "use_count": row["use_count"],
            "created_at": row["created_at"],
            "last_activity_at": row["last_activity_at"],
        }
        for row in skill_usage.curated_report(skills_dir)
        if not row.get("pinned") and row.get("state") != SKILL_STATE_ARCHIVED
    ]

    if not candidates:
        return {"ran": False, "model_summary": "No eligible curator-managed skills to consolidate.", "tool_actions": []}

    tool_actions: list[dict[str, Any]] = []

    def _on_tool_result(tool_name: str, tool_args: dict[str, Any], raw_res: str) -> None:
        if tool_name == "skill_manage":
            tool_actions.append({"tool": tool_name, "args": tool_args, "result": raw_res})

    allowed = {"skills_list", "skill_view"} if dry_run else {"skills_list", "skill_view", "skill_manage"}
    banner = f"{CURATOR_DRY_RUN_BANNER}\n\n" if dry_run else ""
    prompt = (
        banner
        + CURATOR_REVIEW_PROMPT.format(desc_limit=SKILL_PROMPT_DESC_LIMIT)
        + "\n\nCurator-managed candidate skills:\n```json\n"
        + json.dumps(candidates, ensure_ascii=False, indent=2)
        + "\n```"
    )

    aux_cfg = config.auxiliary.for_task("curator")
    aux_task = "curator" if (aux_cfg.model or aux_cfg.base_url) else None

    fork = EvoBot(
        config=config,
        client=client,
        registry=registry,
        db=None,
        memory_store=None,
        skills_dir=skills_dir,
        allowed_tools=allowed,
        quiet=True,
        is_fork=True,
        curator_mode=True,
        max_iterations=CURATOR_MAX_ITERATIONS,
        cached_system_prompt=_CURATOR_SYSTEM_PROMPT,
        aux_task=aux_task,
        on_tool_result=_on_tool_result,
    )
    turn = fork.run_conversation(prompt)
    return {
        "ran": True,
        "model_summary": turn.final_text or "",
        "tool_actions": tool_actions,
        "candidate_count": len(candidates),
    }


def _write_report(
    skills_dir: Path,
    *,
    now_dt: datetime,
    dry_run: bool,
    transitions: dict[str, Any],
    consolidation: dict[str, Any] | None,
    duration_s: float,
) -> Path:
    rdir = _reports_dir(skills_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ts_name = now_dt.strftime("%Y%m%d-%H%M%S")
    path = rdir / f"{ts_name}{'-dryrun' if dry_run else ''}.md"

    c = transitions["counts"]
    action_lines = [
        f"- `{a['skill']}`: {a['transition']}" for a in transitions.get("actions", [])
    ] or ["- 无状态变更"]

    cons_lines: list[str] = []
    if consolidation and consolidation.get("tool_actions"):
        for act in consolidation["tool_actions"]:
            args = act.get("args") or {}
            cons_lines.append(f"- `skill_manage(action={args.get('action')}, name={args.get('name')})`")
    else:
        cons_lines.append("- 无合并写操作")

    model_summary = (consolidation or {}).get("model_summary") or "未启用 LLM 合并阶段。"
    content = (
        f"# Curator 治理报告 ({now_dt.isoformat()})\n\n"
        f"## 概览\n"
        f"- 模式: {'DRY-RUN (仅预览)' if dry_run else 'LIVE'}\n"
        f"- 耗时: {duration_s:.2f}s\n"
        f"- 检查技能数: {c['checked']} | 标记陈旧: {c['marked_stale']} | 归档: {c['archived']} | "
        f"复活: {c['reactivated']} | 播种: {c['seeded']}\n\n"
        f"## 状态流转\n"
        + "\n".join(action_lines)
        + "\n\n## 合并动作\n"
        + "\n".join(cons_lines)
        + "\n\n## 模型总结\n"
        + model_summary.strip()
        + "\n"
    )
    atomic_write(path, content)
    return path


def maybe_run_curator(
    config: AppConfig,
    *,
    client: LLMClient | None = None,
    registry: ToolRegistry | None = None,
    skills_dir: Path | None = None,
    idle_for_seconds: float | None = None,
    force: bool = False,
    dry_run: bool = False,
    consolidate: bool | None = None,
    on_summary: Callable[[str], None] | None = None,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """空闲周期触发入口（或由 CLI --force 手动执行）。"""
    sdir = Path(skills_dir) if skills_dir is not None else get_skills_dir(config.home)
    sdir.mkdir(parents=True, exist_ok=True)
    now_dt = now or datetime.now(timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)

    if not force:
        due, reason = should_run_now(config, sdir, now=now_dt, idle_for_seconds=idle_for_seconds)
        if not due:
            logger.debug("Curator skipped: %s", reason)
            return None

    if not claim_run(sdir, now_epoch=now_dt.timestamp()):
        logger.debug("Curator skipped: already claimed by another worker")
        return None

    t0 = time.monotonic()
    try:
        transitions = apply_automatic_transitions(
            sdir,
            stale_after_days=config.curator.stale_after_days,
            archive_after_days=config.curator.archive_after_days,
            now=now_dt,
            dry_run=dry_run,
        )

        do_consolidate = config.curator.consolidate if consolidate is None else bool(consolidate)
        consolidation: dict[str, Any] | None = None
        if do_consolidate:
            if client is None or registry is None:
                logger.warning("Curator consolidate requested but client/registry missing; skipping LLM pass")
            else:
                consolidation = run_curator_review(
                    config=config,
                    client=client,
                    registry=registry,
                    skills_dir=sdir,
                    dry_run=dry_run,
                )

        duration = time.monotonic() - t0
        report_path = _write_report(
            sdir,
            now_dt=now_dt,
            dry_run=dry_run,
            transitions=transitions,
            consolidation=consolidation,
            duration_s=duration,
        )

        c = transitions["counts"]
        summary_line = (
            f"Curator({'dry-run' if dry_run else 'live'}): checked={c['checked']}, "
            f"stale={c['marked_stale']}, archived={c['archived']}, reactivated={c['reactivated']}"
        )
        if not dry_run:
            with file_lock(_state_lock_path(sdir), thread_lock=_CURATOR_LOCK):
                state = load_state(sdir)
                state["last_run_at"] = now_dt.isoformat()
                state["last_run_duration_seconds"] = round(duration, 3)
                state["last_run_summary"] = summary_line
                state["last_report_path"] = str(report_path)
                state["run_count"] = int(state.get("run_count", 0) or 0) + 1
                state["_claim_ts"] = None
                save_state(sdir, state)
        else:
            release_claim(sdir)

        if on_summary:
            on_summary(summary_line)

        return {
            "summary": summary_line,
            "transitions": transitions,
            "consolidation": consolidation,
            "report_path": str(report_path),
            "duration_seconds": duration,
            "dry_run": dry_run,
        }
    except Exception:
        release_claim(sdir)
        raise
