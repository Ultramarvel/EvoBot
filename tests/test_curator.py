"""Curator 离线周期治理测试：状态流转、保护规则、首次播种、防并发认领、dry-run 与 LLM 合并。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from evobot.agent.ai_agent import create_default_registry
from evobot.agent.curator import (
    apply_automatic_transitions,
    claim_run,
    load_state,
    maybe_run_curator,
    should_run_now,
)
from evobot.agent.llm_client import FakeLLM
from evobot.config import AppConfig
from evobot.constants import SKILL_STATE_ACTIVE, SKILL_STATE_ARCHIVED, SKILL_STATE_STALE
from evobot.tools import skill_usage
from evobot.utils import atomic_json_write, atomic_write
from tests.conftest import make_response, make_tool_call


def _create_skill(
    skills_dir: Path,
    name: str,
    *,
    category: str = "general",
    created_by: str = "agent",
    days_ago: int = 0,
    use_count: int = 1,
    pinned: bool = False,
    state: str = SKILL_STATE_ACTIVE,
) -> Path:
    md = skills_dir / category / name / "SKILL.md"
    atomic_write(md, f"---\nname: {name}\ndescription: Skill {name} workflow\n---\nSteps for {name}.")
    ts = (datetime.now(timezone.utc) - timedelta(days=days_ago)).isoformat()
    usage = skill_usage.load_usage(skills_dir)
    usage[name] = {
        "created_at": ts,
        "created_by": created_by,
        "category": category,
        "state": state,
        "pinned": pinned,
        "archived_at": None,
        "use_count": use_count,
        "view_count": use_count,
        "patch_count": 0,
        "last_viewed_at": ts if use_count > 0 else None,
        "last_used_at": ts if use_count > 0 else None,
        "last_patched_at": None,
        "last_activity_at": ts if use_count > 0 else None,
    }
    atomic_json_write(skills_dir / ".usage.json", usage)
    return md


def test_automatic_transitions_and_protections(tmp_home: Path) -> None:
    sdir = tmp_home / "skills"
    now = datetime.now(timezone.utc)

    _create_skill(sdir, "becomes-stale", days_ago=15, use_count=2)
    _create_skill(sdir, "becomes-archived", days_ago=31, use_count=2)
    _create_skill(sdir, "pinned-old", days_ago=40, use_count=1, pinned=True)
    _create_skill(sdir, "user-manual-old", days_ago=40, created_by="user", use_count=1)
    _create_skill(sdir, "young-unused", days_ago=5, use_count=0)
    _create_skill(sdir, "revived-stale", days_ago=2, use_count=3, state=SKILL_STATE_STALE)

    # dry-run 不做任何磁盘变更
    dry = apply_automatic_transitions(sdir, now=now, dry_run=True)
    assert dry["counts"]["marked_stale"] == 1
    assert dry["counts"]["archived"] == 1
    assert dry["counts"]["reactivated"] == 1
    assert (sdir / "general" / "becomes-archived" / "SKILL.md").exists()

    # live 执行
    res = apply_automatic_transitions(sdir, now=now, dry_run=False)
    assert res["counts"]["marked_stale"] == 1
    assert res["counts"]["archived"] == 1
    assert res["counts"]["reactivated"] == 1

    u = skill_usage.load_usage(sdir)
    assert u["becomes-stale"]["state"] == SKILL_STATE_STALE
    assert u["becomes-archived"]["state"] == SKILL_STATE_ARCHIVED
    assert not (sdir / "general" / "becomes-archived" / "SKILL.md").exists()
    assert (sdir / ".archive" / "general" / "becomes-archived" / "SKILL.md").exists()

    # 保护规则生效
    assert u["pinned-old"]["state"] == SKILL_STATE_ACTIVE
    assert u["user-manual-old"]["state"] == SKILL_STATE_ACTIVE
    assert u["young-unused"]["state"] == SKILL_STATE_ACTIVE
    assert u["revived-stale"]["state"] == SKILL_STATE_ACTIVE

    # 归档可恢复
    ok, _ = skill_usage.restore_skill(sdir, "becomes-archived")
    assert ok is True
    assert (sdir / "general" / "becomes-archived" / "SKILL.md").exists()


def test_curator_scheduling_seeding_and_claim(tmp_home: Path, app_config: AppConfig) -> None:
    sdir = tmp_home / "skills"
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)

    # 首次无 last_run_at：只播种不运行
    due, reason = should_run_now(app_config, sdir, now=t0, idle_for_seconds=10_000)
    assert due is False and reason == "seeded_initial"
    assert load_state(sdir)["last_run_at"] is not None

    # 周期未到
    due2, reason2 = should_run_now(app_config, sdir, now=t0 + timedelta(days=3), idle_for_seconds=10_000)
    assert due2 is False and reason2 == "interval_not_elapsed"

    # 空闲不足
    due3, reason3 = should_run_now(app_config, sdir, now=t0 + timedelta(days=8), idle_for_seconds=60)
    assert due3 is False and reason3 == "not_idle_enough"

    # 满足条件
    due4, reason4 = should_run_now(app_config, sdir, now=t0 + timedelta(days=8), idle_for_seconds=7200)
    assert due4 is True and reason4 == "due"

    # 防并发认领
    assert claim_run(sdir, now_epoch=1000.0) is True
    assert claim_run(sdir, now_epoch=1100.0) is False
    assert claim_run(sdir, now_epoch=5000.0) is True  # 超过 3600s 过期可重新认领


def test_curator_llm_consolidation_merges_and_writes_report(tmp_home: Path, app_config: AppConfig) -> None:
    sdir = tmp_home / "skills"
    _create_skill(sdir, "git-workflow", category="devops", days_ago=1)
    _create_skill(sdir, "git-rebase-tip", category="devops", days_ago=1)

    llm = FakeLLM(
        [
            make_response(
                tool_calls=[
                    make_tool_call(
                        "m1",
                        "skill_manage",
                        {
                            "action": "patch",
                            "name": "git-workflow",
                            "old_string": "Steps for git-workflow.",
                            "new_string": "Steps for git-workflow.\n## Rebase\nUse --force-with-lease.",
                        },
                    ),
                    make_tool_call("m2", "skill_manage", {"action": "delete", "name": "git-rebase-tip"}),
                ]
            ),
            make_response(content="Merged git-rebase-tip into umbrella git-workflow and archived the duplicate."),
        ]
    )

    res = maybe_run_curator(
        app_config,
        client=llm,
        registry=create_default_registry(),
        skills_dir=sdir,
        force=True,
        consolidate=True,
    )
    assert res is not None
    assert "force-with-lease" in (sdir / "devops" / "git-workflow" / "SKILL.md").read_text(encoding="utf-8")
    assert not (sdir / "devops" / "git-rebase-tip" / "SKILL.md").exists()
    assert (sdir / ".archive" / "devops" / "git-rebase-tip" / "SKILL.md").exists()
    report = Path(res["report_path"])
    assert report.exists()
    report_text = report.read_text(encoding="utf-8")
    assert "## 状态流转" in report_text and "## 合并动作" in report_text
