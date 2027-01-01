"""技能工具链测试：CRUD校验、路径穿越拦截、stale复活、60字符索引截断与归档排除。"""

from __future__ import annotations

import json
from pathlib import Path

from evobot.agent.prompt_builder import build_skills_index
from evobot.config import AppConfig
from evobot.constants import SKILL_STATE_ACTIVE, SKILL_STATE_STALE
from evobot.tools import skill_usage
from evobot.tools.registry import ToolContext, ToolRegistry
from evobot.tools.skill_manager_tool import register_skill_manage_tool
from evobot.tools.skills_tool import register_skills_read_tools


def _setup(tmp_home: Path, app_config: AppConfig) -> tuple[ToolRegistry, ToolContext, Path]:
    reg = ToolRegistry()
    register_skills_read_tools(reg)
    register_skill_manage_tool(reg)
    sdir = tmp_home / "skills"
    ctx = ToolContext(session_id="s1", home=tmp_home, config=app_config, skills_dir=sdir)
    return reg, ctx, sdir


def test_skill_crud_and_path_traversal_guard(tmp_home: Path, app_config: AppConfig) -> None:
    reg, ctx, sdir = _setup(tmp_home, app_config)

    long_desc = "Use when debugging complex PostgreSQL deadlock and lock contention issues in production clusters"
    skill_md = f"---\nname: pg-deadlock\ndescription: {long_desc}\n---\n# PG Deadlock\n1. Run pg_locks."

    created = json.loads(
        reg.dispatch("skill_manage", {"action": "create", "name": "pg-deadlock", "category": "db", "content": skill_md}, ctx)
    )
    assert created["success"] is True

    # 索引应截断描述至 60 字符
    idx = build_skills_index(sdir)
    assert "pg-deadlock:" in idx
    desc_line = [ln for ln in idx.splitlines() if "pg-deadlock:" in ln][0]
    desc_shown = desc_line.split("pg-deadlock: ", 1)[1]
    assert len(desc_shown) <= 60
    assert desc_shown.endswith("…")

    # 写入支持文件 + 路径穿越拦截
    wf_ok = json.loads(
        reg.dispatch(
            "skill_manage",
            {"action": "write_file", "name": "pg-deadlock", "file_path": "references/queries.md", "file_content": "SELECT * FROM pg_locks;"},
            ctx,
        )
    )
    assert wf_ok["success"] is True

    wf_bad = json.loads(
        reg.dispatch(
            "skill_manage",
            {"action": "write_file", "name": "pg-deadlock", "file_path": "references/../../escape.txt", "file_content": "bad"},
            ctx,
        )
    )
    assert "error" in wf_bad

    # patch 唯一替换
    patched = json.loads(
        reg.dispatch(
            "skill_manage",
            {"action": "patch", "name": "pg-deadlock", "old_string": "1. Run pg_locks.", "new_string": "1. Query pg_stat_activity."},
            ctx,
        )
    )
    assert patched["success"] is True

    # 标为 stale 后 skill_view 自动复活为 active
    skill_usage.set_state(sdir, "pg-deadlock", SKILL_STATE_STALE)
    assert skill_usage.load_usage(sdir)["pg-deadlock"]["state"] == SKILL_STATE_STALE

    viewed = json.loads(reg.dispatch("skill_view", {"name": "pg-deadlock"}, ctx))
    assert "Query pg_stat_activity" in viewed["content"]
    assert "references/queries.md" in viewed["linked_files"]
    assert skill_usage.load_usage(sdir)["pg-deadlock"]["state"] == SKILL_STATE_ACTIVE

    # delete 转为归档，不进索引，且可恢复
    archived = json.loads(reg.dispatch("skill_manage", {"action": "delete", "name": "pg-deadlock"}, ctx))
    assert archived["success"] is True
    assert archived["action"] == "archived"
    assert build_skills_index(sdir) == ""

    ok_rest, _ = skill_usage.restore_skill(sdir, "pg-deadlock")
    assert ok_rest is True
    assert "pg-deadlock:" in build_skills_index(sdir)
