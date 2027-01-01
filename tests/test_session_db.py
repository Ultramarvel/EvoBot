"""SessionDB 单元测试：FTS5 同步、查询清洗、血缘排除、LIKE 降级。"""

from __future__ import annotations

from pathlib import Path

from evobot.state.session_db import SessionDB, sanitize_fts_query


def test_sanitize_fts_query_handles_special_chars() -> None:
    assert sanitize_fts_query('"a-b" AND (c*):d^') == '"a" "b" "AND" "c" "d"'
    assert sanitize_fts_query("   ") is None
    assert sanitize_fts_query('""()') is None


def test_fts5_search_and_lineage_exclusion(tmp_home: Path) -> None:
    db = SessionDB(tmp_home / "state.db")
    assert db.fts5_available is True

    s_old = db.create_session(model="m")
    db.append_message(s_old, "user", content="How do we configure Redis sentinel failover?")
    db.append_message(s_old, "assistant", content="Set sentinel monitor quorum to 2.")
    db.append_message(s_old, "tool", content="redis sentinel noisy tool dump", tool_call_id="c1", tool_name="terminal")

    s_parent = db.create_session(model="m")
    db.append_message(s_parent, "user", content="Redis sentinel in current parent session")
    s_child = db.create_session(model="m", parent_session_id=s_parent)
    db.append_message(s_child, "user", content="Redis sentinel in current child session")

    # 特殊字符不抛 fts5 syntax error
    hits = db.search_messages('"Redis-sentinel" (quorum)', exclude_session_ids=db.lineage_ids(s_child))
    assert len(hits) == 0  # quorum 只在 assistant，redis sentinel 在 user，不在同一行

    hits2 = db.search_messages("Redis sentinel", exclude_session_ids=db.lineage_ids(s_child))
    assert len(hits2) == 1
    assert hits2[0]["session_id"] == s_old
    assert "[Redis]" in hits2[0]["snippet"] or "Redis" in hits2[0]["snippet"]

    # 确认血缘链含父子会话
    assert db.lineage_ids(s_child) == {s_parent, s_child}
    db.close()


def test_compression_ineffective_count_inherited_on_child_session(tmp_home: Path) -> None:
    db = SessionDB(tmp_home / "state.db")
    s1 = db.create_session(model="m")
    db.set_compression_ineffective_count(s1, 1)
    s2 = db.create_session(model="m", parent_session_id=s1)
    assert db.get_compression_ineffective_count(s2) == 1

    s_fresh = db.create_session(model="m")
    assert db.get_compression_ineffective_count(s_fresh) == 0
    db.close()


def test_like_fallback_when_fts5_disabled(tmp_home: Path) -> None:
    db = SessionDB(tmp_home / "state_nof.db", force_disable_fts5=True)
    assert db.fts5_available is False
    s1 = db.create_session(model="m")
    db.append_message(s1, "user", content="Deploy postgres cluster with Patroni")
    hits = db.search_messages("postgres Patroni")
    assert len(hits) == 1
    assert hits[0]["session_id"] == s1
    db.close()
