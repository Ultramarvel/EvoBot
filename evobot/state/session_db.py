"""SQLite WAL 会话存储与 FTS5 跨会话全文检索。"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_BASE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
  id TEXT PRIMARY KEY,
  source TEXT NOT NULL DEFAULT 'cli',
  model TEXT,
  system_prompt TEXT,
  parent_session_id TEXT REFERENCES sessions(id),
  started_at REAL NOT NULL,
  ended_at REAL,
  end_reason TEXT,
  title TEXT,
  message_count INTEGER DEFAULT 0,
  tool_call_count INTEGER DEFAULT 0,
  compression_ineffective_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id TEXT NOT NULL REFERENCES sessions(id),
  role TEXT NOT NULL,
  content TEXT,
  tool_call_id TEXT,
  tool_calls TEXT,
  tool_name TEXT,
  timestamp REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
"""

_FTS_SCHEMA_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
  content,
  content='messages',
  content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages
WHEN new.role IN ('user', 'assistant') AND new.content IS NOT NULL
BEGIN
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages
WHEN old.role IN ('user', 'assistant') AND old.content IS NOT NULL
BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE ON messages
BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content)
  SELECT 'delete', old.id, old.content
  WHERE old.role IN ('user', 'assistant') AND old.content IS NOT NULL;
  INSERT INTO messages_fts(rowid, content)
  SELECT new.id, new.content
  WHERE new.role IN ('user', 'assistant') AND new.content IS NOT NULL;
END;
"""

_FTS_SPECIAL_RE = re.compile(r'["()*:^+\-<>~{}[\]|\\]+')


def sanitize_fts_query(query: str) -> str | None:
    """将用户输入安全清洗为 FTS5 查询字符串（每词双引号包裹，隐式 AND）。"""
    if not query or not isinstance(query, str):
        return None
    cleaned = _FTS_SPECIAL_RE.sub(" ", query)
    tokens = [tok for tok in cleaned.split() if tok]
    if not tokens:
        return None
    return " ".join(f'"{tok}"' for tok in tokens)


class SessionDB:
    """线程安全的 SQLite 会话库，带 FTS5 探针与 LIKE 降级。"""

    def __init__(self, db_path: Path | str, *, force_disable_fts5: bool = False) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._fts5_available = False
        self._init_schema(force_disable_fts5=force_disable_fts5)

    def _probe_fts5(self) -> bool:
        try:
            self._conn.execute("CREATE VIRTUAL TABLE temp._la_fts5_probe USING fts5(x)")
            self._conn.execute("DROP TABLE temp._la_fts5_probe")
            return True
        except sqlite3.OperationalError as exc:
            logger.warning("SQLite FTS5 unavailable (%s); falling back to LIKE search", exc)
            return False

    def _init_schema(self, *, force_disable_fts5: bool = False) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_BASE_SCHEMA_SQL)
            if not force_disable_fts5 and self._probe_fts5():
                self._conn.executescript(_FTS_SCHEMA_SQL)
                self._fts5_available = True
            else:
                if force_disable_fts5:
                    logger.warning("FTS5 explicitly disabled; falling back to LIKE search")
                self._fts5_available = False
            self._conn.commit()

    @property
    def fts5_available(self) -> bool:
        return self._fts5_available

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        *,
        session_id: str | None = None,
        source: str = "cli",
        model: str | None = None,
        parent_session_id: str | None = None,
        title: str | None = None,
    ) -> str:
        sid = session_id or uuid.uuid4().hex[:16]
        now = time.time()
        inherited_ineffective = 0
        with self._lock:
            if parent_session_id:
                row = self._conn.execute(
                    "SELECT compression_ineffective_count FROM sessions WHERE id = ?",
                    (parent_session_id,),
                ).fetchone()
                if row is not None:
                    inherited_ineffective = int(row["compression_ineffective_count"] or 0)
            self._conn.execute(
                """
                INSERT INTO sessions (
                  id, source, model, parent_session_id, started_at, title, compression_ineffective_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, source, model, parent_session_id, now, title, inherited_ineffective),
            )
            self._conn.commit()
        return sid

    def end_session(self, session_id: str, reason: str = "exit") -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?",
                (time.time(), reason, session_id),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
            return dict(row) if row is not None else None

    def set_system_prompt(self, session_id: str, prompt: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET system_prompt = ? WHERE id = ?",
                (prompt, session_id),
            )
            self._conn.commit()

    def get_system_prompt(self, session_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT system_prompt FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                return None
            return row["system_prompt"]

    def get_compression_ineffective_count(self, session_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT compression_ineffective_count FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            return int(row["compression_ineffective_count"] or 0) if row is not None else 0

    def set_compression_ineffective_count(self, session_id: str, count: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET compression_ineffective_count = ? WHERE id = ?",
                (int(count), session_id),
            )
            self._conn.commit()

    def append_message(
        self,
        session_id: str,
        role: str,
        *,
        content: str | None = None,
        tool_call_id: str | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_name: str | None = None,
    ) -> int:
        now = time.time()
        tc_json = json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None
        tc_inc = len(tool_calls) if tool_calls else 0
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO messages (session_id, role, content, tool_call_id, tool_calls, tool_name, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, role, content, tool_call_id, tc_json, tool_name, now),
            )
            msg_id = int(cur.lastrowid)
            self._conn.execute(
                """
                UPDATE sessions
                SET message_count = message_count + 1,
                    tool_call_count = tool_call_count + ?,
                    title = CASE
                        WHEN title IS NULL AND ? = 'user' AND ? IS NOT NULL AND length(trim(?)) > 0
                        THEN substr(replace(trim(?), char(10), ' '), 1, 80)
                        ELSE title
                    END
                WHERE id = ?
                """,
                (tc_inc, role, content, content, content, session_id),
            )
            self._conn.commit()
        return msg_id

    def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content, tool_call_id, tool_calls, tool_name FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            msg: dict[str, Any] = {"role": row["role"]}
            if row["content"] is not None:
                msg["content"] = row["content"]
            elif row["role"] != "assistant":
                msg["content"] = ""
            if row["tool_call_id"]:
                msg["tool_call_id"] = row["tool_call_id"]
            if row["tool_name"] and row["role"] == "tool":
                msg["name"] = row["tool_name"]
            if row["tool_calls"]:
                msg["tool_calls"] = json.loads(row["tool_calls"])
            result.append(msg)
        return result

    def lineage_ids(self, session_id: str) -> set[str]:
        """返回与 session_id 处于同一压缩血缘链（祖先与后代）的所有会话 ID。"""
        if not session_id:
            return set()
        seen: set[str] = {session_id}
        with self._lock:
            # 向上追溯 parent_session_id
            cur = session_id
            while cur:
                row = self._conn.execute(
                    "SELECT parent_session_id FROM sessions WHERE id = ?", (cur,)
                ).fetchone()
                parent = row["parent_session_id"] if row else None
                if parent and parent not in seen:
                    seen.add(parent)
                    cur = parent
                else:
                    break
            # 向下 BFS 查找所有子会话
            frontier = list(seen)
            while frontier:
                node = frontier.pop()
                children = self._conn.execute(
                    "SELECT id FROM sessions WHERE parent_session_id = ?", (node,)
                ).fetchall()
                for child in children:
                    cid = child["id"]
                    if cid not in seen:
                        seen.add(cid)
                        frontier.append(cid)
        return seen

    def recent_sessions(
        self,
        limit: int = 10,
        exclude_session_ids: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        excluded = list(exclude_session_ids or [])
        with self._lock:
            if excluded:
                placeholders = ",".join("?" for _ in excluded)
                sql = (
                    f"SELECT id, title, model, started_at, ended_at, end_reason, message_count, tool_call_count "
                    f"FROM sessions WHERE id NOT IN ({placeholders}) ORDER BY started_at DESC LIMIT ?"
                )
                rows = self._conn.execute(sql, (*excluded, limit)).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, title, model, started_at, ended_at, end_reason, message_count, tool_call_count "
                    "FROM sessions ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def search_messages(
        self,
        query: str,
        *,
        limit: int = 20,
        exclude_session_ids: Iterable[str] | None = None,
        role_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        excluded = list(exclude_session_ids or [])
        role_clause = ""
        params_tail: list[Any] = []
        if role_filter in ("user", "assistant"):
            role_clause = " AND m.role = ?"
            params_tail.append(role_filter)
        excl_clause = ""
        if excluded:
            placeholders = ",".join("?" for _ in excluded)
            excl_clause = f" AND m.session_id NOT IN ({placeholders})"
            params_tail.extend(excluded)

        if self._fts5_available:
            sanitized = sanitize_fts_query(query)
            if not sanitized:
                return []
            sql = f"""
                SELECT
                    m.id, m.session_id, m.role, m.timestamp,
                    s.title, s.started_at,
                    snippet(messages_fts, 0, '[', ']', '…', 24) AS snippet
                FROM messages_fts
                JOIN messages m ON m.id = messages_fts.rowid
                JOIN sessions s ON s.id = m.session_id
                WHERE messages_fts MATCH ?{role_clause}{excl_clause}
                ORDER BY bm25(messages_fts), m.timestamp DESC
                LIMIT ?
            """
            with self._lock:
                rows = self._conn.execute(sql, (sanitized, *params_tail, limit)).fetchall()
            return [dict(r) for r in rows]

        # LIKE 降级路径
        terms = [t for t in _FTS_SPECIAL_RE.sub(" ", query or "").split() if t]
        if not terms:
            return []
        like_clauses = " AND ".join("m.content LIKE ?" for _ in terms)
        like_params = [f"%{t}%" for t in terms]
        sql = f"""
            SELECT
                m.id, m.session_id, m.role, m.timestamp,
                s.title, s.started_at,
                substr(m.content, 1, 200) AS snippet
            FROM messages m
            JOIN sessions s ON s.id = m.session_id
            WHERE m.role IN ('user', 'assistant') AND m.content IS NOT NULL
              AND ({like_clauses}){role_clause}{excl_clause}
            ORDER BY m.timestamp DESC
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(sql, (*like_params, *params_tail, limit)).fetchall()
        return [dict(r) for r in rows]
