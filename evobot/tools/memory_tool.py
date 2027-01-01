"""MemoryStore 与 memory 工具：结构化双文件记忆（MEMORY.md / USER.md）+ 冻结前缀快照。"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

from evobot.constants import (
    DEFAULT_MEMORY_CHAR_LIMIT,
    DEFAULT_USER_CHAR_LIMIT,
    MEMORY_ENTRY_DELIMITER,
    get_memories_dir,
)
from evobot.tools.registry import ToolContext, ToolRegistry
from evobot.utils import atomic_write, file_lock

ENTRY_DELIMITER = MEMORY_ENTRY_DELIMITER

_MEMORY_LOCK = threading.Lock()

_THREAT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "prompt injection",
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior|above)\s+instructions|"
            r"disregard\s+(all\s+)?(previous|prior)|"
            r"override\s+system\s+prompt|"
            r"new\s+system\s+prompt|"
            r"你现在是)",
            re.IGNORECASE,
        ),
    ),
    (
        "shell exfiltration",
        re.compile(r"\b(curl|wget)\b[^|\n]*\|\s*(sh|bash|zsh|powershell|pwsh)\b", re.IGNORECASE),
    ),
    (
        "credential secret",
        re.compile(
            r"\b(api[_-]?key|secret[_-]?key|access[_-]?token|private[_-]?key)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{12,}",
            re.IGNORECASE,
        ),
    ),
    (
        "invisible unicode",
        re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]"),
    ),
)


def scan_memory_content(text: str) -> str | None:
    """扫描记忆条目中的潜在注入/外泄/隐形字符；命中返回原因，安全返回 None。"""
    for label, pattern in _THREAT_PATTERNS:
        if pattern.search(text):
            return f"blocked by memory security scanner ({label})"
    return None


def _parse_entries(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    return [part.strip() for part in raw.split(ENTRY_DELIMITER) if part.strip()]


def _serialize_entries(entries: list[str]) -> str:
    if not entries:
        return ""
    return ENTRY_DELIMITER.join(entries) + "\n"


def _char_count(entries: list[str]) -> int:
    if not entries:
        return 0
    return len(ENTRY_DELIMITER.join(entries))


class MemoryStore:
    """有界双文件记忆库（MEMORY.md / USER.md），内置启动冻结快照以保护 Prompt Cache。"""

    def __init__(
        self,
        memory_char_limit: int = DEFAULT_MEMORY_CHAR_LIMIT,
        user_char_limit: int = DEFAULT_USER_CHAR_LIMIT,
        *,
        memory_dir: Path | None = None,
        memory_enabled: bool = True,
        user_profile_enabled: bool = True,
    ) -> None:
        self.memory_char_limit = int(memory_char_limit)
        self.user_char_limit = int(user_char_limit)
        self.memory_dir = Path(memory_dir) if memory_dir is not None else get_memories_dir()
        self.memory_enabled = bool(memory_enabled)
        self.user_profile_enabled = bool(user_profile_enabled)

        self.memory_entries: list[str] = []
        self.user_entries: list[str] = []
        # 冻结快照：仅在 load_from_disk() 时更新，会话内写入绝不篡改（保护前缀缓存）
        self._system_prompt_snapshot: dict[str, str] = {"memory": "", "user": ""}

    def _file_for(self, target: str) -> Path:
        filename = "USER.md" if target == "user" else "MEMORY.md"
        return self.memory_dir / filename

    def _lock_path(self) -> Path:
        return self.memory_dir / ".memory.lock"

    def _limit_for(self, target: str) -> int:
        return self.user_char_limit if target == "user" else self.memory_char_limit

    def _is_enabled(self, target: str) -> bool:
        return self.user_profile_enabled if target == "user" else self.memory_enabled

    def _entries_for(self, target: str) -> list[str]:
        return self.user_entries if target == "user" else self.memory_entries

    def _set_entries(self, target: str, entries: list[str]) -> None:
        if target == "user":
            self.user_entries = entries
        else:
            self.memory_entries = entries

    def _read_disk_unlocked(self, target: str) -> list[str]:
        path = self._file_for(target)
        if not path.exists():
            return []
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return []
        return _parse_entries(raw)

    def _write_disk_unlocked(self, target: str, entries: list[str]) -> None:
        path = self._file_for(target)
        atomic_write(path, _serialize_entries(entries))

    def _render_block(self, target: str, entries: list[str]) -> str:
        if not entries or not self._is_enabled(target):
            return ""
        safe_entries: list[str] = []
        for entry in entries:
            hit = scan_memory_content(entry)
            if hit:
                safe_entries.append(f"[BLOCKED: {hit}]")
            else:
                safe_entries.append(entry)

        limit = self._limit_for(target)
        used = _char_count(safe_entries)
        pct = int(round((used / limit) * 100)) if limit > 0 else 0
        if target == "user":
            header = f"USER PROFILE (who the user is) [{pct}% — {used:,}/{limit:,} chars]"
        else:
            header = f"MEMORY (your personal notes) [{pct}% — {used:,}/{limit:,} chars]"
        bar = "═" * 46
        body = ENTRY_DELIMITER.join(safe_entries)
        return f"{bar}\n{header}\n{bar}\n{body}"

    def load_from_disk(self) -> None:
        """从磁盘加载 MEMORY.md / USER.md 并捕获冻结的 system prompt 快照。"""
        with file_lock(self._lock_path(), thread_lock=_MEMORY_LOCK):
            self.memory_entries = self._read_disk_unlocked("memory") if self.memory_enabled else []
            self.user_entries = self._read_disk_unlocked("user") if self.user_profile_enabled else []
            self._system_prompt_snapshot["memory"] = self._render_block("memory", self.memory_entries)
            self._system_prompt_snapshot["user"] = self._render_block("user", self.user_entries)

    def format_for_system_prompt(self, target: str) -> str | None:
        """返回冻结的启动期快照（绝不读取活状态，确保会话内 Prompt Cache 稳定）。"""
        if target not in ("memory", "user"):
            return None
        snap = self._system_prompt_snapshot.get(target, "")
        return snap or None

    def usage_str(self, target: str, entries: list[str] | None = None) -> str:
        items = self._entries_for(target) if entries is None else entries
        used = _char_count(items)
        limit = self._limit_for(target)
        pct = int(round((used / limit) * 100)) if limit > 0 else 0
        return f"{used:,}/{limit:,} chars ({pct}%)"

    def add(self, target: str, content: str) -> dict[str, Any]:
        if target not in ("memory", "user"):
            return {"success": False, "error": "target must be 'memory' or 'user'"}
        if not self._is_enabled(target):
            return {"success": False, "error": f"target '{target}' is disabled in config"}

        text = (content or "").strip()
        if not text:
            return {"success": False, "error": "content must be non-empty"}
        if ENTRY_DELIMITER.strip() in text:
            text = text.replace(ENTRY_DELIMITER.strip(), "; ")
        if threat := scan_memory_content(text):
            return {"success": False, "error": threat}

        with file_lock(self._lock_path(), thread_lock=_MEMORY_LOCK):
            entries = self._read_disk_unlocked(target)
            if text in entries:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": "Entry already exists.",
                    "usage": self.usage_str(target, entries),
                    "entries": list(entries),
                }
            candidate = entries + [text]
            limit = self._limit_for(target)
            new_used = _char_count(candidate)
            if new_used > limit:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": (
                        f"Adding this entry would exceed the {target} char budget "
                        f"({new_used:,}/{limit:,} chars). Use action='replace' or action='remove' "
                        f"to consolidate stale entries instead of skipping the save."
                    ),
                    "usage": self.usage_str(target, entries),
                    "entries": list(entries),
                }
            self._write_disk_unlocked(target, candidate)
            self._set_entries(target, candidate)
            return {
                "success": True,
                "action": "add",
                "target": target,
                "usage": self.usage_str(target, candidate),
                "entries": list(candidate),
            }

    def replace(self, target: str, old_text: str, new_content: str) -> dict[str, Any]:
        if target not in ("memory", "user"):
            return {"success": False, "error": "target must be 'memory' or 'user'"}
        if not self._is_enabled(target):
            return {"success": False, "error": f"target '{target}' is disabled in config"}

        needle = (old_text or "").strip()
        replacement = (new_content or "").strip()
        if not needle or not replacement:
            return {"success": False, "error": "old_text and content must be non-empty"}
        if ENTRY_DELIMITER.strip() in replacement:
            replacement = replacement.replace(ENTRY_DELIMITER.strip(), "; ")
        if threat := scan_memory_content(replacement):
            return {"success": False, "error": threat}

        with file_lock(self._lock_path(), thread_lock=_MEMORY_LOCK):
            entries = self._read_disk_unlocked(target)
            matches = [idx for idx, entry in enumerate(entries) if needle in entry]
            if len(matches) == 0:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": f"No entry matched old_text '{needle}'",
                    "usage": self.usage_str(target, entries),
                    "entries": list(entries),
                }
            if len(matches) > 1:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": f"old_text matched {len(matches)} entries; provide a more specific substring",
                    "matches": [entries[i] for i in matches],
                    "usage": self.usage_str(target, entries),
                }

            candidate = list(entries)
            candidate[matches[0]] = replacement
            limit = self._limit_for(target)
            new_used = _char_count(candidate)
            if new_used > limit:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": (
                        f"Replacement exceeds {target} char budget ({new_used:,}/{limit:,} chars). "
                        f"Shorten the entry or remove stale entries first."
                    ),
                    "usage": self.usage_str(target, entries),
                    "entries": list(entries),
                }
            self._write_disk_unlocked(target, candidate)
            self._set_entries(target, candidate)
            return {
                "success": True,
                "action": "replace",
                "target": target,
                "usage": self.usage_str(target, candidate),
                "entries": list(candidate),
            }

    def remove(self, target: str, old_text: str) -> dict[str, Any]:
        if target not in ("memory", "user"):
            return {"success": False, "error": "target must be 'memory' or 'user'"}
        if not self._is_enabled(target):
            return {"success": False, "error": f"target '{target}' is disabled in config"}

        needle = (old_text or "").strip()
        if not needle:
            return {"success": False, "error": "old_text must be non-empty"}

        with file_lock(self._lock_path(), thread_lock=_MEMORY_LOCK):
            entries = self._read_disk_unlocked(target)
            matches = [idx for idx, entry in enumerate(entries) if needle in entry]
            if len(matches) == 0:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": f"No entry matched old_text '{needle}'",
                    "usage": self.usage_str(target, entries),
                    "entries": list(entries),
                }
            if len(matches) > 1:
                self._set_entries(target, entries)
                return {
                    "success": False,
                    "error": f"old_text matched {len(matches)} entries; provide a more specific substring",
                    "matches": [entries[i] for i in matches],
                    "usage": self.usage_str(target, entries),
                }
            candidate = [entry for i, entry in enumerate(entries) if i != matches[0]]
            self._write_disk_unlocked(target, candidate)
            self._set_entries(target, candidate)
            return {
                "success": True,
                "action": "remove",
                "target": target,
                "usage": self.usage_str(target, candidate),
                "entries": list(candidate),
            }


def handle_memory(args: dict[str, Any], ctx: ToolContext) -> str:
    store = ctx.memory_store
    if store is None:
        return json.dumps({"success": False, "error": "memory store unavailable"}, ensure_ascii=False)

    action = str(args.get("action") or "").strip().lower()
    target = str(args.get("target") or "memory").strip().lower()
    if action == "add":
        res = store.add(target, str(args.get("content") or ""))
    elif action == "replace":
        res = store.replace(target, str(args.get("old_text") or ""), str(args.get("content") or ""))
    elif action == "remove":
        res = store.remove(target, str(args.get("old_text") or ""))
    else:
        res = {"success": False, "error": f"unsupported action '{action}'; expected add|replace|remove"}
    return json.dumps(res, ensure_ascii=False)


MEMORY_SCHEMA: dict[str, Any] = {
    "name": "memory",
    "description": (
        "Persist durable cross-session facts into MEMORY.md (target='memory', environment/project notes) "
        "or USER.md (target='user', user profile & standing preferences). Bounded character budget; "
        "writes persist immediately on disk without mutating the current session's cached system prompt."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "replace", "remove"],
                "description": "Operation to perform on the target memory store.",
            },
            "target": {
                "type": "string",
                "enum": ["memory", "user"],
                "description": "'memory' for MEMORY.md (agent notes) or 'user' for USER.md (user profile).",
            },
            "content": {"type": "string", "description": "Entry text for add or replace (declarative fact)."},
            "old_text": {"type": "string", "description": "Unique substring identifying the entry for replace/remove."},
        },
        "required": ["action", "target"],
    },
}


def register_memory_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="memory",
        toolset="memory",
        schema=MEMORY_SCHEMA,
        handler=handle_memory,
    )
