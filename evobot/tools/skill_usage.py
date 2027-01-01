"""技能遥测、生命周期状态流转存储与可恢复归档。"""

from __future__ import annotations

import json
import logging
import shutil
import threading
from pathlib import Path
from typing import Any

import yaml

from evobot.constants import (
    SKILL_STATE_ACTIVE,
    SKILL_STATE_ARCHIVED,
    SKILL_STATE_STALE,
    VALID_SKILL_STATES,
    get_skills_archive_dir,
)
from evobot.utils import atomic_json_write, file_lock, now_iso

logger = logging.getLogger(__name__)

_USAGE_LOCK = threading.Lock()


def parse_skill_file(skill_md: Path) -> tuple[bool, dict[str, Any], str]:
    """解析 SKILL.md 的 YAML frontmatter 与正文。

    返回 ``(valid, frontmatter_dict, body_text)``。
    """
    try:
        raw = skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False, {}, ""

    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return False, {}, raw

    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return False, {}, raw

    fm_text = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).strip()
    try:
        fm = yaml.safe_load(fm_text)
    except yaml.YAMLError:
        return False, {}, body
    if not isinstance(fm, dict):
        return False, {}, body

    name = str(fm.get("name") or "").strip()
    desc = str(fm.get("description") or "").strip()
    valid = bool(name and desc)
    return valid, fm, body


def _usage_file(skills_dir: Path) -> Path:
    return Path(skills_dir) / ".usage.json"


def _usage_lock_path(skills_dir: Path) -> Path:
    return Path(skills_dir) / ".usage.lock"


def _load_usage_unlocked(skills_dir: Path) -> dict[str, dict[str, Any]]:
    path = _usage_file(skills_dir)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("Failed to load skill usage: %s", exc)
        return {}


def _save_usage_unlocked(skills_dir: Path, data: dict[str, dict[str, Any]]) -> None:
    atomic_json_write(_usage_file(skills_dir), data)


def load_usage(skills_dir: Path) -> dict[str, dict[str, Any]]:
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        return _load_usage_unlocked(skills_dir)


def _new_record(*, created_by: str = "agent", category: str = "general") -> dict[str, Any]:
    now = now_iso()
    return {
        "created_at": now,
        "created_by": created_by,
        "category": category,
        "state": SKILL_STATE_ACTIVE,
        "pinned": False,
        "archived_at": None,
        "use_count": 0,
        "view_count": 0,
        "patch_count": 0,
        "last_viewed_at": None,
        "last_used_at": None,
        "last_patched_at": None,
        "last_activity_at": None,
    }


def _recompute_last_activity(rec: dict[str, Any]) -> None:
    candidates = [
        rec.get("last_viewed_at"),
        rec.get("last_used_at"),
        rec.get("last_patched_at"),
    ]
    non_empty = [c for c in candidates if isinstance(c, str) and c]
    rec["last_activity_at"] = max(non_empty) if non_empty else rec.get("last_activity_at")


def discover_skills(skills_dir: Path, *, include_archived: bool = False) -> list[dict[str, Any]]:
    """扫描技能目录，返回按 (category, name) 确定性排序的技能元数据列表。"""
    skills_dir = Path(skills_dir)
    if not skills_dir.exists():
        return []

    found: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    def _scan_root(root: Path, archived_flag: bool) -> None:
        if not root.exists():
            return
        for skill_md in sorted(root.rglob("SKILL.md")):
            rel = skill_md.relative_to(root)
            parts = rel.parts
            # 跳过非 .archive 扫描时的任何隐藏目录（如 .archive / .curator_reports）
            if not archived_flag and any(p.startswith(".") for p in parts[:-1]):
                continue
            if len(parts) == 3:
                category, dir_name = parts[0], parts[1]
            elif len(parts) == 2:
                category, dir_name = "general", parts[0]
            else:
                continue

            valid, fm, body = parse_skill_file(skill_md)
            name = str(fm.get("name") or dir_name).strip()
            desc = str(fm.get("description") or "").strip()
            if name in seen_names:
                continue
            seen_names.add(name)
            found.append(
                {
                    "name": name,
                    "dir_name": dir_name,
                    "category": category,
                    "description": desc,
                    "path": skill_md,
                    "skill_dir": skill_md.parent,
                    "frontmatter": fm,
                    "body": body,
                    "valid": valid,
                    "archived": archived_flag,
                }
            )

    _scan_root(skills_dir, False)
    if include_archived:
        _scan_root(skills_dir / ".archive", True)

    found.sort(key=lambda item: (item["category"], item["name"]))
    return found


def find_skill(skills_dir: Path, name: str, *, include_archived: bool = False) -> dict[str, Any] | None:
    query = name.strip()
    if not query:
        return None
    for item in discover_skills(skills_dir, include_archived=include_archived):
        if item["name"] == query or f"{item['category']}/{item['name']}" == query:
            return item
    return None


def record_created(
    skills_dir: Path,
    skill_name: str,
    *,
    agent_created: bool = True,
    category: str = "general",
) -> None:
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        rec = _new_record(created_by="agent" if agent_created else "user", category=category)
        data[skill_name] = rec
        _save_usage_unlocked(skills_dir, data)


def seed_record_if_missing(
    skills_dir: Path,
    skill_name: str,
    *,
    created_by: str = "agent",
    category: str = "general",
) -> None:
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        if skill_name not in data:
            data[skill_name] = _new_record(created_by=created_by, category=category)
            _save_usage_unlocked(skills_dir, data)


def bump_view(skills_dir: Path, skill_name: str) -> None:
    """记录技能查看与使用（同时更新 view_count/use_count，并将 stale 自动复活为 active）。"""
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        rec = data.setdefault(skill_name, _new_record(created_by="user"))
        ts = now_iso()
        rec["view_count"] = int(rec.get("view_count", 0) or 0) + 1
        rec["use_count"] = int(rec.get("use_count", 0) or 0) + 1
        rec["last_viewed_at"] = ts
        rec["last_used_at"] = ts
        _recompute_last_activity(rec)
        if rec.get("state") == SKILL_STATE_STALE:
            rec["state"] = SKILL_STATE_ACTIVE
        _save_usage_unlocked(skills_dir, data)


def bump_patch(skills_dir: Path, skill_name: str) -> None:
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        rec = data.setdefault(skill_name, _new_record(created_by="agent"))
        ts = now_iso()
        rec["patch_count"] = int(rec.get("patch_count", 0) or 0) + 1
        rec["last_patched_at"] = ts
        _recompute_last_activity(rec)
        if rec.get("state") == SKILL_STATE_STALE:
            rec["state"] = SKILL_STATE_ACTIVE
        _save_usage_unlocked(skills_dir, data)


def set_state(skills_dir: Path, skill_name: str, state: str) -> None:
    if state not in VALID_SKILL_STATES:
        raise ValueError(f"Invalid skill state: {state}")
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        rec = data.setdefault(skill_name, _new_record(created_by="agent"))
        rec["state"] = state
        if state == SKILL_STATE_ARCHIVED:
            rec["archived_at"] = now_iso()
        elif state == SKILL_STATE_ACTIVE:
            rec["archived_at"] = None
        _save_usage_unlocked(skills_dir, data)


def set_pinned(skills_dir: Path, skill_name: str, pinned: bool) -> bool:
    item = find_skill(skills_dir, skill_name, include_archived=True)
    with file_lock(_usage_lock_path(skills_dir), thread_lock=_USAGE_LOCK):
        data = _load_usage_unlocked(skills_dir)
        if skill_name not in data:
            if item is None:
                return False
            data[skill_name] = _new_record(created_by="user", category=item["category"])
        data[skill_name]["pinned"] = bool(pinned)
        _save_usage_unlocked(skills_dir, data)
    return True


def is_pinned(skills_dir: Path, skill_name: str) -> bool:
    rec = load_usage(skills_dir).get(skill_name)
    return bool(rec and rec.get("pinned"))


def archive_skill(skills_dir: Path, skill_name: str) -> tuple[bool, str]:
    """将技能目录移动到 .archive/ 下并将状态标为 archived（可恢复，绝不物理删除）。"""
    skills_dir = Path(skills_dir)
    item = find_skill(skills_dir, skill_name, include_archived=False)
    if item is None:
        return False, f"skill '{skill_name}' not found among active skills"

    archive_root = skills_dir / ".archive"
    dest = archive_root / item["category"] / item["dir_name"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        suffix = now_iso().replace(":", "").replace("-", "").split(".")[0]
        dest = dest.parent / f"{item['dir_name']}-{suffix}"
    shutil.move(str(item["skill_dir"]), str(dest))
    set_state(skills_dir, item["name"], SKILL_STATE_ARCHIVED)
    return True, f"archived skill '{item['name']}' to {dest}"


def restore_skill(skills_dir: Path, skill_name: str) -> tuple[bool, str]:
    """从 .archive/ 恢复已归档的技能并置回 active 状态。"""
    skills_dir = Path(skills_dir)
    archive_root = skills_dir / ".archive"
    if not archive_root.exists():
        return False, f"archived skill '{skill_name}' not found"

    target_item: dict[str, Any] | None = None
    for item in discover_skills(skills_dir, include_archived=True):
        if item["archived"] and (item["name"] == skill_name or f"{item['category']}/{item['name']}" == skill_name):
            target_item = item
            break
    if target_item is None:
        return False, f"archived skill '{skill_name}' not found"

    dest = skills_dir / target_item["category"] / target_item["name"]
    if dest.exists():
        return False, f"active skill already exists at {dest}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(target_item["skill_dir"]), str(dest))
    set_state(skills_dir, target_item["name"], SKILL_STATE_ACTIVE)
    return True, f"restored skill '{target_item['name']}' to {dest}"


def curated_report(skills_dir: Path) -> list[dict[str, Any]]:
    """返回所有由 Curator 管辖（created_by == 'agent'）的技能报告行。"""
    skills_dir = Path(skills_dir)
    usage = load_usage(skills_dir)
    discovered = {item["name"]: item for item in discover_skills(skills_dir, include_archived=False)}

    rows: list[dict[str, Any]] = []
    for name, item in sorted(discovered.items()):
        rec = usage.get(name)
        if rec is None:
            # 磁盘上没有遥测记录的技能默认视作用户手工编写，不纳入 Curator 管辖
            continue
        if rec.get("created_by") != "agent":
            continue
        rows.append(
            {
                "name": name,
                "category": item["category"],
                "description": item["description"],
                "state": rec.get("state", SKILL_STATE_ACTIVE),
                "pinned": bool(rec.get("pinned", False)),
                "use_count": int(rec.get("use_count", 0) or 0),
                "view_count": int(rec.get("view_count", 0) or 0),
                "patch_count": int(rec.get("patch_count", 0) or 0),
                "created_at": rec.get("created_at"),
                "last_activity_at": rec.get("last_activity_at"),
                "created_by": rec.get("created_by", "agent"),
                "_persisted": bool(rec.get("created_at")),
            }
        )
    return rows


def get_archive_dir(home: Path | None = None) -> Path:
    return get_skills_archive_dir(home)
