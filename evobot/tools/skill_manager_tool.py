"""skill_manage 工具：技能创建、补丁、重写、支持文件管理与可恢复归档。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from evobot.constants import (
    SKILL_MAX_FILE_CHARS,
    SKILL_SUPPORT_DIRS,
    get_skills_dir,
)
from evobot.tools import skill_usage
from evobot.tools.registry import ToolContext, ToolRegistry
from evobot.utils import atomic_write, unique_replace

_SKILL_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_CATEGORY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _validate_skill_name(name: str) -> str | None:
    if not name or not _SKILL_NAME_RE.match(name):
        return f"invalid skill name '{name}': must match ^[a-z0-9][a-z0-9-]{{0,63}}$"
    return None


def _validate_category(category: str) -> str | None:
    if not category or not _CATEGORY_RE.match(category):
        return f"invalid category '{category}': must match ^[a-z0-9][a-z0-9_-]{{0,47}}$"
    return None


def _validate_skill_md_content(content: str, expected_name: str | None = None) -> str | None:
    if not isinstance(content, str) or not content.strip():
        return "content must be a non-empty string"
    if len(content) > SKILL_MAX_FILE_CHARS:
        return f"content exceeds max length ({len(content)} > {SKILL_MAX_FILE_CHARS} chars)"

    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return "SKILL.md must start with YAML frontmatter delimited by '---'"
    end_idx: int | None = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return "SKILL.md YAML frontmatter missing closing '---'"

    try:
        fm = yaml.safe_load("\n".join(lines[1:end_idx]))
    except yaml.YAMLError as exc:
        return f"invalid YAML frontmatter: {exc}"
    if not isinstance(fm, dict):
        return "YAML frontmatter must be a mapping"

    fm_name = str(fm.get("name") or "").strip()
    fm_desc = str(fm.get("description") or "").strip()
    if not fm_name:
        return "YAML frontmatter must include 'name'"
    if not fm_desc:
        return "YAML frontmatter must include 'description'"
    if expected_name and fm_name != expected_name:
        return f"frontmatter name '{fm_name}' does not match skill name '{expected_name}'"

    body_lines = [ln for ln in lines[end_idx + 1 :] if ln.strip()]
    if not body_lines:
        return "SKILL.md must include at least one non-empty body line after frontmatter"
    return None


def _validate_support_path(skill_dir: Path, file_path: str) -> tuple[Path | None, str | None]:
    raw = (file_path or "").strip()
    if not raw:
        return None, "file_path is required"
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) < 2:
        return None, f"invalid support file_path '{raw}': must be relative path like 'references/topic.md'"
    if rel.parts[0] not in SKILL_SUPPORT_DIRS:
        return None, f"file_path must start with one of {SKILL_SUPPORT_DIRS}"
    resolved = (skill_dir / rel).resolve()
    if not resolved.is_relative_to(skill_dir.resolve()):
        return None, "path traversal detected"
    return resolved, None


def _reset_skill_counter(ctx: ToolContext) -> None:
    if ctx.agent is not None and not getattr(ctx.agent, "is_fork", False):
        ctx.agent._iters_since_skill = 0


def handle_skill_manage(args: dict[str, Any], ctx: ToolContext) -> str:
    skills_dir = ctx.skills_dir if ctx.skills_dir is not None else get_skills_dir(ctx.home)
    action = str(args.get("action") or "").strip().lower()
    name = str(args.get("name") or "").strip()

    if action not in {"create", "patch", "edit", "delete", "write_file", "remove_file"}:
        return json.dumps(
            {"error": f"unsupported action '{action}'; expected create|patch|edit|delete|write_file|remove_file"},
            ensure_ascii=False,
        )

    if err := _validate_skill_name(name):
        return json.dumps({"error": err}, ensure_ascii=False)

    # Curator fork 禁止改动 pinned 技能
    if ctx.curator_mode and action != "create" and skill_usage.is_pinned(skills_dir, name):
        return json.dumps(
            {"error": f"skill '{name}' is pinned and cannot be modified by curator"},
            ensure_ascii=False,
        )

    if action == "create":
        category = str(args.get("category") or "general").strip().lower()
        if err := _validate_category(category):
            return json.dumps({"error": err}, ensure_ascii=False)
        if skill_usage.find_skill(skills_dir, name, include_archived=False) is not None:
            return json.dumps(
                {"error": f"skill '{name}' already exists; use action='patch' or 'edit'"},
                ensure_ascii=False,
            )
        content = str(args.get("content") or "")
        if err := _validate_skill_md_content(content, expected_name=name):
            return json.dumps({"error": err}, ensure_ascii=False)

        skill_md = skills_dir / category / name / "SKILL.md"
        atomic_write(skill_md, content)
        skill_usage.record_created(skills_dir, name, agent_created=True, category=category)
        _reset_skill_counter(ctx)
        return json.dumps(
            {"success": True, "action": "create", "name": name, "category": category, "path": str(skill_md)},
            ensure_ascii=False,
        )

    existing = skill_usage.find_skill(skills_dir, name, include_archived=False)
    if existing is None:
        return json.dumps(
            {"error": f"skill '{name}' not found; create it first with action='create'"},
            ensure_ascii=False,
        )
    skill_dir: Path = existing["skill_dir"]
    skill_md: Path = existing["path"]

    if action == "patch":
        old_string = args.get("old_string")
        new_string = args.get("new_string")
        if not isinstance(old_string, str) or not isinstance(new_string, str):
            return json.dumps({"error": "old_string and new_string are required strings"}, ensure_ascii=False)

        rel_fp = str(args.get("file_path") or "").strip()
        if rel_fp:
            target, err = _validate_support_path(skill_dir, rel_fp)
            if err or target is None:
                return json.dumps({"error": err}, ensure_ascii=False)
            if not target.exists():
                return json.dumps({"error": f"support file not found: {rel_fp}"}, ensure_ascii=False)
        else:
            target = skill_md

        original = target.read_text(encoding="utf-8", errors="replace")
        ok, updated, err_msg = unique_replace(original, old_string, new_string)
        if not ok:
            return json.dumps({"error": err_msg}, ensure_ascii=False)
        if target == skill_md:
            if err := _validate_skill_md_content(updated, expected_name=name):
                return json.dumps({"error": err}, ensure_ascii=False)
        elif len(updated) > SKILL_MAX_FILE_CHARS:
            return json.dumps({"error": f"patched file exceeds {SKILL_MAX_FILE_CHARS} chars"}, ensure_ascii=False)

        atomic_write(target, updated)
        skill_usage.bump_patch(skills_dir, name)
        _reset_skill_counter(ctx)
        return json.dumps(
            {"success": True, "action": "patch", "name": name, "file_path": rel_fp or "SKILL.md"},
            ensure_ascii=False,
        )

    if action == "edit":
        content = str(args.get("content") or "")
        if err := _validate_skill_md_content(content, expected_name=name):
            return json.dumps({"error": err}, ensure_ascii=False)
        atomic_write(skill_md, content)
        skill_usage.bump_patch(skills_dir, name)
        _reset_skill_counter(ctx)
        return json.dumps(
            {"success": True, "action": "edit", "name": name, "path": str(skill_md)},
            ensure_ascii=False,
        )

    if action == "delete":
        # 统一转为可恢复归档，绝不物理删除（对齐需求 F1-3.4 与技术方案 §6.4）
        ok, msg = skill_usage.archive_skill(skills_dir, name)
        if not ok:
            return json.dumps({"error": msg}, ensure_ascii=False)
        _reset_skill_counter(ctx)
        return json.dumps(
            {"success": True, "action": "archived", "name": name, "message": msg},
            ensure_ascii=False,
        )

    if action == "write_file":
        rel_fp = str(args.get("file_path") or "").strip()
        target, err = _validate_support_path(skill_dir, rel_fp)
        if err or target is None:
            return json.dumps({"error": err}, ensure_ascii=False)
        file_content = args.get("file_content")
        if file_content is None:
            file_content = args.get("content")
        if not isinstance(file_content, str):
            return json.dumps({"error": "file_content must be a string"}, ensure_ascii=False)
        if len(file_content) > SKILL_MAX_FILE_CHARS:
            return json.dumps(
                {"error": f"file_content exceeds {SKILL_MAX_FILE_CHARS} chars"},
                ensure_ascii=False,
            )
        atomic_write(target, file_content)
        skill_usage.bump_patch(skills_dir, name)
        _reset_skill_counter(ctx)
        return json.dumps(
            {"success": True, "action": "write_file", "name": name, "file_path": rel_fp},
            ensure_ascii=False,
        )

    # remove_file
    rel_fp = str(args.get("file_path") or "").strip()
    target, err = _validate_support_path(skill_dir, rel_fp)
    if err or target is None:
        return json.dumps({"error": err}, ensure_ascii=False)
    if not target.exists():
        return json.dumps({"error": f"support file not found: {rel_fp}"}, ensure_ascii=False)
    target.unlink()
    skill_usage.bump_patch(skills_dir, name)
    _reset_skill_counter(ctx)
    return json.dumps(
        {"success": True, "action": "remove_file", "name": name, "file_path": rel_fp},
        ensure_ascii=False,
    )


SKILL_MANAGE_SCHEMA: dict[str, Any] = {
    "name": "skill_manage",
    "description": (
        "Create, patch, edit, archive (delete), or manage supporting files (references/, templates/, "
        "scripts/) for reusable procedural skills."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["create", "patch", "edit", "delete", "write_file", "remove_file"],
                "description": "Operation to perform on the skill.",
            },
            "name": {"type": "string", "description": "Skill name (lowercase alphanumeric + hyphens)."},
            "category": {"type": "string", "description": "Category folder for create (default 'general')."},
            "content": {"type": "string", "description": "Full SKILL.md content (with YAML frontmatter) for create/edit."},
            "old_string": {"type": "string", "description": "Exact unique substring to replace for patch."},
            "new_string": {"type": "string", "description": "Replacement text for patch."},
            "file_path": {
                "type": "string",
                "description": "Relative path under references/, templates/, or scripts/ for write_file/remove_file/patch.",
            },
            "file_content": {"type": "string", "description": "Supporting file content for write_file."},
        },
        "required": ["action", "name"],
    },
}


def register_skill_manage_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="skill_manage",
        toolset="skills",
        schema=SKILL_MANAGE_SCHEMA,
        handler=handle_skill_manage,
    )
