"""基础文件工具：read_file、write_file、patch。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from evobot.tools.registry import ToolContext, ToolRegistry
from evobot.utils import atomic_write, unique_replace


def _resolve_path(raw_path: str, cwd: Path) -> Path:
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = cwd / p
    return p.resolve()


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            chunk = f.read(8192)
        return b"\x00" in chunk
    except OSError:
        return False


def handle_read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return json.dumps({"error": "path is required"}, ensure_ascii=False)
    path = _resolve_path(raw_path, ctx.cwd)
    if not path.exists():
        return json.dumps({"error": f"file not found: {path}"}, ensure_ascii=False)
    if path.is_dir():
        return json.dumps({"error": f"path is a directory: {path}"}, ensure_ascii=False)
    if _is_binary_file(path):
        return json.dumps({"error": f"binary file cannot be read as text: {path}"}, ensure_ascii=False)

    offset = max(1, int(args.get("offset", 1) or 1))
    limit = max(1, min(int(args.get("limit", 500) or 500), 2000))
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    total = len(lines)
    start_idx = offset - 1
    end_idx = min(total, start_idx + limit)
    numbered = [f"{i + 1:>5} | {lines[i]}" for i in range(start_idx, end_idx)]
    return json.dumps(
        {
            "path": str(path),
            "total_lines": total,
            "offset": offset,
            "returned_lines": len(numbered),
            "truncated": end_idx < total,
            "content": "\n".join(numbered),
        },
        ensure_ascii=False,
    )


def handle_write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return json.dumps({"error": "path is required"}, ensure_ascii=False)
    content = args.get("content")
    if not isinstance(content, str):
        return json.dumps({"error": "content must be a string"}, ensure_ascii=False)
    path = _resolve_path(raw_path, ctx.cwd)
    atomic_write(path, content)
    return json.dumps(
        {"success": True, "path": str(path), "chars": len(content)},
        ensure_ascii=False,
    )


def handle_patch(args: dict[str, Any], ctx: ToolContext) -> str:
    raw_path = str(args.get("path") or "").strip()
    if not raw_path:
        return json.dumps({"error": "path is required"}, ensure_ascii=False)
    old_string = args.get("old_string")
    new_string = args.get("new_string")
    if not isinstance(old_string, str) or not isinstance(new_string, str):
        return json.dumps({"error": "old_string and new_string must be strings"}, ensure_ascii=False)
    path = _resolve_path(raw_path, ctx.cwd)
    if not path.exists() or path.is_dir():
        return json.dumps({"error": f"file not found: {path}"}, ensure_ascii=False)

    original = path.read_text(encoding="utf-8", errors="replace")
    ok, updated, err = unique_replace(original, old_string, new_string)
    if not ok:
        return json.dumps({"error": err}, ensure_ascii=False)
    atomic_write(path, updated)
    return json.dumps({"success": True, "path": str(path)}, ensure_ascii=False)


READ_FILE_SCHEMA: dict[str, Any] = {
    "name": "read_file",
    "description": "Read a text file with line numbers and optional pagination.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path (relative to workspace or absolute)."},
            "offset": {"type": "integer", "description": "1-based start line (default 1)."},
            "limit": {"type": "integer", "description": "Max lines to read (default 500)."},
        },
        "required": ["path"],
    },
}

WRITE_FILE_SCHEMA: dict[str, Any] = {
    "name": "write_file",
    "description": "Create or overwrite a text file, creating parent directories automatically.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Target file path."},
            "content": {"type": "string", "description": "Full text content to write."},
        },
        "required": ["path", "content"],
    },
}

PATCH_SCHEMA: dict[str, Any] = {
    "name": "patch",
    "description": "Replace a unique exact substring in an existing text file.",
    "parameters": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Target file path."},
            "old_string": {"type": "string", "description": "Exact unique text to replace."},
            "new_string": {"type": "string", "description": "Replacement text."},
        },
        "required": ["path", "old_string", "new_string"],
    },
}


def register_file_tools(registry: ToolRegistry) -> None:
    registry.register(name="read_file", toolset="file", schema=READ_FILE_SCHEMA, handler=handle_read_file)
    registry.register(name="write_file", toolset="file", schema=WRITE_FILE_SCHEMA, handler=handle_write_file)
    registry.register(name="patch", toolset="file", schema=PATCH_SCHEMA, handler=handle_patch)
