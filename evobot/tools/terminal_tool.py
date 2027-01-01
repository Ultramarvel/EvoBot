"""终端执行工具：危险命令拦截、超时控制、头尾输出截断。"""

from __future__ import annotations

import json
import os
import re
import subprocess
from typing import Any

from evobot.constants import (
    DEFAULT_TERMINAL_TIMEOUT,
    MAX_TERMINAL_TIMEOUT,
    TERMINAL_MAX_OUTPUT_CHARS,
)
from evobot.tools.registry import ToolContext, ToolRegistry

_DANGEROUS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("rm -rf root", re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/|\*|\~)(\s|$)", re.IGNORECASE)),
    ("windows root delete", re.compile(r"\b(del|erase|rd|rmdir)\s+.{0,40}\b[cC]:\\", re.IGNORECASE)),
    ("powershell root remove", re.compile(r"remove-item\s+.{0,60}[cC]:\\", re.IGNORECASE)),
    ("disk format", re.compile(r"\b(format(\.com)?|mkfs(\.[a-z0-9]+)?)\b", re.IGNORECASE)),
    ("fork bomb", re.compile(r":\(\)\s*\{.*:\|:&\s*\}\s*;:?", re.IGNORECASE)),
    ("raw block device write", re.compile(r"\bdd\s+.*\bof=/dev/", re.IGNORECASE)),
    ("system power control", re.compile(r"\b(shutdown|reboot|halt|poweroff)\b", re.IGNORECASE)),
)


def check_dangerous_command(command: str) -> str | None:
    """命中危险命令黑名单时返回原因，否则返回 None。"""
    for label, pattern in _DANGEROUS_PATTERNS:
        if pattern.search(command):
            return f"command blocked by safety policy ({label})"
    return None


def truncate_output(text: str, max_chars: int = TERMINAL_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    head_len = int(max_chars * 0.40)
    tail_len = max_chars - head_len
    dropped = len(text) - max_chars
    return f"{text[:head_len]}\n...[truncated {dropped} chars]...\n{text[-tail_len:]}"


def _build_shell_argv(command: str, shell_override: str | None) -> list[str]:
    if shell_override:
        lower = shell_override.lower()
        if "powershell" in lower or "pwsh" in lower:
            return [shell_override, "-NoProfile", "-Command", command]
        if "cmd" in lower:
            return [shell_override, "/c", command]
        return [shell_override, "-c", command]
    if os.name == "nt":
        return ["powershell", "-NoProfile", "-Command", command]
    return ["/bin/sh", "-c", command]


def handle_terminal(args: dict[str, Any], ctx: ToolContext) -> str:
    command = str(args.get("command") or "").strip()
    if not command:
        return json.dumps({"error": "command is required"}, ensure_ascii=False)

    blocked = check_dangerous_command(command)
    if blocked:
        return json.dumps({"error": blocked, "exit_code": -1, "timed_out": False}, ensure_ascii=False)

    default_timeout = getattr(ctx.config.terminal, "timeout", DEFAULT_TERMINAL_TIMEOUT)
    raw_timeout = args.get("timeout", default_timeout)
    try:
        timeout = max(1, min(int(raw_timeout), MAX_TERMINAL_TIMEOUT))
    except (TypeError, ValueError):
        timeout = default_timeout

    workdir = args.get("workdir")
    cwd = ctx.cwd if not workdir else (ctx.cwd / workdir).resolve()
    if not cwd.exists() or not cwd.is_dir():
        return json.dumps({"error": f"workdir does not exist: {cwd}"}, ensure_ascii=False)

    argv = _build_shell_argv(command, ctx.config.terminal.shell)
    try:
        proc = subprocess.run(
            argv,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        combined = proc.stdout or ""
        if proc.stderr:
            combined = f"{combined}\n{proc.stderr}" if combined else proc.stderr
        return json.dumps(
            {
                "exit_code": proc.returncode,
                "output": truncate_output(combined),
                "timed_out": False,
            },
            ensure_ascii=False,
        )
    except subprocess.TimeoutExpired as exc:
        partial_out = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        partial_err = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        combined = f"{partial_out}\n{partial_err}".strip()
        return json.dumps(
            {
                "exit_code": -1,
                "output": truncate_output(combined),
                "timed_out": True,
                "error": f"command timed out after {timeout}s",
            },
            ensure_ascii=False,
        )


TERMINAL_SCHEMA: dict[str, Any] = {
    "name": "terminal",
    "description": "Execute a shell command in the workspace and return exit_code and combined output.",
    "parameters": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to execute."},
            "timeout": {"type": "integer", "description": "Timeout in seconds (default 60, max 300)."},
            "workdir": {"type": "string", "description": "Optional working directory relative to workspace."},
        },
        "required": ["command"],
    },
}


def register_terminal_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="terminal",
        toolset="terminal",
        schema=TERMINAL_SCHEMA,
        handler=handle_terminal,
    )
