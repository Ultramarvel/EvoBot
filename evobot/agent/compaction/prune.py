"""压缩阶段 1：无 LLM 调用的确定性旧工具结果剪枝。"""

from __future__ import annotations

import copy
import json
from typing import Any

from evobot.constants import (
    PRUNE_MIN_CHARS,
    PRUNED_TOOL_PLACEHOLDER,
    SKILL_PRUNED_MARKER_PREFIX,
)


def skill_pruned_marker(skill_name: str) -> str:
    """生成规范的技能重载提示标记，确保压缩后模型知道可重新 skill_view。"""
    return (
        f"{SKILL_PRUNED_MARKER_PREFIX} content lost in compression; "
        f"reload with skill_view(name='{skill_name}')]"
    )


def estimate_msg_tokens(msg: dict[str, Any]) -> int:
    try:
        raw = json.dumps(msg, ensure_ascii=False)
    except TypeError:
        raw = str(msg)
    return max(1, len(raw) // 4)


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    return sum(estimate_msg_tokens(m) for m in messages)


def _is_already_pruned(content: str) -> bool:
    if not content:
        return True
    if content == PRUNED_TOOL_PLACEHOLDER:
        return True
    if content.startswith(SKILL_PRUNED_MARKER_PREFIX):
        return True
    return False


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
        except json.JSONDecodeError:
            pass
    return {}


def _index_tool_calls(messages: list[dict[str, Any]]) -> dict[str, tuple[str, dict[str, Any]]]:
    mapping: dict[str, tuple[str, dict[str, Any]]] = {}
    for msg in messages:
        if msg.get("role") != "assistant":
            continue
        for tc in msg.get("tool_calls") or []:
            tc_id = str(tc.get("id") or "")
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "")
            args = _parse_json_dict(fn.get("arguments"))
            if tc_id:
                mapping[tc_id] = (name, args)
    return mapping


def summarize_tool_result(tool_name: str, args: dict[str, Any], content: str) -> str:
    """无 LLM 确定性摘要：把长工具输出替换为单行高信息密度占位符。"""
    data = _parse_json_dict(content)
    name = (tool_name or "").strip()

    if name == "skill_view":
        skill_name = str(args.get("name") or data.get("name") or "unknown")
        return skill_pruned_marker(skill_name)

    if name == "terminal":
        cmd = " ".join(str(args.get("command") or "").split())
        if len(cmd) > 80:
            cmd = cmd[:77] + "..."
        if data:
            if data.get("timed_out"):
                return f"[terminal] ran `{cmd}` -> timed out"
            code = data.get("exit_code", "?")
            out = str(data.get("output") or "")
            n_lines = len(out.splitlines()) if out else 0
            return f"[terminal] ran `{cmd}` -> exit {code}, {n_lines} lines output"
        return f"[terminal] ran `{cmd}` -> {len(content)} chars output"

    if name == "read_file":
        path = str(args.get("path") or data.get("path") or "file")
        lines = data.get("returned_lines") or data.get("total_lines") or len(content.splitlines())
        return f"[read_file] {path} ({lines} lines)"

    if name == "write_file":
        path = str(args.get("path") or data.get("path") or "file")
        chars = data.get("chars") or len(str(args.get("content") or ""))
        return f"[write_file] wrote {path} ({chars} chars)"

    if name == "patch":
        path = str(args.get("path") or data.get("path") or "file")
        return f"[patch] patched {path}"

    if name == "web_search":
        q = str(args.get("query") or data.get("query") or "")[:60]
        cnt = data.get("count", len(data.get("results") or []))
        return f"[web_search] `{q}` -> {cnt} results"

    if name == "web_fetch":
        url = str(args.get("url") or data.get("url") or "")[:80]
        status = data.get("status", "?")
        return f"[web_fetch] {url} -> HTTP {status} ({len(content)} chars)"

    if name:
        flat = " ".join(content.split())
        if flat:
            preview = flat[:120] + ("…" if len(flat) > 120 else "")
            return f"[{name}] {preview}"

    return PRUNED_TOOL_PLACEHOLDER


def prune_old_tool_results(
    messages: list[dict[str, Any]],
    *,
    protect_first_n: int,
    tail_start: int,
    min_chars: int = PRUNE_MIN_CHARS,
) -> tuple[list[dict[str, Any]], int]:
    """剪枝 [protect_first_n, tail_start) 区间内的过期长 tool 消息；不改动原列表与消息顺序。"""
    call_index = _index_tool_calls(messages)
    result = [copy.deepcopy(m) for m in messages]
    pruned_count = 0

    upper = min(tail_start, len(result))
    lower = max(0, protect_first_n)
    for idx in range(lower, upper):
        msg = result[idx]
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str) or len(content) <= min_chars:
            continue
        if _is_already_pruned(content):
            continue

        tc_id = str(msg.get("tool_call_id") or "")
        tool_name, args = call_index.get(tc_id, (str(msg.get("name") or ""), {}))
        replacement = summarize_tool_result(tool_name, args, content)
        # 仅当替换后确实更短（或为规范技能标记）时替换
        if len(replacement) < len(content) or replacement.startswith(SKILL_PRUNED_MARKER_PREFIX):
            msg["content"] = replacement
            pruned_count += 1

    return result, pruned_count
