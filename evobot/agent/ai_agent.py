"""EvoBot 主智能体循环：工具调用、缓存稳定前缀、三阶段压缩与异步后台审查。"""

from __future__ import annotations

import json
import logging
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from evobot.agent.background_review import decide_reviews, spawn_background_review
from evobot.agent.compaction.compressor import CompressResult, ContextCompressor
from evobot.agent.compaction.prune import estimate_tokens
from evobot.agent.llm_client import ContextTooLongError, LLMClient, LLMResponse, Usage
from evobot.agent.prompt_builder import build_system_prompt
from evobot.config import AppConfig
from evobot.constants import get_memories_dir, get_skills_dir
from evobot.state.session_db import SessionDB
from evobot.tools.file_tools import register_file_tools
from evobot.tools.memory_tool import MemoryStore, register_memory_tool
from evobot.tools.registry import ToolContext, ToolRegistry
from evobot.tools.session_search_tool import register_session_search_tool
from evobot.tools.skill_manager_tool import register_skill_manage_tool
from evobot.tools.skills_tool import register_skills_read_tools
from evobot.tools.terminal_tool import register_terminal_tool
from evobot.tools.web_tools import register_web_tools

logger = logging.getLogger(__name__)


def create_default_registry() -> ToolRegistry:
    """注册 EvoBot 默认最小工具集（基础工具 + 记忆/技能/检索三类功能工具）。"""
    registry = ToolRegistry()
    register_terminal_tool(registry)
    register_file_tools(registry)
    register_memory_tool(registry)
    register_session_search_tool(registry)
    register_skills_read_tools(registry)
    register_skill_manage_tool(registry)
    register_web_tools(registry)
    return registry


@dataclass
class TurnResult:
    final_text: str
    tool_iterations: int = 0
    interrupted: bool = False
    usage: Usage = field(default_factory=Usage)
    compressions: list[CompressResult] = field(default_factory=list)
    streamed: bool = False


class EvoBot:
    """EvoBot 主循环核心实现。"""

    def __init__(
        self,
        *,
        config: AppConfig,
        client: LLMClient,
        registry: ToolRegistry | None = None,
        db: SessionDB | None = None,
        session_id: str | None = None,
        memory_store: MemoryStore | None = None,
        skills_dir: Path | None = None,
        allowed_tools: set[str] | None = None,
        quiet: bool = False,
        is_fork: bool = False,
        background_review: bool = False,
        curator_mode: bool = False,
        max_iterations: int | None = None,
        cached_system_prompt: str | None = None,
        aux_task: str | None = None,
        cwd: Path | None = None,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
        on_tool_result: Callable[[str, dict[str, Any], str], None] | None = None,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.registry = registry if registry is not None else create_default_registry()
        self.db = db
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else None
        self.quiet = quiet
        self.is_fork = is_fork
        self.background_review = background_review
        self.curator_mode = curator_mode
        self.max_iterations = int(max_iterations if max_iterations is not None else config.agent.max_iterations)
        self.model = config.model.default
        self._aux_task = aux_task
        self.cwd = Path(cwd) if cwd is not None else Path.cwd()
        self.on_tool_call = on_tool_call
        self.on_tool_result = on_tool_result
        self.on_text_delta = on_text_delta

        self.skills_dir = Path(skills_dir) if skills_dir is not None else get_skills_dir(config.home)
        if memory_store is not None:
            self.memory_store: MemoryStore | None = memory_store
        elif not curator_mode:
            self.memory_store = MemoryStore(
                memory_char_limit=config.memory.memory_char_limit,
                user_char_limit=config.memory.user_char_limit,
                memory_dir=get_memories_dir(config.home),
                memory_enabled=config.memory.memory_enabled,
                user_profile_enabled=config.memory.user_profile_enabled,
            )
            self.memory_store.load_from_disk()
        else:
            self.memory_store = None

        self.valid_tool_names: set[str] = set(self.registry.available_names(allowed=self.allowed_tools))
        self.messages: list[dict[str, Any]] = []
        self._cached_system_prompt: str | None = cached_system_prompt

        # 会话管理
        self.session_id: str = ""
        if self.db is not None:
            if session_id and self.db.get_session(session_id) is not None:
                self.session_id = session_id
                self.messages = self.db.get_messages(session_id)
                stored_sp = self.db.get_system_prompt(session_id)
                if stored_sp and self._cached_system_prompt is None:
                    self._cached_system_prompt = stored_sp
            else:
                self.session_id = self.db.create_session(session_id=session_id, model=self.model)
        else:
            self.session_id = session_id or "ephemeral"

        # 计数器（跨 turn 累计）
        self._iters_since_skill: int = 0
        self._turns_since_memory: int = 0
        self._skill_nudge_interval: int = int(config.skills.creation_nudge_interval)
        self._memory_nudge_interval: int = int(config.memory.nudge_interval)

        # 三阶段上下文压缩器
        self.compressor = ContextCompressor(
            client=self.client,
            context_length=config.model.context_length,
            threshold_percent=config.compression.threshold,
            summary_target_ratio=config.compression.target_ratio,
            protect_first_n=config.compression.protect_first_n,
            protect_last_n=config.compression.protect_last_n,
            min_savings_pct=config.compression.min_savings_pct,
            breaker_strikes=config.compression.breaker_strikes,
            summary_failure_cooldown_seconds=config.compression.summary_failure_cooldown_seconds,
            db=self.db,
            session_id=self.session_id if self.db is not None else None,
        )

        # 可观测统计与跨线程通知队列
        self.usage_totals = Usage()
        self.api_call_count: int = 0
        self.notifications: queue.Queue[str] = queue.Queue()
        self._bg_review_thread: threading.Thread | None = None

    def push_notification(self, text: str) -> None:
        self.notifications.put(text)

    def drain_notifications(self) -> list[str]:
        items: list[str] = []
        while True:
            try:
                items.append(self.notifications.get_nowait())
            except queue.Empty:
                break
        return items

    def _build_and_cache_system_prompt(self) -> str:
        prompt = build_system_prompt(
            available_tools=self.valid_tool_names,
            memory_store=self.memory_store,
            skills_dir=self.skills_dir,
            model=self.model,
            memory_enabled=self.config.memory.memory_enabled,
            user_profile_enabled=self.config.memory.user_profile_enabled,
            cwd=self.cwd,
        )
        self._cached_system_prompt = prompt
        if self.db is not None and self.session_id:
            self.db.set_system_prompt(self.session_id, prompt)
        return prompt

    def ensure_system_prompt(self) -> str:
        """一个 session 内仅构建一次并缓存（续接会话时复用 DB 中持久化版本）。"""
        if self._cached_system_prompt is not None:
            return self._cached_system_prompt
        return self._build_and_cache_system_prompt()

    def start_new_session(self, *, reason: str = "new") -> str:
        """显式开启新会话：刷新记忆快照与技能索引、重置熔断计数与对话历史。"""
        if self.db is not None and self.session_id:
            self.db.end_session(self.session_id, reason=reason)
            self.session_id = self.db.create_session(model=self.model)
        self.messages = []
        self._cached_system_prompt = None
        self._iters_since_skill = 0
        self._turns_since_memory = 0
        if self.memory_store is not None:
            self.memory_store.load_from_disk()
        self.compressor.on_session_reset(self.session_id if self.db is not None else None)
        self.ensure_system_prompt()
        return self.session_id

    def _make_tool_context(self) -> ToolContext:
        return ToolContext(
            session_id=self.session_id,
            home=self.config.home,
            config=self.config,
            memory_store=self.memory_store,
            session_db=self.db,
            skills_dir=self.skills_dir,
            agent=self,
            background_review=self.background_review,
            curator_mode=self.curator_mode,
            cwd=self.cwd,
        )

    def _call_model(
        self,
        request_messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        if self._aux_task:
            return self.client.call_aux(self._aux_task, request_messages, tools=tools or None)
        return self.client.chat(
            model=self.model,
            messages=request_messages,
            tools=tools or None,
            on_delta=on_delta,
        )

    def _record_message(self, msg: dict[str, Any]) -> None:
        self.messages.append(msg)
        if self.db is not None and self.session_id:
            self.db.append_message(
                self.session_id,
                msg["role"],
                content=msg.get("content"),
                tool_call_id=msg.get("tool_call_id"),
                tool_calls=msg.get("tool_calls"),
                tool_name=msg.get("name"),
            )

    def compress_now(self, *, force: bool = True, manual: bool = True) -> CompressResult:
        """执行压缩（手动 /compress 或内部自动触发共用）。"""
        sys_prompt = self.ensure_system_prompt()
        full_msgs = [{"role": "system", "content": sys_prompt}, *self.messages]
        result = self.compressor.compress(full_msgs, force=force, manual=manual)

        # 剥离头部 system 消息后写回内存对话列表
        new_body = [m for m in result.messages if m.get("role") != "system"]
        self.messages = new_body

        if result.stage == "prune_only":
            # 阶段 1 已足够：不拆 session，不重建 system prompt（完整保留前缀缓存）
            self.compressor.last_prompt_tokens = result.post_tokens
            self.push_notification(
                f"✂ 上下文阶段1剪枝：清理 {result.pruned_count} 条旧工具输出"
                f"（~{result.pre_tokens:,} → ~{result.post_tokens:,} tokens，零 LLM 调用）"
            )
            return result

        if result.stage == "summary":
            # 阶段 2 完成：拆分新 session（继承熔断计数）、持久化压缩后消息、重建 system prompt
            if self.db is not None and self.session_id:
                old_sid = self.session_id
                self.db.end_session(old_sid, reason="compression")
                new_sid = self.db.create_session(model=self.model, parent_session_id=old_sid)
                self.session_id = new_sid
                self.compressor.bind_session(new_sid, load_count=False)
                self.db.set_compression_ineffective_count(new_sid, self.compressor.ineffective_compression_count)
                for msg in self.messages:
                    self.db.append_message(
                        new_sid,
                        msg["role"],
                        content=msg.get("content"),
                        tool_call_id=msg.get("tool_call_id"),
                        tool_calls=msg.get("tool_calls"),
                        tool_name=msg.get("name"),
                    )

            # 压缩后是唯一允许在会话中途刷新冻结记忆快照与技能索引的时机
            if self.memory_store is not None:
                self.memory_store.load_from_disk()
            self._build_and_cache_system_prompt()
            self.compressor.last_prompt_tokens = estimate_tokens(
                [{"role": "system", "content": self.ensure_system_prompt()}, *self.messages]
            )
            self.push_notification(
                f"🗜 上下文已压缩：~{result.pre_tokens:,} → ~{result.post_tokens:,} tokens"
                f"（节省 {result.savings_pct:.0f}%）"
            )
            return result

        return result

    def _fill_missing_tool_placeholders_after_interrupt(self) -> None:
        if not self.messages:
            return
        last = self.messages[-1]
        if last.get("role") == "assistant" and last.get("tool_calls"):
            for tc in last["tool_calls"]:
                fn = tc.get("function") or {}
                self._record_message(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn.get("name", ""),
                        "content": json.dumps({"error": "interrupted by user"}, ensure_ascii=False),
                    }
                )

    def run_conversation(
        self,
        user_message: str,
        *,
        on_text_delta: Callable[[str], None] | None = None,
    ) -> TurnResult:
        """执行一个完整用户轮次的 tool-calling 主循环（支持流式增量回调）。"""
        sys_prompt = self.ensure_system_prompt()
        if not self.is_fork and "memory" in self.valid_tool_names:
            self._turns_since_memory += 1

        self._record_message({"role": "user", "content": user_message})

        tool_schemas = self.registry.get_tool_schemas(allowed=self.allowed_tools)
        turn_usage = Usage()
        tool_iterations = 0
        final_text = ""
        interrupted = False
        compressions: list[CompressResult] = []
        delta_cb = None if (self.is_fork or self.quiet) else (on_text_delta or self.on_text_delta)
        streamed_any = False

        def _tracked_delta(chunk: str) -> None:
            nonlocal streamed_any
            streamed_any = True
            if delta_cb is not None:
                delta_cb(chunk)

        active_delta = _tracked_delta if delta_cb is not None else None

        try:
            for _ in range(self.max_iterations):
                # 压缩前置检查（非 fork 且启用自动压缩）
                if not self.is_fork and self.config.compression.enabled:
                    cur_sys = self.ensure_system_prompt()
                    est_tokens = max(
                        self.compressor.last_prompt_tokens,
                        estimate_tokens([{"role": "system", "content": cur_sys}, *self.messages]),
                    )
                    should_comp, block_reason = self.compressor.should_compress(est_tokens)
                    if should_comp:
                        comp_res = self.compress_now(force=False, manual=False)
                        compressions.append(comp_res)
                    elif block_reason == "ineffective" and not self.compressor._notified_ineffective:
                        self.compressor._notified_ineffective = True
                        self.push_notification(
                            f"⚠ 连续 {self.config.compression.breaker_strikes} 次压缩收益低于 "
                            f"{self.config.compression.min_savings_pct:.0f}%，已暂停本会话的自动压缩；"
                            "可用 /compress 手动压缩或 /new 开始新会话"
                        )

                req_messages = [{"role": "system", "content": self.ensure_system_prompt()}, *self.messages]
                try:
                    resp = self._call_model(req_messages, tool_schemas, on_delta=active_delta)
                except ContextTooLongError:
                    if self.is_fork:
                        raise
                    comp_res = self.compress_now(force=True, manual=False)
                    compressions.append(comp_res)
                    req_messages = [{"role": "system", "content": self.ensure_system_prompt()}, *self.messages]
                    resp = self._call_model(req_messages, tool_schemas, on_delta=active_delta)

                self.api_call_count += 1
                self.usage_totals.add(resp.usage)
                turn_usage.add(resp.usage)
                if resp.usage.prompt_tokens > 0:
                    self.compressor.last_prompt_tokens = resp.usage.prompt_tokens

                assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if resp.tool_calls:
                    assistant_msg["tool_calls"] = resp.tool_calls
                self._record_message(assistant_msg)

                if not resp.tool_calls:
                    final_text = resp.content or ""
                    break

                # 工具调用迭代计数器：仅在产生实际工具调用的迭代后递增（跨 turn 累计，skill_manage 成功后清零）
                tool_iterations += 1
                if not self.is_fork and self._skill_nudge_interval > 0 and "skill_manage" in self.valid_tool_names:
                    self._iters_since_skill += 1

                ctx = self._make_tool_context()
                for tc in resp.tool_calls:
                    fn = tc.get("function") or {}
                    tname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (json.JSONDecodeError, TypeError):
                        parsed_args = {}
                    if self.on_tool_call:
                        self.on_tool_call(tname, parsed_args)

                    result_str = self.registry.dispatch(tname, raw_args, ctx, allowed=self.allowed_tools)
                    if self.on_tool_result:
                        self.on_tool_result(tname, parsed_args, result_str)

                    self._record_message(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": tname,
                            "content": result_str,
                        }
                    )
        except KeyboardInterrupt:
            interrupted = True
            self._fill_missing_tool_placeholders_after_interrupt()

        # Turn 结束：按计数条件异步派生后台审查守护线程
        if not self.is_fork and final_text and not interrupted:
            review_memory, review_skills = decide_reviews(self)
            if review_memory or review_skills:
                spawn_background_review(
                    self,
                    list(self.messages),
                    review_memory=review_memory,
                    review_skills=review_skills,
                )

        return TurnResult(
            final_text=final_text,
            tool_iterations=tool_iterations,
            interrupted=interrupted,
            usage=turn_usage,
            compressions=compressions,
            streamed=streamed_any,
        )

    def format_usage_summary(self) -> str:
        prompt = self.usage_totals.prompt_tokens
        cached = self.usage_totals.cached_tokens
        rate = (cached / prompt * 100.0) if prompt > 0 else 0.0
        return (
            f"请求 {self.api_call_count} 次 · "
            f"prompt {prompt:,} · "
            f"缓存命中 {cached:,} ({rate:.1f}%) · "
            f"completion {self.usage_totals.completion_tokens:,}"
        )
