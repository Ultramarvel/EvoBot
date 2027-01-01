"""三阶段上下文压缩编排器：确定性剪枝 -> 首尾保留中段摘要 -> 防震荡熔断。"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass
from typing import Any

from evobot.agent.compaction.guard import GuardSnapshot, evaluate_guard, is_tripped
from evobot.agent.compaction.prune import (
    estimate_msg_tokens,
    estimate_tokens,
    prune_old_tool_results,
)
from evobot.agent.compaction.summary import fallback_placeholder, summarize_middle
from evobot.agent.llm_client import LLMClient
from evobot.constants import (
    DEFAULT_COMPRESSION_THRESHOLD,
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_MIN_SAVINGS_PCT,
    DEFAULT_PROTECT_FIRST_N,
    DEFAULT_PROTECT_LAST_N,
    DEFAULT_SUMMARY_TARGET_RATIO,
    INEFFECTIVE_BREAKER_STRIKES,
    SUMMARY_FAILURE_COOLDOWN_SECONDS,
)
from evobot.state.session_db import SessionDB

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CutPlan:
    head_end: int
    tail_start: int


@dataclass
class CompressResult:
    messages: list[dict[str, Any]]
    stage: str  # "noop" | "prune_only" | "summary"
    pre_tokens: int
    post_tokens: int
    pruned_count: int
    savings_pct: float
    summary_text: str | None = None
    used_fallback: bool = False


def plan_cut(
    messages: list[dict[str, Any]],
    *,
    protect_first_n: int,
    tail_token_budget: int,
    protect_last_n: int = DEFAULT_PROTECT_LAST_N,
) -> CutPlan | None:
    """计算首尾保护切分边界，保证 tool_call 与 tool 结果成组且最近 user 消息位于尾部。"""
    n = len(messages)
    if n < protect_first_n + 3:
        return None

    # 1) 头部保护：前 protect_first_n 条，对齐到不拆散 tool_call/tool 组
    head_end = min(max(0, protect_first_n), n)
    while head_end < n and messages[head_end].get("role") == "tool":
        head_end += 1

    # 2) 尾部保护：按 tail_token_budget 回溯，至少保留 3 条且不超过 protect_last_n（除非需要包含最近 user）
    tail_start = n
    acc = 0
    while tail_start > head_end:
        kept = n - tail_start
        cost = estimate_msg_tokens(messages[tail_start - 1])
        if kept >= 3 and (acc + cost > tail_token_budget or kept >= protect_last_n):
            break
        acc += cost
        tail_start -= 1

    # 3) 确保最近一条 user 消息位于尾部
    last_user_idx: int | None = None
    for idx in range(n - 1, -1, -1):
        if messages[idx].get("role") == "user":
            last_user_idx = idx
            break
    if last_user_idx is not None and last_user_idx < tail_start:
        tail_start = max(head_end, last_user_idx)

    # 4) 若 tail_start 落在 tool 消息上，向前移到对应 assistant(tool_calls) 之前
    while tail_start > head_end and messages[tail_start].get("role") == "tool":
        tail_start -= 1
    if tail_start > head_end and tail_start < n:
        # 如果前一条是带有 tool_calls 且紧接着 tool 消息，确保不被拆散
        if messages[tail_start].get("role") == "tool":
            while tail_start > head_end and messages[tail_start - 1].get("role") != "assistant":
                tail_start -= 1
            if tail_start > head_end:
                tail_start -= 1

    if tail_start - head_end < 2:
        return None
    return CutPlan(head_end=head_end, tail_start=tail_start)


def sanitize_tool_pairs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """修复压缩后可能出现的孤儿 tool 结果或缺失结果的 tool_calls，防止 API 400。"""
    cleaned: list[dict[str, Any]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = copy.deepcopy(messages[i])
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            cleaned.append(msg)
            expected_ids: list[tuple[str, str]] = []
            for tc in msg["tool_calls"]:
                tc_id = str(tc.get("id") or "")
                fn_name = str((tc.get("function") or {}).get("name") or "")
                if tc_id:
                    expected_ids.append((tc_id, fn_name))
            expected_set = {tid for tid, _ in expected_ids}

            # 收集紧随其后的匹配 tool 结果
            found_by_id: dict[str, dict[str, Any]] = {}
            j = i + 1
            while j < n and messages[j].get("role") == "tool":
                tmsg = copy.deepcopy(messages[j])
                tid = str(tmsg.get("tool_call_id") or "")
                if tid in expected_set and tid not in found_by_id:
                    found_by_id[tid] = tmsg
                # 不在 expected_set 中的孤儿 tool 直接丢弃
                j += 1

            for tid, fn_name in expected_ids:
                if tid in found_by_id:
                    cleaned.append(found_by_id[tid])
                else:
                    synth: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": tid,
                        "content": "[Result from earlier context was compacted]",
                    }
                    if fn_name:
                        synth["name"] = fn_name
                    cleaned.append(synth)
            i = j
            continue

        if role == "tool":
            # 没有前置 assistant(tool_calls) 的孤儿 tool，丢弃
            i += 1
            continue

        cleaned.append(msg)
        i += 1
    return cleaned


class ContextCompressor:
    """三阶段上下文压缩编排器。"""

    def __init__(
        self,
        *,
        client: LLMClient,
        context_length: int = DEFAULT_CONTEXT_LENGTH,
        threshold_percent: float = DEFAULT_COMPRESSION_THRESHOLD,
        summary_target_ratio: float = DEFAULT_SUMMARY_TARGET_RATIO,
        protect_first_n: int = DEFAULT_PROTECT_FIRST_N,
        protect_last_n: int = DEFAULT_PROTECT_LAST_N,
        min_savings_pct: float = DEFAULT_MIN_SAVINGS_PCT,
        breaker_strikes: int = INEFFECTIVE_BREAKER_STRIKES,
        summary_failure_cooldown_seconds: float = SUMMARY_FAILURE_COOLDOWN_SECONDS,
        db: SessionDB | None = None,
        session_id: str | None = None,
    ) -> None:
        self.client = client
        self.context_length = int(context_length)
        self.threshold_percent = float(threshold_percent)
        self.summary_target_ratio = float(summary_target_ratio)
        self.protect_first_n = int(protect_first_n)
        self.protect_last_n = int(protect_last_n)
        self.min_savings_pct = float(min_savings_pct)
        self.breaker_strikes = int(breaker_strikes)
        self.summary_failure_cooldown_seconds = float(summary_failure_cooldown_seconds)

        self.db = db
        self.session_id = session_id

        self.last_prompt_tokens: int = 0
        self.compression_count: int = 0
        self._previous_summary: str | None = None
        self._last_compression_savings_pct: float = 100.0
        self._ineffective_compression_count: int = 0
        self._summary_failure_cooldown_until: float = 0.0
        self._notified_ineffective: bool = False

        if self.db is not None and self.session_id:
            self._ineffective_compression_count = self.db.get_compression_ineffective_count(self.session_id)

    @property
    def threshold_tokens(self) -> int:
        return max(1, int(self.context_length * self.threshold_percent))

    @property
    def tail_token_budget(self) -> int:
        return max(1, int(self.threshold_tokens * self.summary_target_ratio))

    @property
    def ineffective_compression_count(self) -> int:
        return self._ineffective_compression_count

    @property
    def last_compression_savings_pct(self) -> float:
        return self._last_compression_savings_pct

    @property
    def is_breaker_tripped(self) -> bool:
        return is_tripped(self._ineffective_compression_count, self.breaker_strikes)

    def bind_session(self, session_id: str | None, *, load_count: bool = True) -> None:
        self.session_id = session_id
        if load_count and self.db is not None and session_id:
            self._ineffective_compression_count = self.db.get_compression_ineffective_count(session_id)

    def on_session_reset(self, session_id: str | None = None) -> None:
        self.session_id = session_id
        self.last_prompt_tokens = 0
        self.compression_count = 0
        self._previous_summary = None
        self._last_compression_savings_pct = 100.0
        self._ineffective_compression_count = 0
        self._summary_failure_cooldown_until = 0.0
        self._notified_ineffective = False
        if self.db is not None and session_id:
            self.db.set_compression_ineffective_count(session_id, 0)

    def _persist_ineffective_count(self) -> None:
        if self.db is not None and self.session_id:
            self.db.set_compression_ineffective_count(self.session_id, self._ineffective_compression_count)

    def should_compress(
        self,
        prompt_tokens: int | None = None,
        *,
        ignore_guard: bool = False,
        now_monotonic: float | None = None,
    ) -> tuple[bool, str | None]:
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        if tokens < self.threshold_tokens:
            return False, None
        snap = GuardSnapshot(
            summary_failure_cooldown_until=self._summary_failure_cooldown_until,
            ineffective_count=self._ineffective_compression_count,
            breaker_strikes=self.breaker_strikes,
        )
        return evaluate_guard(snap, ignore_guard=ignore_guard, now_monotonic=now_monotonic)

    def after_compress(self, pre_tokens: int, post_tokens: int, *, manual: bool = False) -> float:
        savings = ((pre_tokens - post_tokens) / pre_tokens * 100.0) if pre_tokens > 0 else 0.0
        self._last_compression_savings_pct = savings
        if not manual:
            if savings < self.min_savings_pct:
                self._ineffective_compression_count += 1
            else:
                self._ineffective_compression_count = 0
                self._notified_ineffective = False
            self._persist_ineffective_count()
        return savings

    def compress(
        self,
        messages: list[dict[str, Any]],
        *,
        force: bool = False,
        manual: bool = False,
        now_monotonic: float | None = None,
    ) -> CompressResult:
        """执行三阶段压缩：先确定性剪枝，不足则分段摘要，最后评估熔断。"""
        pre_tokens = estimate_tokens(messages)
        cut = plan_cut(
            messages,
            protect_first_n=self.protect_first_n,
            tail_token_budget=self.tail_token_budget,
            protect_last_n=self.protect_last_n,
        )

        # 阶段 1：确定性工具结果剪枝（零 LLM 调用）
        prune_tail = cut.tail_start if cut is not None else max(self.protect_first_n, len(messages) - 3)
        pruned_msgs, pruned_count = prune_old_tool_results(
            messages,
            protect_first_n=self.protect_first_n,
            tail_start=prune_tail,
        )
        pruned_tokens = estimate_tokens(pruned_msgs)
        if pruned_count > 0 and pruned_tokens < self.threshold_tokens and not force:
            savings = self.after_compress(pre_tokens, pruned_tokens, manual=manual)
            self.compression_count += 1
            return CompressResult(
                messages=pruned_msgs,
                stage="prune_only",
                pre_tokens=pre_tokens,
                post_tokens=pruned_tokens,
                pruned_count=pruned_count,
                savings_pct=savings,
            )

        # 阶段 2：首尾保留、中段摘要
        cut2 = plan_cut(
            pruned_msgs,
            protect_first_n=self.protect_first_n,
            tail_token_budget=self.tail_token_budget,
            protect_last_n=self.protect_last_n,
        )
        if cut2 is None:
            savings = self.after_compress(pre_tokens, pruned_tokens, manual=manual)
            stage = "prune_only" if pruned_count > 0 else "noop"
            return CompressResult(
                messages=pruned_msgs,
                stage=stage,
                pre_tokens=pre_tokens,
                post_tokens=pruned_tokens,
                pruned_count=pruned_count,
                savings_pct=savings,
            )

        head = pruned_msgs[: cut2.head_end]
        middle = pruned_msgs[cut2.head_end : cut2.tail_start]
        tail = pruned_msgs[cut2.tail_start :]

        middle_tokens = estimate_tokens(middle)
        max_summary_tokens = max(2000, min(int(middle_tokens * 0.20), 12000))

        now = time.monotonic() if now_monotonic is None else now_monotonic
        used_fallback = False
        if now < self._summary_failure_cooldown_until:
            summary_text = fallback_placeholder(len(middle))
            used_fallback = True
        else:
            try:
                summary_text = summarize_middle(
                    self.client,
                    middle,
                    previous_summary=self._previous_summary,
                    max_tokens=max_summary_tokens,
                )
            except Exception as exc:
                logger.warning(
                    "Context summarizer failed (%s); entering %.0fs cooldown with static placeholder",
                    exc,
                    self.summary_failure_cooldown_seconds,
                )
                self._summary_failure_cooldown_until = now + self.summary_failure_cooldown_seconds
                summary_text = fallback_placeholder(len(middle))
                used_fallback = True

        # 选择不破坏角色交替的摘要消息角色，同时完整保留 head 与 tail 原样消息
        summary_role = "user"
        if head and head[-1].get("role") == "user" and (not tail or tail[0].get("role") != "assistant"):
            summary_role = "assistant"
        summary_msg = {"role": summary_role, "content": summary_text}

        assembled = sanitize_tool_pairs(head + [summary_msg] + tail)
        if not used_fallback:
            self._previous_summary = summary_text

        post_tokens = estimate_tokens(assembled)
        # 阶段 3：收益评估与防震荡熔断更新
        savings = self.after_compress(pre_tokens, post_tokens, manual=manual)
        self.compression_count += 1
        return CompressResult(
            messages=assembled,
            stage="summary",
            pre_tokens=pre_tokens,
            post_tokens=post_tokens,
            pruned_count=pruned_count,
            savings_pct=savings,
            summary_text=summary_text,
            used_fallback=used_fallback,
        )
