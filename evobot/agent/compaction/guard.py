"""压缩阶段 3：防震荡熔断器与摘要失败冷却守卫。"""

from __future__ import annotations

import time
from dataclasses import dataclass

from evobot.constants import INEFFECTIVE_BREAKER_STRIKES


def is_tripped(ineffective_count: int, strikes: int = INEFFECTIVE_BREAKER_STRIKES) -> bool:
    """连续无效压缩次数达到阈值（默认 2 次）即触发熔断。"""
    return int(ineffective_count) >= int(strikes)


@dataclass(frozen=True)
class GuardSnapshot:
    summary_failure_cooldown_until: float = 0.0
    ineffective_count: int = 0
    breaker_strikes: int = INEFFECTIVE_BREAKER_STRIKES


def evaluate_guard(
    snapshot: GuardSnapshot,
    *,
    ignore_guard: bool = False,
    now_monotonic: float | None = None,
) -> tuple[bool, str | None]:
    """判定是否允许自动压缩。

    返回 ``(allowed, block_reason)``；允许时 ``block_reason`` 为 None。
    """
    if ignore_guard:
        return True, None
    now = time.monotonic() if now_monotonic is None else now_monotonic
    if now < snapshot.summary_failure_cooldown_until:
        remaining = max(1, int(snapshot.summary_failure_cooldown_until - now))
        return False, f"cooldown:{remaining}s"
    if is_tripped(snapshot.ineffective_count, snapshot.breaker_strikes):
        return False, "ineffective"
    return True, None
