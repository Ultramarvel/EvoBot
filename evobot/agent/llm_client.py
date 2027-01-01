"""OpenAI 兼容 LLM 客户端、辅助模型路由与测试用 FakeLLM。"""

from __future__ import annotations

import copy
import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from evobot.config import AppConfig

logger = logging.getLogger(__name__)


class ContextTooLongError(RuntimeError):
    """Provider 报告上下文超过模型最大长度窗口。"""


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    def add(self, other: Usage) -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.cached_tokens += other.cached_tokens


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Usage = field(default_factory=Usage)
    raw: Any = None


class LLMClient(Protocol):
    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse: ...

    def call_aux(
        self,
        task: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse: ...


_CONTEXT_ERROR_MARKERS = (
    "context_length_exceeded",
    "maximum context length",
    "maximum context",
    "context window",
    "prompt is too long",
    "too many tokens",
    "input length",
)


def _is_context_too_long_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _CONTEXT_ERROR_MARKERS)


def _extract_cached_tokens(usage_obj: Any) -> int:
    if usage_obj is None:
        return 0
    details = getattr(usage_obj, "prompt_tokens_details", None)
    if details is not None:
        val = getattr(details, "cached_tokens", None)
        if isinstance(val, int):
            return val
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            return details["cached_tokens"]
    # DeepSeek 等 OpenAI 兼容服务返回的顶层字段
    alt = getattr(usage_obj, "prompt_cache_hit_tokens", None)
    if isinstance(alt, int):
        return alt
    return 0


class OpenAICompatClient:
    """OpenAI 兼容 Chat Completions 客户端，支持重试、缓存用量解析与 auxiliary 路由。"""

    def __init__(self, config: AppConfig, *, max_retries: int = 3) -> None:
        self.config = config
        self.max_retries = max_retries
        self._clients: dict[tuple[str, str], Any] = {}

    def _get_client(self, base_url: str, api_key: str) -> Any:
        key = (base_url, api_key)
        client = self._clients.get(key)
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key or "EMPTY")
            self._clients[key] = client
        return client

    def _call_with_client(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        import openai

        client = self._get_client(base_url, api_key)
        kwargs: dict[str, Any] = {"model": model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if temperature is not None:
            kwargs["temperature"] = temperature

        use_stream = on_delta is not None
        if use_stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

        retryable = (
            openai.RateLimitError,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        )

        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = client.chat.completions.create(**kwargs)
                if use_stream:
                    return self._consume_stream(raw, on_delta=on_delta)
                return self._parse_response(raw)
            except openai.BadRequestError as exc:
                if _is_context_too_long_error(exc):
                    raise ContextTooLongError(str(exc)) from exc
                # 兼容不支持 stream_options 的 OpenAI 兼容服务端
                if use_stream and "stream_options" in kwargs and "stream_options" in str(exc).lower():
                    kwargs.pop("stream_options", None)
                    raw = client.chat.completions.create(**kwargs)
                    return self._consume_stream(raw, on_delta=on_delta)
                raise
            except retryable as exc:
                last_exc = exc
                if attempt + 1 >= self.max_retries:
                    raise
                delay = float(2**attempt)
                logger.warning("LLM transient error (%s); retrying in %.1fs", exc, delay)
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _consume_stream(
        stream: Any,
        *,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        """消费流式分块，实时回调文本增量，并完整聚合 tool_calls（含 Gemini extra_content）与 usage。"""
        content_parts: list[str] = []
        tool_calls_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason = "stop"
        usage = Usage()
        next_fallback_idx = 0

        for chunk in stream:
            usage_raw = getattr(chunk, "usage", None)
            if usage_raw is not None:
                usage = Usage(
                    prompt_tokens=int(getattr(usage_raw, "prompt_tokens", 0) or 0),
                    completion_tokens=int(getattr(usage_raw, "completion_tokens", 0) or 0),
                    cached_tokens=_extract_cached_tokens(usage_raw),
                )
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish_reason = str(choice.finish_reason)
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue

            text_piece = getattr(delta, "content", None)
            if text_piece:
                content_parts.append(text_piece)
                if on_delta is not None:
                    on_delta(text_piece)

            raw_tcs = getattr(delta, "tool_calls", None) or []
            for pos, tc in enumerate(raw_tcs):
                dumped: dict[str, Any] = {}
                if hasattr(tc, "model_dump"):
                    try:
                        maybe = tc.model_dump(exclude_none=True)
                        if isinstance(maybe, dict):
                            dumped = maybe
                    except Exception:
                        dumped = {}

                idx = dumped.get("index")
                if idx is None:
                    idx = getattr(tc, "index", None)
                if idx is None:
                    tc_id = dumped.get("id") or getattr(tc, "id", None)
                    if tc_id:
                        idx = next_fallback_idx
                        next_fallback_idx += 1
                    else:
                        idx = pos

                slot = tool_calls_by_idx.setdefault(
                    int(idx),
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                tc_id = dumped.get("id") or getattr(tc, "id", None)
                if tc_id:
                    slot["id"] = str(tc_id)
                tc_type = dumped.get("type") or getattr(tc, "type", None)
                if tc_type:
                    slot["type"] = str(tc_type)

                fn_dump = dumped.get("function") if isinstance(dumped.get("function"), dict) else {}
                fn_obj = getattr(tc, "function", None)
                fn_name = fn_dump.get("name") or (getattr(fn_obj, "name", None) if fn_obj else None)
                fn_args = fn_dump.get("arguments")
                if fn_args is None and fn_obj is not None:
                    fn_args = getattr(fn_obj, "arguments", None)
                if fn_name:
                    slot["function"]["name"] += str(fn_name)
                if fn_args:
                    slot["function"]["arguments"] += str(fn_args)

                extra = dumped.get("extra_content")
                if extra is None:
                    extra = getattr(tc, "extra_content", None)
                if extra is not None:
                    slot["extra_content"] = extra

        tool_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_idx):
            slot = tool_calls_by_idx[idx]
            if not slot["function"]["arguments"]:
                slot["function"]["arguments"] = "{}"
            tool_calls.append(slot)

        full_text = "".join(content_parts)
        return LLMResponse(
            content=full_text if content_parts else None,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            raw=None,
        )

    @staticmethod
    def _parse_response(raw: Any) -> LLMResponse:
        choice = raw.choices[0]
        msg = choice.message
        tool_calls: list[dict[str, Any]] = []
        if getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                dumped: dict[str, Any] | None = None
                if hasattr(tc, "model_dump"):
                    try:
                        dumped = tc.model_dump(exclude_none=True)
                    except Exception:
                        dumped = None
                if isinstance(dumped, dict) and "id" in dumped and "function" in dumped:
                    dumped.setdefault("type", "function")
                    dumped["function"]["arguments"] = dumped["function"].get("arguments") or "{}"
                    tool_calls.append(dumped)
                else:
                    tc_dict: dict[str, Any] = {
                        "id": tc.id,
                        "type": getattr(tc, "type", "function") or "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    extra = getattr(tc, "extra_content", None)
                    if extra is not None:
                        tc_dict["extra_content"] = extra
                    tool_calls.append(tc_dict)

        usage_raw = getattr(raw, "usage", None)
        usage = Usage(
            prompt_tokens=int(getattr(usage_raw, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage_raw, "completion_tokens", 0) or 0),
            cached_tokens=_extract_cached_tokens(usage_raw),
        )
        return LLMResponse(
            content=getattr(msg, "content", None),
            tool_calls=tool_calls,
            finish_reason=getattr(choice, "finish_reason", "stop") or "stop",
            usage=usage,
            raw=raw,
        )

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        return self._call_with_client(
            base_url=self.config.model.base_url,
            api_key=self.config.model.resolve_api_key(),
            model=model or self.config.model.default,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            on_delta=on_delta,
        )

    def call_aux(
        self,
        task: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        aux_cfg = self.config.auxiliary.for_task(task)
        model = aux_cfg.model or self.config.model.default
        base_url = aux_cfg.base_url or self.config.model.base_url
        if aux_cfg.api_key_env:
            api_key = os.environ.get(aux_cfg.api_key_env, "") or self.config.model.resolve_api_key()
        else:
            api_key = self.config.model.resolve_api_key()
        return self._call_with_client(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
        )


ScriptItem = LLMResponse | Exception | Callable[[dict[str, Any]], LLMResponse]


class FakeLLM:
    """脚本化 LLM 测试替身：按序返回预设响应并完整记录每次调用入参。"""

    def __init__(
        self,
        script: Sequence[ScriptItem] | None = None,
        *,
        aux_script: Sequence[ScriptItem] | None = None,
        default_response: LLMResponse | None = None,
    ) -> None:
        self._script: deque[ScriptItem] = deque(script or [])
        self._aux_script: deque[ScriptItem] | None = deque(aux_script) if aux_script is not None else None
        self._default = default_response or LLMResponse(content="OK")
        self.calls: list[dict[str, Any]] = []
        self.aux_calls: list[dict[str, Any]] = []

    def push(self, *items: ScriptItem) -> None:
        self._script.extend(items)

    def push_aux(self, *items: ScriptItem) -> None:
        if self._aux_script is None:
            self._aux_script = deque()
        self._aux_script.extend(items)

    def _next(self, queue: deque[ScriptItem], call_record: dict[str, Any]) -> LLMResponse:
        if not queue:
            return copy.deepcopy(self._default)
        item = queue.popleft()
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(call_record)
        return copy.deepcopy(item)

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        rec = {
            "model": model,
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": on_delta is not None,
            "task": "chat",
        }
        self.calls.append(rec)
        resp = self._next(self._script, rec)
        if on_delta is not None and resp.content:
            mid = max(1, len(resp.content) // 2)
            for piece in (resp.content[:mid], resp.content[mid:]):
                if piece:
                    on_delta(piece)
        return resp

    def call_aux(
        self,
        task: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        rec = {
            "model": f"aux:{task}",
            "messages": copy.deepcopy(messages),
            "tools": copy.deepcopy(tools),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "task": task,
        }
        self.aux_calls.append(rec)
        if self._aux_script is not None:
            return self._next(self._aux_script, rec)
        self.calls.append(rec)
        return self._next(self._script, rec)
