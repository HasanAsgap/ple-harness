# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""llm_client.py — OpenAI-compatible streaming model client.

Reads the evaluator-injected environment (MODEL_BASE_URL / MODEL_API_KEY /
MODEL_NAME, mirrored as OPENAI_*). Handles the model quirks documented in
the competition rules:

- Claude models reject ``temperature``/``top_p``/``top_k`` and
  ``thinking`` blocks with ``budget_tokens`` -> strip them, set a generous
  ``max_tokens`` instead. Cache a prompt prefix only where the request
  marks it: ``cache_control: {"type": "ephemeral"}`` on the system prompt
  and on the newest message (4 marks max).
- Gemini 4 Argon accepts a thinking level via ``reasoning_effort``
  (low/medium/high) and returns HTTP 400 if given ``thinkingBudget`` ->
  never send ``thinkingBudget``; keep ``max_tokens`` <= 65_536.
- Never retry HTTP 400. Retry 429 / 5xx / dropped streams with
  exponential backoff + jitter (max 5 attempts).
- Stream long calls so the egress proxy (30 min idle close) stays alive.
- No provider-hosted tools are ever requested.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional

MAX_RETRIES = 5
BACKOFF_BASE_SEC = 1.0
BACKOFF_MAX_SEC = 30.0
DEFAULT_MAX_TOKENS = 32_000
GEMINI_MAX_TOKENS = 65_536


def model_family(model_name: str) -> str:
    name = (model_name or "").lower()
    if "claude" in name:
        return "claude"
    if "gemini" in name:
        return "gemini"
    if "gpt-oss" in name or "qwen" in name or "deepseek" in name:
        return "openai-compat"
    return "openai-compat"


@dataclass
class ChatResult:
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    latency_sec: float = 0.0
    finish_reason: str = ""


class LLMClient:
    """Thin async wrapper over the OpenAI-compatible chat API."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.model = model or os.environ.get("MODEL_NAME") or "gemini-4-neon"
        self.base_url = (
            base_url
            or os.environ.get("MODEL_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL")
            or ""
        )
        self.api_key = api_key or os.environ.get("MODEL_API_KEY") or os.environ.get(
            "OPENAI_API_KEY"
        )
        if not self.base_url:
            raise ValueError("no model base URL: MODEL_BASE_URL/OPENAI_BASE_URL unset")
        self.family = model_family(self.model)
        self.max_tokens = (
            min(max_tokens, GEMINI_MAX_TOKENS) if self.family == "gemini" else max_tokens
        )
        # Default reasoning: highest level per competition rules unless told
        # otherwise ("max" for Claude, "high" for Gemini). We pass it through
        # as reasoning_effort only where the API accepts it.
        self.reasoning_effort = reasoning_effort or (
            "high" if self.family in ("gemini", "openai-compat") else None
        )
        self._client = None  # lazy AsyncOpenAI, built on first use

    def _get_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(
                base_url=self.base_url.rstrip("/") ,
                api_key=self.api_key or "not-needed",
                timeout=1800.0,
                max_retries=0,  # retries handled here, with our own policy
            )
        return self._client

    # -- request shaping ---------------------------------------------------

    def _with_cache_marks(self, messages: list[dict]) -> list[dict]:
        """Claude only: mark system prompt + newest message for prompt caching."""
        if self.family != "claude":
            return messages
        out: list[dict] = []
        for msg in messages:
            out.append(dict(msg))
        # Mark system message.
        for msg in out:
            if msg.get("role") == "system":
                content = msg.get("content")
                if isinstance(content, str):
                    msg["content"] = [
                        {
                            "type": "text",
                            "text": content,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                break
        # Mark newest user/assistant message with text content.
        for msg in reversed(out):
            if msg.get("role") in ("user", "assistant"):
                content = msg.get("content")
                if isinstance(content, str):
                    msg["content"] = [
                        {
                            "type": "text",
                            "text": content,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ]
                break
        return out

    def _build_kwargs(
        self, messages: list[dict], tools: Optional[list[dict]]
    ) -> dict:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": self._with_cache_marks(messages),
            "max_tokens": self.max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        # Model quirks: Claude rejects temperature/top_p/top_k -> never send.
        # Gemini Argon rejects thinkingBudget -> never send; reasoning level
        # goes through reasoning_effort only.
        if self.family != "claude":
            kwargs["temperature"] = 0.2
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs

    # -- one chat call (streaming, with retry) ------------------------------

    async def chat(
        self,
        messages: list[dict],
        tools: Optional[list[dict]] = None,
        on_usage: Optional[Any] = None,
    ) -> ChatResult:
        """Run one streaming chat completion. ``on_usage`` is called with
        (input, output, cache_read) token counts when known."""
        last_exc: Optional[Exception] = None
        for attempt in range(MAX_RETRIES + 1):
            started = time.monotonic()
            try:
                return await self._chat_once(
                    messages, tools, started, on_usage=on_usage
                )
            except _NonRetryable as exc:
                raise exc.inner
            except Exception as exc:  # noqa: BLE001 - retry policy below
                last_exc = exc
                if attempt == MAX_RETRIES:
                    raise
                delay = min(BACKOFF_MAX_SEC, BACKOFF_BASE_SEC * (2**attempt))
                await asyncio.sleep(delay + random.uniform(0, 0.5))
        raise last_exc  # pragma: no cover - unreachable

    async def _chat_once(
        self,
        messages: list[dict],
        tools: Optional[list[dict]],
        started: float,
        on_usage: Optional[Any] = None,
    ) -> ChatResult:
        client = self._get_client()
        try:
            stream = await client.chat.completions.create(
                **self._build_kwargs(messages, tools)
            )
        except Exception as exc:
            if _is_non_retryable(exc):
                raise _NonRetryable(exc)
            raise
        text_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached": 0}
        finish_reason = ""
        try:
            async for chunk in stream:
                if chunk.usage is not None:
                    usage["prompt_tokens"] = chunk.usage.prompt_tokens or 0
                    usage["completion_tokens"] = chunk.usage.completion_tokens or 0
                    details = getattr(chunk.usage, "prompt_tokens_details", None)
                    if details is not None:
                        usage["cached"] = getattr(details, "cached_tokens", 0) or 0
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
                delta = choice.delta
                if delta is None:
                    continue
                if delta.content:
                    text_parts.append(delta.content)
                for tc in delta.tool_calls or []:
                    slot = tool_calls.setdefault(
                        tc.index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.id:
                        slot["id"] = tc.id
                    if tc.function is not None:
                        if tc.function.name:
                            slot["function"]["name"] = tc.function.name
                        if tc.function.arguments:
                            slot["function"]["arguments"] += tc.function.arguments
        except Exception as exc:
            if _is_non_retryable(exc):
                raise _NonRetryable(exc)
            raise
        result = ChatResult(
            text="".join(text_parts),
            tool_calls=[tool_calls[i] for i in sorted(tool_calls)],
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            cache_read_tokens=usage["cached"],
            latency_sec=time.monotonic() - started,
            finish_reason=finish_reason,
        )
        if on_usage is not None:
            await on_usage(
                result.input_tokens, result.output_tokens, result.cache_read_tokens
            )
        return result

    async def chat_text(self, messages: list[dict], **kwargs) -> str:
        """Convenience: one call, text only (no tools)."""
        return (await self.chat(messages, **kwargs)).text


async def chat_cancellable(
    client: "LLMClient",
    bridge: Any,
    messages: list[dict],
    tools: Optional[list[dict]] = None,
    on_usage: Optional[Any] = None,
    poll_sec: float = 0.5,
) -> ChatResult:
    """Run one chat call that aborts promptly when the evaluator cancels.

    The kit's cancel test sends ``cancel`` and expects ``done`` within
    CANCEL_GRACE_SEC (10 s). A plain ``await client.chat(...)`` can block for
    minutes inside a streaming call or a retry backoff, so this wrapper races
    the chat against a watcher that polls ``bridge.cancelled``. On cancel it
    stops the in-flight chat and raises ``taskbridge.Cancelled`` (or
    ``asyncio.CancelledError`` when taskbridge is not importable).
    """
    if bridge is None:
        return await client.chat(messages, tools=tools, on_usage=on_usage)

    async def _watcher() -> None:
        while True:
            if getattr(bridge, "cancelled", False):
                return
            await asyncio.sleep(poll_sec)

    chat_task = asyncio.ensure_future(
        client.chat(messages, tools=tools, on_usage=on_usage)
    )
    watch_task = asyncio.ensure_future(_watcher())
    try:
        done, _ = await asyncio.wait(
            {chat_task, watch_task}, return_when=asyncio.FIRST_COMPLETED
        )
    except asyncio.CancelledError:
        chat_task.cancel()
        watch_task.cancel()
        raise
    if chat_task in done:
        watch_task.cancel()
        return chat_task.result()
    # Cancel arrived first: stop the chat and report cancellation.
    chat_task.cancel()
    try:
        await chat_task
    except (asyncio.CancelledError, Exception):  # noqa: BLE001 - any outcome
        pass
    watch_task.cancel()
    try:
        from taskbridge import Cancelled
    except ImportError:  # pragma: no cover - standalone use
        raise asyncio.CancelledError("task cancelled by evaluator") from None
    raise Cancelled("task cancelled by evaluator")


class _NonRetryable(Exception):
    def __init__(self, inner: Exception) -> None:
        super().__init__(str(inner))
        self.inner = inner


def _is_non_retryable(exc: Exception) -> bool:
    """HTTP 400 (bad request — our fault, never retry) and client errors
    that are not rate limits. 429 and 5xx are retryable."""
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        # No HTTP status: network-level error -> retryable (dropped stream).
        return False
    if status == 400:
        return True
    if status == 429:
        return False
    if 500 <= status < 600:
        return False
    return True


def parse_tool_arguments(raw: str) -> dict:
    """Parse a tool-call arguments JSON string; {} on failure (never crash)."""
    try:
        parsed = json.loads(raw or "{}")
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}
