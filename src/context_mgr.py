# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""context_mgr.py — context window management: truncation + compaction.

- Tool outputs are head/tail truncated so one huge file can never blow the
  window (BUILD-PLAN: truncation threshold ~140K tokens for a 1M window).
- When the conversation passes ``compact_at_tokens``, older turns are
  compressed into a structured summary while PINNED state is always kept:
  SURVEY, CONSTRAINTS, and deliverable status. Reasoning/thought content is
  never fabricated: compaction only keeps what the model actually produced
  (summarized by the model itself via a dedicated summarizer call, or by
  extractive trimming when no summarizer is available).
- Token estimation is chars/4 — a conservative upper bound for planning.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

CHARS_PER_TOKEN = 4
DEFAULT_COMPACT_AT_TOKENS = 140_000
DEFAULT_MAX_TOOL_OUTPUT_CHARS = 24_000


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (chars/4, rounded up)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def truncate_tool_output(text: str, max_chars: int = DEFAULT_MAX_TOOL_OUTPUT_CHARS) -> str:
    """Head/tail truncation with an explicit marker; never silent."""
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    omitted = len(text) - max_chars
    return (
        text[:head]
        + f"\n[... {omitted} chars omitted by context_mgr truncation ...]\n"
        + text[-tail:]
    )


@dataclass
class PinnedState:
    """State that compaction must never drop."""

    survey: str = ""
    constraints: str = ""
    deliverable_status: str = ""
    plan: str = ""

    def as_block(self) -> str:
        parts = []
        if self.survey:
            parts.append(f"[PINNED SURVEY]\n{self.survey}")
        if self.constraints:
            parts.append(f"[PINNED CONSTRAINTS]\n{self.constraints}")
        if self.plan:
            parts.append(f"[PINNED PLAN]\n{self.plan}")
        if self.deliverable_status:
            parts.append(f"[PINNED DELIVERABLE STATUS]\n{self.deliverable_status}")
        return "\n\n".join(parts)


class ContextManager:
    def __init__(
        self,
        compact_at_tokens: int = DEFAULT_COMPACT_AT_TOKENS,
        max_tokens: int = 1_000_000,
        summarizer: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.compact_at_tokens = compact_at_tokens
        self.max_tokens = max_tokens
        self.pinned = PinnedState()
        self.messages: list[dict] = []
        self.compactions = 0
        self._summarizer = summarizer  # sync callable: old text -> summary

    def total_tokens(self, messages: Optional[list[dict]] = None) -> int:
        total = estimate_tokens(self.pinned.as_block())
        for msg in messages if messages is not None else self.messages:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            total += estimate_tokens(str(content))
            for tc in msg.get("tool_calls") or []:
                total += estimate_tokens(str(tc))
        return total

    def add(self, message: dict) -> None:
        self.messages.append(message)

    def needs_compaction(self) -> bool:
        return self.total_tokens() >= self.compact_at_tokens

    def compact(self) -> dict:
        """Compress all but the last 4 messages into one summary message.

        Returns a report (counts only). The summary itself is produced by
        the injected summarizer when present; otherwise an extractive
        fallback keeps the first line of each old turn (never invented).
        """
        if len(self.messages) <= 4:
            return {"compacted": 0, "kept": len(self.messages)}
        old, keep = self.messages[:-4], self.messages[-4:]
        old_text = "\n".join(
            f"{m.get('role', '?')}: {self._text_of(m)[:2000]}" for m in old
        )
        if self._summarizer is not None:
            try:
                summary = self._summarizer(old_text)
            except Exception:
                summary = self._extractive_summary(old)
        else:
            summary = self._extractive_summary(old)
        self.messages = [
            {
                "role": "user",
                "content": (
                    "[CONTEXT COMPACTION — summary of earlier turns; "
                    "pinned SURVEY/CONSTRAINTS/PLAN above remain authoritative]\n"
                    + summary
                ),
            },
            *keep,
        ]
        self.compactions += 1
        return {"compacted": len(old), "kept": len(self.messages)}

    @staticmethod
    def _text_of(msg: dict) -> str:
        content = msg.get("content", "")
        if isinstance(content, list):
            return " ".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
        return str(content)

    @staticmethod
    def _extractive_summary(messages: list[dict]) -> str:
        lines = []
        for msg in messages:
            text = ContextManager._text_of(msg)
            first = text.strip().splitlines()
            lines.append(f"- {msg.get('role', '?')}: {first[0][:300] if first else ''}")
        return "Earlier turns (extractive, first lines only):\n" + "\n".join(lines)

    def build_messages(self, system_prompt: str) -> list[dict]:
        """Assemble the full message list: system + pinned + history."""
        pinned_block = self.pinned.as_block()
        system = system_prompt
        if pinned_block:
            system += "\n\n" + pinned_block
        return [{"role": "system", "content": system}, *self.messages]
