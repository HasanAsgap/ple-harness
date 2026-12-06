# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""ledger.py — cost telemetry + adaptive governor (component 5).

Tracks tokens, estimated USD cost, wall time and tool-call patterns for one
task; emits ``usage`` frames; enforces the Pareto soft cap and detects
stagnation/thrashing so the agent pivots instead of burning budget.

PRICING NOTE: per-token rates below are PLACEHOLDER ESTIMATES used only for
local budgeting. They must be calibrated against the real billing page of the
model endpoint before any cost claim is published. Override at runtime with
the ``PLE_PRICING_JSON`` env var:
``{"gemini-4-neon": {"input": 1.25, "output": 5.0, "cache_read": 0.25}}``
(values are USD per 1M tokens).
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

# USD per 1M tokens: (input, output, cache_read). PLACEHOLDER ESTIMATES —
# calibrate against real billing before publishing any cost figure.
DEFAULT_PRICING_USD_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "gemini-4-neon": (1.25, 5.00, 0.25),
    "gemini-4-carbon": (1.25, 5.00, 0.25),
    "gemini-4-hydrogen": (0.50, 2.00, 0.10),
    "gemini-4-argon": (1.25, 5.00, 0.25),
    "gemini-3.8-flash": (0.25, 1.00, 0.05),
    "claude-opus-5-5": (5.00, 25.00, 0.50),
    "default": (1.25, 5.00, 0.25),
}

DEFAULT_SOFT_CAP_USD = 10.0  # Pareto target: <$8-10/task on Gemini 4 Neon
DEFAULT_HARD_CAP_USD = 25.0  # never exceed; abort extra verify rounds first
STAGNATION_WINDOW = 3        # identical tool signatures in a row -> thrash


def load_pricing() -> dict[str, tuple[float, float, float]]:
    pricing = dict(DEFAULT_PRICING_USD_PER_MTOK)
    raw = os.environ.get("PLE_PRICING_JSON")
    if raw:
        try:
            data = json.loads(raw)
            for model, rates in data.items():
                pricing[str(model)] = (
                    float(rates["input"]),
                    float(rates["output"]),
                    float(rates.get("cache_read", rates["input"])),
                )
        except (ValueError, KeyError, TypeError):
            pass  # malformed override: keep defaults, never crash the task
    return pricing


@dataclass
class CallRecord:
    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    latency_sec: float
    status: str  # "ok" | "retry" | "error"
    at: float = field(default_factory=time.monotonic)


class Ledger:
    """Per-task cost + loop governor."""

    def __init__(
        self,
        model: str,
        soft_cap_usd: float = DEFAULT_SOFT_CAP_USD,
        hard_cap_usd: float = DEFAULT_HARD_CAP_USD,
        pricing: Optional[dict] = None,
    ) -> None:
        self.model = model
        self.soft_cap_usd = soft_cap_usd
        self.hard_cap_usd = hard_cap_usd
        self.pricing = pricing or load_pricing()
        self.started_at = time.monotonic()
        self.calls: list[CallRecord] = []
        self.input_tokens = 0
        self.output_tokens = 0
        self.cache_read_tokens = 0
        self.tool_calls = 0
        self._recent_tool_sigs: deque[str] = deque(maxlen=STAGNATION_WINDOW)
        self._file_change_marks: deque[float] = deque(maxlen=STAGNATION_WINDOW)

    # -- recording ---------------------------------------------------------

    def record_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        latency_sec: float = 0.0,
        status: str = "ok",
    ) -> CallRecord:
        rec = CallRecord(
            model=model,
            input_tokens=max(0, int(input_tokens)),
            output_tokens=max(0, int(output_tokens)),
            cache_read_tokens=max(0, int(cache_read_tokens)),
            latency_sec=float(latency_sec),
            status=status,
        )
        self.calls.append(rec)
        self.input_tokens += rec.input_tokens
        self.output_tokens += rec.output_tokens
        self.cache_read_tokens += rec.cache_read_tokens
        return rec

    def record_tool_call(self, signature: str, files_changed: bool = False) -> None:
        """Record one tool invocation signature (e.g. ``exec:ls``).

        ``files_changed`` should be True when the call observably changed a
        deliverable file (executor reports this after write/exec).
        """
        self.tool_calls += 1
        self._recent_tool_sigs.append(signature)
        if files_changed:
            self._file_change_marks.append(time.monotonic())

    # -- cost ---------------------------------------------------------------

    def _rates(self) -> tuple[float, float, float]:
        return self.pricing.get(self.model, self.pricing["default"])

    def estimated_cost_usd(self) -> float:
        in_rate, out_rate, cache_rate = self._rates()
        return (
            self.input_tokens * in_rate
            + self.output_tokens * out_rate
            + self.cache_read_tokens * cache_rate
        ) / 1_000_000

    def elapsed_sec(self) -> float:
        return time.monotonic() - self.started_at

    def over_soft_cap(self) -> bool:
        return self.estimated_cost_usd() >= self.soft_cap_usd

    def over_hard_cap(self) -> bool:
        return self.estimated_cost_usd() >= self.hard_cap_usd

    def usage_frame(self) -> dict:
        """Latest-call usage frame payload (numbers only, no task content)."""
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
        }

    # -- loop governor -------------------------------------------------------

    def is_stagnating(self) -> bool:
        """True when the last N tool calls are identical with no file change
        in between — the agent is thrashing and must pivot strategy."""
        if len(self._recent_tool_sigs) < STAGNATION_WINDOW:
            return False
        sigs = list(self._recent_tool_sigs)
        if len(set(sigs)) != 1:
            return False
        # A file change resets stagnation even for repeated signatures.
        return len(self._file_change_marks) == 0

    def should_stop_verification(self, marginal_gain: float) -> bool:
        """Stop extra verify rounds when the expected gain is tiny and the
        soft cap is already passed. Hard failures always outrank saving."""
        if marginal_gain <= 0:
            return True
        return self.over_soft_cap() and marginal_gain < 0.02

    def summary(self) -> dict:
        """Numeric-only summary safe to log (zero-task-log)."""
        return {
            "model": self.model,
            "calls": len(self.calls),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd(), 4),
            "elapsed_sec": round(self.elapsed_sec(), 1),
            "tool_calls": self.tool_calls,
            "over_soft_cap": self.over_soft_cap(),
        }
