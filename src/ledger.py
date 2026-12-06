# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""ledger.py — cost telemetry + adaptive governor (component 5).

Tracks tokens, estimated USD cost, wall time and tool-call patterns for one
task; emits ``usage`` frames; enforces the Pareto soft cap and detects
stagnation/thrashing so the agent pivots instead of burning budget.

PRICING — CALIBRATED 7 Dec 2026 (v0.2; replaces the v0.1 placeholders).
Per-token list prices, USD per 1M tokens (input, output, cache_read):

- gemini-4-neon: (3.00, 15.00, 0.15) — Google list price, standard tier,
  Gemini API / Vertex AI global endpoint. Sources: Google launch post +
  pricing pages as read 19 Nov 2026 (ComputingForGeeks, wealthengine,
  llm-stats) and re-checked 4 Dec 2026 (createmotion). Thinking tokens bill
  at the output rate. Vertex non-global (us/eu) is +10% ($3.30/$16.50/
  $0.165) — the ledger uses the global rate; override with
  ``PLE_PRICING_JSON`` when the run uses a regional endpoint.
- gemini-4-carbon / gemini-4-argon: (4.00, 20.00, 0.20) — $2/$10 through
  30 Nov 2026, stepped to $4/$20 on 1 Dec 2026 (createmotion, itbusinessdigest).
  Cache rate is 5% of input by analogy with Neon's published 95% cache
  discount (flagged ``derived`` in PRICING_CALIBRATION).
- gemini-4-hydrogen: (1.50, 7.50, 0.075) — half of Neon (Perplexity, 18 Nov
  2026: "Neon's prices are double those of Hydrogen, which launched
  November 12 at $1.50 and $7.50"); cache 5% of input.
- claude-opus-5-5: (4.00, 20.00, 0.40) — $4/$20 (createmotion table);
  cache read 10% of input (Anthropic standard cache-read ratio, flagged
  ``derived``).
- gemini-3.8-flash: UNCALIBRATED placeholder (0.25, 1.00, 0.05) — no
  published list price found on 7 Dec 2026; flagged in PRICING_CALIBRATION.
  Do not publish a Flash cost claim from this rate.

Consistency check (not a measurement): ple-bench.com computes its $/task
from token usage at list prices including cached reads. At the Neon list
rates, the Neon x claude-code test anchor ($10.71) is consistent with a
plausible long-task profile, e.g. ~0.5M non-cached input + ~8M cached input
+ ~0.5M output = 0.5*3 + 8*0.15 + 0.5*15 = $10.20. The ledger's estimates
are therefore directly comparable to the leaderboard $/task figures.

CAPS — calibrated against the ple-bench.com leaderboard (crawl 6 Dec 2026
22:13 UTC, 56 hidden test tasks; see LEADERBOARD_COST_ANCHORS):
- SOFT_CAP $10.00: just below Neon x claude-code $10.71 (test) — the
  best-scoring Pareto point (0.519) — and above GPT 6 Astra $9.53 (test,
  non-sponsor). A run under the soft cap is cheaper than the best-scoring
  competitor harness; crossing it means we are already more expensive than
  the reference Pareto point. (Dev anchor for the same pair is $7.94.)
- HARD_CAP $25.00: above the most expensive top-tier test run, Neon x codex
  $19.89, with ~26% headroom, and above Claude Fable 5.1 ($22.19). Never
  spend more than the most expensive known competitive run + margin.

Override at runtime with the ``PLE_PRICING_JSON`` env var (real billing
replaces this calibration):
``{"gemini-4-neon": {"input": 3.0, "output": 15.0, "cache_read": 0.15}}``
(values are USD per 1M tokens).
"""

from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

# USD per 1M tokens: (input, output, cache_read). CALIBRATED 7 Dec 2026
# against Google list prices (see module docstring). The v0.1 placeholders
# (Neon 1.25/5.00/0.25) understated true cost by ~2.4-3x and are gone.
CALIBRATED_PRICING_USD_PER_MTOK: dict[str, tuple[float, float, float]] = {
    "gemini-4-neon": (3.00, 15.00, 0.15),
    "gemini-4-carbon": (4.00, 20.00, 0.20),
    "gemini-4-hydrogen": (1.50, 7.50, 0.075),
    "gemini-4-argon": (4.00, 20.00, 0.20),
    "gemini-3.8-flash": (0.25, 1.00, 0.05),  # UNCALIBRATED placeholder
    "claude-opus-5-5": (4.00, 20.00, 0.40),
    "default": (3.00, 15.00, 0.15),  # main model (Neon) rates
}

# Backwards-compatible alias (v0.1 name); prefer CALIBRATED_PRICING_*.
DEFAULT_PRICING_USD_PER_MTOK = CALIBRATED_PRICING_USD_PER_MTOK

# Provenance per model: how each rate was obtained. "list" = published list
# price; "derived" = computed from a published figure by a documented ratio;
# "placeholder" = no published price found — do not publish cost claims.
PRICING_CALIBRATION: dict[str, dict[str, str]] = {
    "gemini-4-neon": {"source": "Google list price, Gemini API / Vertex global",
                      "checked": "2026-11-19, re-checked 2026-12-04",
                      "confidence": "list"},
    "gemini-4-carbon": {"source": "$2/$10 to 2026-11-30, $4/$20 from 2026-12-01; cache 5% by analogy with Neon",
                        "checked": "2026-12-04", "confidence": "derived"},
    "gemini-4-argon": {"source": "same Dec-1 step as Carbon; cache 5% by analogy with Neon",
                       "checked": "2026-12-04", "confidence": "derived"},
    "gemini-4-hydrogen": {"source": "half of Neon ($1.50/$7.50 at launch 2026-11-12); cache 5%",
                          "checked": "2026-11-18", "confidence": "derived"},
    "gemini-3.8-flash": {"source": "no published list price found 2026-12-07",
                         "checked": "2026-12-07", "confidence": "placeholder"},
    "claude-opus-5-5": {"source": "$4/$20 list; cache read 10% of input (Anthropic standard)",
                        "checked": "2026-12-04", "confidence": "derived"},
}

PRICING_VERSION = "list-20261207"

# Public leaderboard $/task anchors (ple-bench.com, crawl 6 Dec 2026 22:13
# UTC). "test" = 56 hidden tasks, "dev" = 29 dev tasks. Used to calibrate
# the caps and to report the run's Pareto position (pareto_status).
# GPT 6 Astra is NOT a sponsor model — listed only as the cheapest strong
# non-sponsor reference; it cannot run in Stage 2 unless the sponsor list
# is updated (monitor weekly).
LEADERBOARD_COST_ANCHORS: dict[str, dict[str, float | None]] = {
    "neon-x-hermes": {"test": 18.13, "dev": 13.01, "score_test": 0.525},
    "neon-x-claude-code": {"test": 10.71, "dev": 7.94, "score_test": 0.519},
    "neon-x-agy": {"test": 10.13, "dev": 8.84, "score_test": 0.507},
    "neon-x-pi": {"test": 8.78, "dev": None, "score_test": 0.484},
    "neon-x-codex": {"test": 19.89, "dev": 16.83, "score_test": 0.493},
    "gpt6-astra-x-codex": {"test": 9.53, "dev": None, "score_test": 0.458},
}

DEFAULT_SOFT_CAP_USD = 10.0  # calibrated: just below Neon x claude-code $10.71 (test)
DEFAULT_HARD_CAP_USD = 25.0  # calibrated: above Neon x codex $19.89 (test) + ~26% headroom
STAGNATION_WINDOW = 3        # identical tool signatures in a row -> thrash


def load_pricing() -> dict[str, tuple[float, float, float]]:
    pricing = dict(CALIBRATED_PRICING_USD_PER_MTOK)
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

    def pareto_status(self) -> dict:
        """Reports the run's cost against the public Pareto anchors.

        Compares the estimated total cost with the best-scoring Pareto point
        (Neon x claude-code, $10.71 test / 0.519) and the #1-scoring harness
        (Neon x hermes, $18.13 test / 0.525). Position values:
        ``under-soft`` (cheaper than the soft cap), ``between-soft-and-top``
        (past the soft cap but cheaper than the #1 harness), ``above-top``
        (more expensive than the #1 harness but under the hard cap),
        ``over-hard``.
        """
        cost = self.estimated_cost_usd()
        top = float(LEADERBOARD_COST_ANCHORS["neon-x-hermes"]["test"] or 0.0)
        pareto = float(LEADERBOARD_COST_ANCHORS["neon-x-claude-code"]["test"] or 0.0)
        if cost >= self.hard_cap_usd:
            position = "over-hard"
        elif cost >= top:
            position = "above-top"
        elif cost >= self.soft_cap_usd:
            position = "between-soft-and-top"
        else:
            position = "under-soft"
        return {
            "estimated_cost_usd": round(cost, 4),
            "soft_cap_usd": self.soft_cap_usd,
            "hard_cap_usd": self.hard_cap_usd,
            "vs_best_pareto_usd": round(cost - pareto, 4),
            "vs_top_score_usd": round(cost - top, 4),
            "best_pareto_anchor_usd": pareto,
            "top_score_anchor_usd": top,
            "position": position,
        }

    def summary(self) -> dict:
        """Numeric-only summary safe to log (zero-task-log)."""
        return {
            "model": self.model,
            "pricing_version": PRICING_VERSION,
            "calls": len(self.calls),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd(), 4),
            "elapsed_sec": round(self.elapsed_sec(), 1),
            "tool_calls": self.tool_calls,
            "over_soft_cap": self.over_soft_cap(),
            "pareto": self.pareto_status(),
        }
