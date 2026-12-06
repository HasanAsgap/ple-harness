"""Unit tests for the calibrated ledger pricing (v0.2).

Rates are Google list prices verified 7 Dec 2026 (see src/ledger.py
docstring); caps are calibrated against the ple-bench.com leaderboard
$/task anchors (crawl 6 Dec 2026 22:13 UTC).
"""
import json

import pytest

from src.ledger import (
    CALIBRATED_PRICING_USD_PER_MTOK,
    DEFAULT_HARD_CAP_USD,
    DEFAULT_SOFT_CAP_USD,
    LEADERBOARD_COST_ANCHORS,
    PRICING_CALIBRATION,
    PRICING_VERSION,
    Ledger,
    load_pricing,
)


def test_neon_list_rates():
    assert CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-neon"] == (3.00, 15.00, 0.15)


def test_carbon_argon_december_step():
    assert CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-carbon"] == (4.00, 20.00, 0.20)
    assert CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-argon"] == (4.00, 20.00, 0.20)


def test_hydrogen_half_of_neon():
    neon = CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-neon"]
    hydrogen = CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-hydrogen"]
    assert hydrogen == (1.50, 7.50, 0.075)
    assert all(h == n / 2 for h, n in zip(hydrogen, neon))


def test_opus_rates():
    assert CALIBRATED_PRICING_USD_PER_MTOK["claude-opus-5-5"] == (4.00, 20.00, 0.40)


def test_default_is_neon():
    assert CALIBRATED_PRICING_USD_PER_MTOK["default"] == \
        CALIBRATED_PRICING_USD_PER_MTOK["gemini-4-neon"]


def test_flash_flagged_uncalibrated():
    assert PRICING_CALIBRATION["gemini-3.8-flash"]["confidence"] == "placeholder"
    assert PRICING_CALIBRATION["gemini-4-neon"]["confidence"] == "list"
    assert PRICING_VERSION == "list-20261207"


def test_caps_against_leaderboard_anchors():
    # Soft cap just below the best-scoring Pareto point (Neon x claude-code).
    assert DEFAULT_SOFT_CAP_USD == 10.0
    assert DEFAULT_SOFT_CAP_USD < LEADERBOARD_COST_ANCHORS["neon-x-claude-code"]["test"]
    # Hard cap above the most expensive top-tier test run (Neon x codex).
    assert DEFAULT_HARD_CAP_USD == 25.0
    assert DEFAULT_HARD_CAP_USD > LEADERBOARD_COST_ANCHORS["neon-x-codex"]["test"]
    # And above the GPT 6 Astra reference (non-sponsor, cheapest strong run).
    assert DEFAULT_SOFT_CAP_USD > LEADERBOARD_COST_ANCHORS["gpt6-astra-x-codex"]["test"]


def test_pareto_status_positions():
    ledger = Ledger(model="gemini-4-neon")
    assert ledger.pareto_status()["position"] == "under-soft"
    # $12 of Neon input tokens: past soft cap, cheaper than #1 (hermes $18.13).
    ledger.record_call("gemini-4-neon", 4_000_000, 0, 0)
    status = ledger.pareto_status()
    assert status["position"] == "between-soft-and-top"
    assert status["vs_best_pareto_usd"] == pytest.approx(12.0 - 10.71)
    assert status["vs_top_score_usd"] == pytest.approx(12.0 - 18.13)
    # $20: more expensive than #1, under the hard cap.
    ledger.record_call("gemini-4-neon", 2_666_667, 0, 0)
    assert ledger.pareto_status()["position"] == "above-top"
    # $26+: over the hard cap.
    ledger.record_call("gemini-4-neon", 2_000_000, 0, 0)
    assert ledger.pareto_status()["position"] == "over-hard"


def test_summary_carries_pricing_version_and_pareto():
    ledger = Ledger(model="gemini-4-neon")
    ledger.record_call("gemini-4-neon", 100_000, 0, 0)
    summary = ledger.summary()
    assert summary["pricing_version"] == "list-20261207"
    assert summary["pareto"]["position"] == "under-soft"
    assert summary["estimated_cost_usd"] == pytest.approx(0.30)


def test_pricing_json_override_still_works(monkeypatch):
    monkeypatch.setenv("PLE_PRICING_JSON", json.dumps(
        {"gemini-4-neon": {"input": 1.0, "output": 2.0, "cache_read": 0.5}}))
    pricing = load_pricing()
    assert pricing["gemini-4-neon"] == (1.0, 2.0, 0.5)
    # Other models keep calibrated rates.
    assert pricing["gemini-4-carbon"] == (4.00, 20.00, 0.20)


def test_malformed_pricing_override_ignored(monkeypatch):
    monkeypatch.setenv("PLE_PRICING_JSON", "{not json")
    assert load_pricing()["gemini-4-neon"] == (3.00, 15.00, 0.15)
