"""Unit tests for ledger.py (cost governor) and planner/context helpers."""
import pytest

from src.ledger import Ledger
from src.planner import (
    build_plan,
    extract_constraints,
    extract_deliverable_paths,
)
from src.context_mgr import ContextManager, truncate_tool_output, estimate_tokens


def test_cost_estimation_math():
    ledger = Ledger(model="gemini-4-neon")
    ledger.record_call("gemini-4-neon", 1_000_000, 100_000, 500_000)
    # calibrated list rates (v0.2): in 3.00, out 15.00, cache 0.15 per 1M
    expected = (1_000_000 * 3.00 + 100_000 * 15.00 + 500_000 * 0.15) / 1_000_000
    assert ledger.estimated_cost_usd() == pytest.approx(expected)
    assert ledger.input_tokens == 1_000_000
    assert ledger.output_tokens == 100_000


def test_soft_and_hard_cap_cutoff():
    ledger = Ledger(model="gemini-4-neon", soft_cap_usd=1.0, hard_cap_usd=2.0)
    assert not ledger.over_soft_cap()
    # 200k input tokens at $3.00/1M = $0.60 -> under soft cap
    ledger.record_call("gemini-4-neon", 200_000, 0, 0)
    assert ledger.over_soft_cap() is False
    assert ledger.over_hard_cap() is False
    # +200k input = $1.20 total -> over soft cap, under hard cap
    ledger.record_call("gemini-4-neon", 200_000, 0, 0)
    assert ledger.over_soft_cap() is True
    assert ledger.over_hard_cap() is False
    # +300k input = $2.10 total -> over hard cap
    ledger.record_call("gemini-4-neon", 300_000, 0, 0)
    assert ledger.over_hard_cap() is True


def test_stagnation_detection():
    ledger = Ledger(model="gemini-4-neon")
    assert ledger.is_stagnating() is False
    ledger.record_tool_call("exec:ls")
    ledger.record_tool_call("exec:ls")
    assert ledger.is_stagnating() is False  # only 2 in window
    ledger.record_tool_call("exec:ls")
    assert ledger.is_stagnating() is True  # 3 identical, no file change
    # A file change resets stagnation even for the same signature.
    ledger2 = Ledger(model="gemini-4-neon")
    ledger2.record_tool_call("exec:ls")
    ledger2.record_tool_call("exec:ls", files_changed=True)
    ledger2.record_tool_call("exec:ls")
    assert ledger2.is_stagnating() is False
    # Different signatures are not stagnation.
    ledger3 = Ledger(model="gemini-4-neon")
    for sig in ("exec:ls", "read_file:a", "exec:ls"):
        ledger3.record_tool_call(sig)
    assert ledger3.is_stagnating() is False


def test_should_stop_verification():
    ledger = Ledger(model="gemini-4-neon", soft_cap_usd=1.0)
    assert ledger.should_stop_verification(0.0) is True
    assert ledger.should_stop_verification(0.05) is False  # under cap, gain ok
    ledger.record_call("gemini-4-neon", 1_000_000, 0, 0)  # over soft cap
    assert ledger.should_stop_verification(0.05) is False  # gain still worth it
    assert ledger.should_stop_verification(0.01) is True  # tiny gain, over cap


def test_usage_frame_and_summary_are_numeric_only():
    ledger = Ledger(model="gemini-4-neon")
    ledger.record_call("gemini-4-neon", 10, 5, 2)
    frame = ledger.usage_frame()
    assert frame == {"model": "gemini-4-neon", "input_tokens": 10,
                     "output_tokens": 5, "cache_read_tokens": 2}
    summary = ledger.summary()
    assert summary["calls"] == 1 and summary["estimated_cost_usd"] >= 0


def test_planner_extracts_paths_and_constraints():
    instruction = (
        "Design a steel beam per AISC 360. The beam must support 2 kip/ft "
        "over 20 ft. The factor of safety shall be at least 1.5. "
        "Minimize the total cost. Deliver the report as report.docx and "
        "the calculation workbook as calc.xlsx. Justify the section choice."
    )
    paths = extract_deliverable_paths(instruction)
    assert paths == ["report.docx", "calc.xlsx"]
    reg = extract_constraints(instruction)
    assert len(reg["hard"]) >= 2  # must/shall sentences
    assert len(reg["objective"]) >= 1  # minimize cost
    assert len(reg["rubric"]) >= 1  # justify
    plan = build_plan(instruction, {"total_files": 3, "revision_groups": {}}, 21600)
    assert len(plan["deliverable_contract"]) == 2
    assert plan["milestones"]["early_draft_by_sec"] == int(21600 * 0.45)
    assert plan["milestones"]["wrap_up_sec"] == 240


def test_context_truncation_and_compaction_pins():
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcdefgh") == 2
    long_text = "x" * 1000
    truncated = truncate_tool_output(long_text, max_chars=100)
    assert len(truncated) < 1000 and "omitted" in truncated
    assert truncate_tool_output("short") == "short"

    ctx = ContextManager(compact_at_tokens=100)
    ctx.pinned.survey = "SURVEY-PINNED"
    ctx.pinned.constraints = "HARD-1 must hold"
    for i in range(8):
        ctx.add({"role": "user", "content": f"turn {i} " + "y" * 500})
    assert ctx.needs_compaction() is True
    report = ctx.compact()
    assert report["compacted"] == 4
    assert ctx.compactions == 1
    # Pinned state survives compaction and is present in built messages.
    msgs = ctx.build_messages("SYSTEM")
    assert "SURVEY-PINNED" in msgs[0]["content"]
    assert "HARD-1 must hold" in msgs[0]["content"]
