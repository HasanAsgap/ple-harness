"""optimizer.py — objective-optimisation orchestration (v0.2).

Wires the pieces v0.1 already had (backup/rollback, Layer 1, Layer 2) into
the full end-to-end loop BUILD-PLAN §5 requires:

  Layer-2 PASS + [OBJECTIVE-GAP]s  ->  backup  ->  targeted fix round
  (OPTIMIZER_SYSTEM, gaps only)    ->  re-run Layer 1  ->  accept or
  rollback + re-verify.

Layer-2 FAIL takes a different branch: one targeted fix round from the
[HARD-FAIL] lines, then a Layer-1 re-run; optimisation is skipped on FAIL.

Guards (all fail-closed, never optimise blindly):
- only when Layer 1 passed before the round;
- only when at least one [OBJECTIVE-GAP] exists;
- only when remaining time > 600 s (default);
- only when the run is not already over the soft cost cap;
- only when the backup succeeded — a backup failure aborts the round;
- exactly one optimisation round per task (MAX_OPTIMIZATION_ROUNDS = 1).

``run_targeted_fix_round`` is the shared single-turn fix helper used by
the verify cycle, the Layer-2 FAIL fix, and the optimisation round, so all
three share the same cancellable-chat + usage-recording behaviour. A model
error inside a fix round is returned as an error dict (the caller re-runs
Layer 1 and continues); a ``taskbridge.Cancelled`` always propagates so
the evaluator's 10 s cancel grace is never missed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from src.llm_client import chat_cancellable, parse_tool_arguments
from src.verifier import (
    Layer1Report,
    backup_deliverables,
    rollback_deliverables,
    run_layer1,
)

MAX_OPTIMIZATION_ROUNDS = 1
MIN_REMAINING_SEC_FOR_OPTIMIZATION = 600.0
MAX_FIX_TOOL_CALLS = 40


# ---------------------------------------------------------------------------
# Layer-2 finding extraction (pure functions over the run_layer2 dict)
# ---------------------------------------------------------------------------

def extract_objective_gaps(layer2: dict) -> list[str]:
    """[OBJECTIVE-GAP] lines from a Layer-2 result dict."""
    return [
        f["line"]
        for f in layer2.get("findings", [])
        if str(f.get("line", "")).startswith("[OBJECTIVE-GAP]")
    ]


def extract_hard_fail_lines(layer2: dict) -> list[str]:
    """[HARD-FAIL] lines from a Layer-2 result dict."""
    return [
        f["line"]
        for f in layer2.get("findings", [])
        if str(f.get("line", "")).startswith("[HARD-FAIL]")
    ]


def extract_rubric_gaps(layer2: dict) -> list[str]:
    """[RUBRIC-GAP] lines from a Layer-2 result dict."""
    return [
        f["line"]
        for f in layer2.get("findings", [])
        if str(f.get("line", "")).startswith("[RUBRIC-GAP]")
    ]


def accept_optimization(
    before: Layer1Report, after: Layer1Report
) -> tuple[bool, str]:
    """Pure accept/reject decision for an optimisation round.

    Accept iff the after-state still passes Layer 1 with no new hard
    failures and no new zero-score risks versus the before-state.
    """
    if not after.passed:
        return False, (
            f"after-state fails Layer 1 ({len(after.hard_failures)} hard, "
            f"{len(after.zero_score_risks)} zero-score risks)"
        )
    new_hard = {
        (f.check, f.detail) for f in after.hard_failures
    } - {(f.check, f.detail) for f in before.hard_failures}
    if new_hard:
        return False, f"new hard failures: {sorted(c for c, _ in new_hard)}"
    new_risks = set(after.zero_score_risks) - set(before.zero_score_risks)
    if new_risks:
        return False, f"new zero-score risks: {sorted(new_risks)}"
    return True, "after-state passes Layer 1 with no new failures"


# ---------------------------------------------------------------------------
# Shared single-turn fix round
# ---------------------------------------------------------------------------

async def run_targeted_fix_round(
    *,
    bridge: Any,
    llm: Any,
    executor: Any,
    ledger: Any,
    system_prompt: str,
    user_content: str,
    max_tool_calls: int = MAX_FIX_TOOL_CALLS,
) -> dict:
    """One cancellable LLM turn with tools, executed through the executor.

    Returns {"tool_calls_executed": n, "text": str} or
    {"error": str, "tool_calls_executed": 0} on a model error.
    ``taskbridge.Cancelled`` propagates (never swallowed).
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content},
    ]

    async def _on_usage(i: int, o: int, c: int) -> None:
        ledger.record_call(llm.model, i, o, c)
        await bridge.usage(llm.model, i, o, c)

    try:
        result = await chat_cancellable(
            llm, bridge, messages, tools=executor._tools(), on_usage=_on_usage
        )
    except Exception as exc:  # model error: report, do not crash the pipeline
        from taskbridge import Cancelled

        if isinstance(exc, Cancelled):
            raise
        return {"error": f"{type(exc).__name__}: {exc}", "tool_calls_executed": 0}

    executed = 0
    for tc in result.tool_calls[:max_tool_calls]:
        fn = tc.get("function", {})
        await executor._run_tool(
            fn.get("name", ""), parse_tool_arguments(fn.get("arguments", ""))
        )
        executed += 1
        if bridge.cancelled:
            break
    return {"tool_calls_executed": executed, "text": result.text}


# ---------------------------------------------------------------------------
# Layer-2 FAIL fix (one targeted round from the [HARD-FAIL] lines)
# ---------------------------------------------------------------------------

async def run_layer2_fail_fix(
    *,
    bridge: Any,
    llm_factory: Callable[[], Any],
    executor: Any,
    ledger: Any,
    contract: list[dict],
    layer2: dict,
    system_prompt: str,
) -> dict:
    """Fix the Layer-2 [HARD-FAIL] lines, then re-run Layer 1.

    Returns {"status": "fixed" | "still_failing" | "skipped_no_hard_fails",
    "hard_lines": [...], "layer1_after": Layer1Report | None, ...}.
    Optimisation is never attempted from this branch.
    """
    hard_lines = extract_hard_fail_lines(layer2)
    if not hard_lines:
        return {"status": "skipped_no_hard_fails", "hard_lines": []}
    user_content = (
        "LAYER-2 FAIL FIX ROUND — a fresh-context review found hard "
        "failures. Fix ONLY these, in order. Recompute with Python "
        "scripts; do not edit numbers by hand; do not change anything "
        "else.\n\n" + "\n".join(hard_lines)
    )
    fix = await run_targeted_fix_round(
        bridge=bridge,
        llm=llm_factory(),
        executor=executor,
        ledger=ledger,
        system_prompt=system_prompt,
        user_content=user_content,
    )
    layer1_after = await run_layer1(bridge, contract)
    return {
        "status": "fixed" if layer1_after.passed else "still_failing",
        "hard_lines": hard_lines,
        "fix": fix,
        "layer1_after": layer1_after,
    }


# ---------------------------------------------------------------------------
# Objective optimisation (the guarded backup -> fix -> verify loop)
# ---------------------------------------------------------------------------

@dataclass
class OptimizationOutcome:
    status: str  # accepted | rolled_back | skipped_* | failed
    gaps: list[str] = field(default_factory=list)
    detail: str = ""
    layer1_before: Optional[Layer1Report] = None
    layer1_after: Optional[Layer1Report] = None
    cost_usd_before: float = 0.0
    cost_usd_after: float = 0.0


async def run_objective_optimization(
    *,
    bridge: Any,
    llm_factory: Callable[[], Any],
    executor: Any,
    ledger: Any,
    contract: list[dict],
    layer1_before: Layer1Report,
    gaps: list[str],
    remaining_sec: Optional[float],
    min_remaining_sec: float = MIN_REMAINING_SEC_FOR_OPTIMIZATION,
    optimizer_system: Optional[str] = None,
) -> OptimizationOutcome:
    """Backup -> fix round on OBJECTIVE-GAPs only -> re-run Layer 1 ->
    accept or rollback. Exactly one round; every guard fails closed."""
    from src import prompts

    if not layer1_before.passed:
        return OptimizationOutcome(
            status="skipped_no_pass", gaps=gaps,
            detail="Layer 1 did not pass before optimisation",
            layer1_before=layer1_before,
        )
    if not gaps:
        return OptimizationOutcome(
            status="skipped_no_gaps",
            detail="Layer 2 found no objective gaps to improve",
            layer1_before=layer1_before,
        )
    if remaining_sec is not None and remaining_sec <= min_remaining_sec:
        return OptimizationOutcome(
            status="skipped_time", gaps=gaps,
            detail=f"only {remaining_sec:.0f}s remain (need > {min_remaining_sec:.0f}s)",
            layer1_before=layer1_before,
        )
    if ledger.over_soft_cap():
        return OptimizationOutcome(
            status="skipped_budget", gaps=gaps,
            detail=f"already over soft cap ${ledger.soft_cap_usd:.2f}",
            layer1_before=layer1_before,
        )

    # Backup only file deliverables: directory deliverables (whole folders
    # such as /filesystem/) are excluded — copying them wholesale could be
    # gigabytes. Limitation: a rollback does not restore files changed
    # inside a directory deliverable; the Layer-1 re-run still catches any
    # regression there, and the fix round is instructed to touch only the
    # flagged gaps.
    file_paths = [d["path"] for d in contract if not d["path"].endswith("/")]
    backed_up = await backup_deliverables(bridge, file_paths)
    if not backed_up:
        return OptimizationOutcome(
            status="failed", gaps=gaps,
            detail="backup failed; optimisation aborted (fail closed)",
            layer1_before=layer1_before,
        )

    cost_before = ledger.estimated_cost_usd()
    user_content = (
        "OBJECTIVE OPTIMISATION ROUND — all hard constraints already pass. "
        "Improve ONLY these objective gaps, smallest safe change first. "
        "Recompute with Python; keep every number consistent across all "
        "documents. If a gap cannot be improved safely, leave it alone.\n\n"
        + "\n".join(gaps)
    )
    await run_targeted_fix_round(
        bridge=bridge,
        llm=llm_factory(),
        executor=executor,
        ledger=ledger,
        system_prompt=optimizer_system or prompts.OPTIMIZER_SYSTEM,
        user_content=user_content,
    )
    layer1_after = await run_layer1(bridge, contract)
    cost_after = ledger.estimated_cost_usd()
    accepted, reason = accept_optimization(layer1_before, layer1_after)
    if accepted:
        return OptimizationOutcome(
            status="accepted", gaps=gaps, detail=reason,
            layer1_before=layer1_before, layer1_after=layer1_after,
            cost_usd_before=cost_before, cost_usd_after=cost_after,
        )
    rolled_back = await rollback_deliverables(bridge, file_paths)
    layer1_restored = await run_layer1(bridge, contract)
    return OptimizationOutcome(
        status="rolled_back", gaps=gaps,
        detail=f"{reason}; rollback={'ok' if rolled_back else 'FAILED'}, "
               f"restored Layer-1 passed={layer1_restored.passed}",
        layer1_before=layer1_before, layer1_after=layer1_restored,
        cost_usd_before=cost_before,
        cost_usd_after=ledger.estimated_cost_usd(),
    )
