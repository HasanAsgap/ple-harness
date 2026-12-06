# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""serve.py — WebSocket server entrypoint + 5-stage orchestrator.

Pipeline per task connection:
  1. SURVEYOR  (~8% time)  -> SURVEY (pinned)
  2. PLANNER   (~10% time) -> Deliverable Contract + CONSTRAINTS (pinned)
  3. EXECUTOR  (~52% time) -> early compliant draft before 45% of time
  4. VERIFIER  (~25% time) -> Layer 1 deterministic + Layer 2 fresh-context
                              PE review, 1-3 fix cycles (HARD -> OBJECTIVE
                              -> RUBRIC), backup/rollback around optimisation
  5. LEDGER    (continuous) -> token/cost telemetry + usage frames + governor

Zero-task-log: stdout/stderr carry ONLY stage names and numeric metrics —
never instruction text or file contents.

Listens on 0.0.0.0:$PORT within 120 s of start (bootstrap is light:
stdlib + websockets + openai imports only). Cancel handling: on
``taskbridge.Cancelled`` the harness sends ``done`` with the best summary
so far (target <2 s after the cancel frame).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time

import websockets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taskbridge import Bridge, Cancelled  # noqa: E402
from src import prompts  # noqa: E402
from src.context_mgr import ContextManager  # noqa: E402
from src.executor import Executor  # noqa: E402
from src.ledger import Ledger  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.mcp_router import MCPRouter  # noqa: E402
from src.optimizer import (  # noqa: E402
    extract_objective_gaps,
    run_layer2_fail_fix,
    run_objective_optimization,
    run_targeted_fix_round,
)
from src.planner import build_plan, constraints_to_text, plan_to_text  # noqa: E402
from src.surveyor import survey, survey_to_text  # noqa: E402
from src.verifier import (  # noqa: E402
    backup_deliverables,
    rollback_deliverables,
    run_layer1,
    run_layer2,
)

MAX_VERIFY_CYCLES = 3
LOG_LEVEL = os.environ.get("LOG_LEVEL", "info").lower()


def log_stage(stage: str, **metrics) -> None:
    """Numeric-only stage log (zero-task-log)."""
    if LOG_LEVEL in ("silent", "none"):
        return
    line = {"stage": stage, **metrics}
    print(json.dumps(line), flush=True)


async def run_task(bridge: Bridge) -> str:
    """One full task pipeline. Returns the final_message for ``done``."""
    task = await bridge.recv_task()
    started = time.monotonic()
    total = task.limits.agent_timeout_sec or 21_600
    deadline = task.deadline
    draft_deadline = started + total * 0.45
    verify_start = started + total * 0.70

    model_name = os.environ.get("MODEL_NAME") or "gemini-4-neon"
    ledger = Ledger(model=model_name)
    ctx = ContextManager()
    summary = "No deliverable produced yet."
    contract: list[dict] = []
    constraints_text = ""
    layer1_text = "Layer 1 not run."

    try:
        # -- Stage 1: survey ------------------------------------------------
        survey_data = await survey(bridge, task.workdir)
        ctx.pinned.survey = survey_to_text(survey_data)
        log_stage("survey", files=survey_data.get("total_files", 0),
                  seconds=round(time.monotonic() - started, 1))

        # -- Stage 2: plan ---------------------------------------------------
        plan = build_plan(task.instruction, survey_data, task.limits.agent_timeout_sec)
        contract = plan["deliverable_contract"]
        constraints_text = constraints_to_text(plan["constraints"])
        ctx.pinned.constraints = constraints_text
        ctx.pinned.plan = plan_to_text(plan)
        log_stage("plan", deliverables=len(contract),
                  hard=len(plan["constraints"].get("hard", [])),
                  seconds=round(time.monotonic() - started, 1))

        # -- MCP lazy catalog -------------------------------------------------
        mcp_router = MCPRouter(bridge, task.mcp_servers)
        if task.mcp_servers:
            await mcp_router.load_catalog()
            log_stage("mcp", servers=len(task.mcp_servers),
                      tools=mcp_router.catalog_size(),
                      direct=mcp_router.use_direct_catalog())

        # -- Stage 3: execute -------------------------------------------------
        llm = LLMClient()
        executor = Executor(bridge, llm, ledger, ctx, mcp_router=mcp_router)
        exec_out = await executor.run(
            task.instruction, plan, deadline, draft_deadline
        )
        summary = exec_out["summary"]
        for item in contract:
            if item["path"] in exec_out["deliverables_written"]:
                item["status"] = "draft"
        ctx.pinned.deliverable_status = "\n".join(
            f"{d['path']}: {d['status']}" for d in contract
        )
        log_stage("execute", turns=exec_out["turns"],
                  deliverables_written=len(exec_out["deliverables_written"]),
                  cost_usd=round(ledger.estimated_cost_usd(), 4),
                  seconds=round(time.monotonic() - started, 1))

        # -- Stage 4: verify (1-3 cycles) ------------------------------------
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is None or remaining > 240:
            paths = [d["path"] for d in contract]
            for cycle in range(1, MAX_VERIFY_CYCLES + 1):
                layer1 = await run_layer1(bridge, contract)
                layer1_text = layer1.to_text()
                log_stage("verify-layer1", cycle=cycle,
                          hard_failures=len(layer1.hard_failures),
                          zero_score_risks=len(layer1.zero_score_risks),
                          cost_usd=round(ledger.estimated_cost_usd(), 4))
                if layer1.passed:
                    break
                # Targeted fix round: only the failing checks, HARD first.
                # Shared helper (optimizer.run_targeted_fix_round): one
                # cancellable LLM turn with tools; a model error is
                # returned, not raised, so verification continues.
                fix = await run_targeted_fix_round(
                    bridge=bridge,
                    llm=LLMClient(),
                    executor=executor,
                    ledger=ledger,
                    system_prompt=prompts.EXECUTOR_SYSTEM,
                    user_content=(
                        "VERIFICATION ROUND — fix these findings in "
                        "priority order (CRITICAL-HARD first, then "
                        "OBJECTIVE, then RUBRIC). Recompute with Python "
                        "scripts; do not edit numbers by hand.\n\n"
                        + layer1_text
                    ),
                )
                if "error" in fix:
                    log_stage("verify-fix-error", cycle=cycle,
                              error=str(fix["error"])[:120])
                if bridge.cancelled:
                    break
                if ledger.should_stop_verification(marginal_gain=0.01):
                    break

            # Layer 2 fresh-context PE review (only if Layer 1 passes and
            # time + budget remain; it is the expensive step).
            layer1 = await run_layer1(bridge, contract)
            layer1_text = layer1.to_text()
            remaining = None if deadline is None else deadline - time.monotonic()
            if (
                layer1.passed
                and (remaining is None or remaining > 900)
                and not ledger.over_soft_cap()
            ):
                excerpts = ""
                for item in contract[:6]:
                    res = await bridge.read_file(item["path"])
                    if res.get("ok"):
                        import base64 as _b64

                        raw = _b64.b64decode(res.get("content_b64") or b"")
                        try:
                            excerpts += f"\n--- {item['path']} ---\n" + raw.decode(
                                "utf-8", errors="replace"
                            )[:8000]
                        except Exception:
                            excerpts += f"\n--- {item['path']} --- <binary>\n"
                layer2 = await run_layer2(
                    LLMClient(), task.instruction, constraints_text,
                    layer1, excerpts, bridge=bridge,
                )
                log_stage("verify-layer2", verdict=layer2["verdict"],
                          findings=len(layer2["findings"]),
                          cost_usd=round(ledger.estimated_cost_usd(), 4))
                if layer2["verdict"].upper().startswith("FAIL"):
                    # One targeted fix round from the cold-read findings,
                    # then re-run Layer 1. Optimisation is skipped on FAIL.
                    fix_result = await run_layer2_fail_fix(
                        bridge=bridge,
                        llm_factory=LLMClient,
                        executor=executor,
                        ledger=ledger,
                        contract=contract,
                        layer2=layer2,
                        system_prompt=prompts.EXECUTOR_SYSTEM,
                    )
                    log_stage("verify-layer2-fix",
                              status=fix_result["status"],
                              hard_lines=len(fix_result["hard_lines"]),
                              cost_usd=round(ledger.estimated_cost_usd(), 4))
                    summary += (
                        f"\nLayer-2 FAIL fix: {fix_result['status']} "
                        f"({len(fix_result['hard_lines'])} hard failures)."
                    )
                elif layer2["verdict"].upper().startswith("PASS"):
                    # Objective optimisation (safe): backup first, rollback
                    # on any new hard failure. Exactly one round; the
                    # function itself gates on gaps, time, and budget.
                    gaps = extract_objective_gaps(layer2)
                    remaining2 = None if deadline is None else deadline - time.monotonic()
                    outcome = await run_objective_optimization(
                        bridge=bridge,
                        llm_factory=LLMClient,
                        executor=executor,
                        ledger=ledger,
                        contract=contract,
                        layer1_before=layer1,
                        gaps=gaps,
                        remaining_sec=remaining2,
                    )
                    log_stage("optimize", status=outcome.status, gaps=len(gaps),
                              cost_usd=round(ledger.estimated_cost_usd(), 4))
                    summary += (
                        f"\nObjective optimisation: {outcome.status} "
                        f"({len(gaps)} gaps; {outcome.detail})."
                    )
                else:
                    # Verdict UNKNOWN: neither fix nor optimise on an
                    # unreadable review — report it and stop here.
                    summary += (
                        f"\nLayer-2 PE review: {layer2['verdict']} "
                        f"({len(layer2['findings'])} findings)."
                    )
                # Final Layer-1 re-run so the summary reflects the state
                # after any Layer-2 fix / optimisation round (incl. rollback).
                layer1 = await run_layer1(bridge, contract)
                layer1_text = layer1.to_text()
                log_stage("verify-layer1-final",
                          hard_failures=len(layer1.hard_failures),
                          zero_score_risks=len(layer1.zero_score_risks),
                          cost_usd=round(ledger.estimated_cost_usd(), 4))

        summary += f"\n\nDeliverables: {', '.join(d['path'] for d in contract) or 'none'}."
        summary += f"\nVerification (Layer 1 deterministic):\n{layer1_text}"
        return summary

    except Cancelled:
        # Cancel guard: send done with the best summary so far (<2 s).
        log_stage("cancelled", seconds=round(time.monotonic() - started, 1))
        return summary + "\n(Task cancelled by evaluator; best draft delivered.)"
    except Exception as exc:  # never crash the socket without a final message
        log_stage("pipeline-error", error_type=type(exc).__name__)
        return summary + "\n(Harness error during run; deliverables on disk stand.)"


async def session(ws: websockets.WebSocketServerProtocol) -> None:
    bridge = Bridge(ws)
    try:
        final_message = await run_task(bridge)
    except Cancelled:
        final_message = "Task cancelled before any work completed."
    except Exception:
        final_message = "Harness error before task start; no deliverable."
    try:
        if not bridge.cancelled:
            await bridge.done(final_message)
        else:
            # Even after cancel we may still send done within the 10 s grace.
            await asyncio.wait_for(bridge.done(final_message), timeout=8)
    except Exception:
        pass
    finally:
        await bridge.close()


async def main() -> None:
    # Protocol PORT is 8765 (kit/protocol.py); the evaluator sets PORT, so
    # this default only matters when serve.py is run standalone.
    port = int(os.environ.get("PORT", "8765"))
    async with websockets.serve(
        session, "0.0.0.0", port, max_size=16 * 1024 * 1024, ping_interval=None
    ):
        log_stage("listening", port=port)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
