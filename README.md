# ple-harness

Clean-room agent harness for the Kaggle competition **Google — Agent Harness
on Physical-Engineering's Last Exam** (PLE). Entry name `ple-harness`,
model `google-cloud/gemini-4-neon`.

> Status: **v0.1 scaffold** (7 Dec 2026). The 5 components are implemented
> and unit-tested offline. `kit check` and the dev-set run are NOT yet done:
> they need (a) the owner's approval to process the cloned kit repos and
> (b) a real Docker host — neither is available on the build VM.

## Thesis (from the build plan)

Winning means flipping the hard-constraint gate **G: 0 → 1** (a single broken
hard constraint caps an item at 0.4) while staying cheap on the Pareto
frontier (target **<$8–$10/task** on Gemini 4 Neon, vs $10.71 for the best
published Neon baseline at 0.519 test). Zero-score runs (23.2% of baselines)
are eliminated with an early compliant draft + path audit + graceful cancel.

## Architecture (5 components)

```
evaluator ── WebSocket v1 ──► serve.py + taskbridge.py
                                  1. surveyor.py   (~8% time)  file/revision/tool map
                                  2. planner.py    (~10% time) deliverable contract +
                                                    constraint register (G / O / rubric)
                                  3. executor.py   (~52% time) engineering-first loop,
                                                    early draft before 45% of time
                                  4. verifier.py   (~25% time) Layer 1 deterministic
                                                    ($0) + Layer 2 fresh-context PE
                                                    review, backup/rollback
                                  5. ledger.py     (continuous) token/cost telemetry,
                                                    usage frames, cost + loop governor
                               support: llm_client.py (streaming, retry 429/5xx,
                               per-model quirks, cache marks), mcp_router.py
                               (lazy catalog: mcp_find/mcp_call past 128 tools),
                               context_mgr.py (truncation + compaction + pinned
                               SURVEY/CONSTRAINTS), prompts.py (role prompts)
```

## Files

| Path | What it is |
|---|---|
| `submission.yaml` | Entry: name `ple-harness`, `model_api: google-cloud/gemini-4-neon`, `uv venv` install, `serve.py` on `$PORT` |
| `serve.py` | WebSocket server + 5-stage orchestrator |
| `taskbridge.py` | Clean-room PLE protocol v1 (exec/read_file/write_file/http, usage/done, cancel <2 s) |
| `src/llm_client.py` | OpenAI-compatible streaming client, retry policy, model quirks |
| `src/mcp_router.py` | Streamable-HTTP MCP client, lazy catalog |
| `src/context_mgr.py` | Truncation, compaction, pinned state |
| `src/surveyor.py` | Stage 1 survey |
| `src/planner.py` | Stage 2 plan + constraint register |
| `src/executor.py` | Stage 3 agent loop + early-draft + stagnation guards |
| `src/verifier.py` | Stage 4: Layer-1 deterministic audits, closed-form solvers (AISC/NEC/ASHRAE-style), Layer-2 PE review |
| `src/ledger.py` | Stage 5: cost governor |
| `src/prompts.py` | Role system prompts (no task content hardcoded) |
| `tests/` | Unit tests for our own code only (mock evaluator, synthetic files) |
| `artifacts/` | Filled by `eval/run.py` (dev-set run) — empty in v0.1 |

## Verifier: above the public top average

Hard-gate verification is now public consensus (3 published notebooks), so
the edge must come from verifier *quality*, not the idea:

- **Closed-form solvers per standard** — AISC-style beam D/C (`M=wL²/8`,
  `φMn=0.9·Fy·Zx`), NEC voltage-drop + ampacity derating, ASHRAE-style
  `Q=U·A·ΔT`, LCC/NPV — computed, never guessed.
- **Cold-read Layer 2** — fresh-context PE reviewer with no worker history.
- **Revision authority** — governing revision locked in the survey; backup +
  automatic rollback before any objective optimisation.
- **Strict zero-score audit** — every contracted deliverable must exist,
  be non-empty, and parse; Excel error cells, broken IFC/DXF, uncompilable
  `.py`, empty `.docx`/`.pdf` are hard failures.
- **Unit-homogeneity audit** — mixed SI/imperial units flagged.

## Rules the harness obeys

- **Fair play:** no task-specific branching, no reading of graders or
  `artifacts/`, no internet except the model endpoint, no provider-hosted
  tools, no logging of task prompts or file contents (zero-task-log —
  stdout carries stage names + numbers only).
- **Engineering-first:** every number is computed by a Python script run
  in the task container; nothing is done by mental arithmetic.
- **Cost:** soft cap $10/task, hard cap $25; extra verify rounds stop when
  marginal gain is low and the soft cap is passed.

## Reproduce (local, offline tests only)

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -q
```

`kit check` and the dev-set run need a Docker host + the owner's approval
to process the cloned kit; see `hidden_files/BUILD-V01-20261207.md` in the
coordinator workspace for the exact blockers.

## License

Apache License 2.0 — see `LICENSE`. Copyright 2026 HASAN ASGAP.
