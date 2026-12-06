# ple-harness

Clean-room agent harness for the Kaggle competition **Google — Agent Harness
on Physical-Engineering's Last Exam** (PLE). Entry name `ple-harness`,
model `google-cloud/gemini-4-neon`.

> Status: **v0.2 — full objective-optimisation orchestration** (7 Dec 2026).
> Unit tests **82/82 pass**. `kit check` (real, 7 Dec 2026): submission.yaml
> PASS, files PASS (23 files), build FAIL — this VM's Docker daemon cannot
> pull images (registry-1.docker.io unreachable, EOF) and cannot start
> containers (network-namespace bind-mount denied by the sandbox). The
> model/listen/smoke/MCP/cancel/artifacts stages are therefore unreachable
> here; they need a real Docker host with image access + a model proxy.
> The dev-set run additionally needs HF_TOKEN (gated dataset
> `google/physical-engineerings-last-exam`) and judge credentials via the
> same proxy (DEFAULT_JUDGE_MODEL `claude-opus-5-5`). No live model call
> has ever run against this harness.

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
                                  4b. optimizer.py  (v0.2) guarded objective
                                                    optimisation: backup → fix round
                                                    on OBJECTIVE-GAPs only → re-run
                                                    Layer 1 → accept or rollback
                                  5. ledger.py     (continuous) token/cost telemetry,
                                                    usage frames, cost + loop governor
                                                    (calibrated list prices, v0.2)
                               support: llm_client.py (streaming, retry 429/5xx,
                               per-model quirks, cache marks, cancellable
                               chat for the 10 s cancel grace), mcp_router.py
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
| `src/verifier.py` | Stage 4: Layer-1 deterministic audits, closed-form solvers (AISC/NEC/ASHRAE-style), Layer-2 PE review; .zip audit + directory deliverables (v0.2) |
| `src/optimizer.py` | v0.2: `run_objective_optimization` (backup → fix → re-verify → accept/rollback), `run_layer2_fail_fix`, shared `run_targeted_fix_round` |
| `src/ledger.py` | Stage 5: cost governor — calibrated list prices (`list-20261207`), Pareto anchors, `pareto_status()` |
| `src/prompts.py` | Role system prompts (no task content hardcoded) |
| `tests/` | Unit tests for our own code only (mock evaluator, synthetic files) |
| `artifacts/` | Filled by `eval/run.py` (dev-set run) — empty in v0.2 |

## v0.2: optimisation + calibrated pricing

- **Optimiser orchestration** — Layer-2 PASS + `[OBJECTIVE-GAP]`s → backup
  → one targeted fix round (`OPTIMIZER_SYSTEM`, gaps only) → Layer-1
  re-run → accept or automatic rollback + re-verify. Guards (all
  fail-closed): Layer 1 must pass first, ≥1 gap, >600 s remain, not over
  the soft cap, backup must succeed. Layer-2 FAIL gets one targeted fix
  round from the `[HARD-FAIL]` lines instead; optimisation never runs on
  FAIL. The verify cycle, FAIL fix, and optimiser share one cancellable
  fix-round helper.
- **Cancellable model calls** — every `llm.chat` in the pipeline goes
  through `chat_cancellable` (races the call against a `bridge.cancelled`
  watcher, 0.5 s poll). The kit's cancel test expects `done` within 10 s
  of the cancel frame; a plain await could block for minutes. Verified in
  unit tests: cancel aborts a 30 s call in <2 s. `Cancelled` is re-raised
  (never swallowed) in the executor loop and the wrap-up call.
- **Wrap-up summary call** — one final text-only chat (no tools) after
  the executor loop, so `final_message` is a real summary for the rubric
  judge (13/29 dev tasks are rubric-graded with `final_message: true`).
  Only when >120 s remain; failure keeps the previous summary.
- **Layer-1 gaps fixed from the real dev set** — 13/29 dev tasks list whole
  directory deliverables (`/filesystem/`, `/app/files/`); `read_file`
  cannot read a directory, so Layer 1 now checks them via exec
  (existence + non-emptiness) instead of false-failing them. Many
  deliverables are `submission.zip`: a `.zip` audit now checks validity,
  non-emptiness, and per-member CRC. Layer-2 verdict parsing accepts a
  bare `PASS` line and a missing `VERDICT:` line (with no hard fails).
- **Calibrated pricing** (`list-20261207`) — Neon $3.00/$15.00/$0.15,
  Carbon/Argon $4/$20/$0.20 (Dec-1 step), Hydrogen $1.50/$7.50/$0.075,
  Opus 5.5 $4/$20/$0.40, default = Neon. The v0.1 placeholders understated
  true cost ~2.4–3×. Soft cap $10 (just below Neon×claude-code $10.71,
  the best-scoring Pareto point) and hard cap $25 (above Neon×codex
  $19.89 + ~26% headroom). `Ledger.pareto_status()` reports the run's
  position vs those anchors; `PLE_PRICING_JSON` still overrides.
- **serve.py PORT default 8000 → 8765** (protocol PORT; the evaluator
  sets PORT anyway).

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
- **Cost:** soft cap $10/task, hard cap $25 (calibrated v0.2 against the
  ple-bench.com leaderboard); extra verify rounds stop when marginal gain
  is low and the soft cap is passed. `pareto_status()` reports the run
  against the Neon×claude-code ($10.71) and Neon×hermes ($18.13) anchors.

## Reproduce (local, offline tests only)

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements-dev.txt
.venv/bin/python -m pytest tests/ -q
```

`kit check` and the dev-set run need a Docker host with image access + a
model proxy (MODEL_PROXY_URL/KEY) + HF_TOKEN for the gated dataset; see
`hidden_files/BUILD-V02-20261207.md` in the coordinator workspace for the
exact blockers and the full v0.2 report.

## License

Apache License 2.0 — see `LICENSE`. Copyright 2026 HASAN ASGAP.
