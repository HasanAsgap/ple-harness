# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""executor.py — Stage 3: guided execution loop (budget ~52% of task time).

The agent loop: model turns with tools (exec / read_file / write_file /
mcp_find / mcp_call), governed by the ledger and the milestone plan.

Guards:
- Early compliant draft: if the early-draft deadline (45% of task time)
  passes with no deliverable on disk, the next turn is forced into
  draft-writing mode (no new exploration).
- Stagnation: 3 identical tool calls with no file change -> pivot prompt.
- Wrap-up: when <=240 s remain, stop modelling and produce done.
- All numeric work goes through Python scripts in the task container
  (engineering-first rule); the model is instructed so in prompts.py.
- Tool outputs are truncated via context_mgr; context compacts with
  SURVEY / CONSTRAINTS / PLAN pinned.
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from typing import Any, Optional

from .context_mgr import ContextManager, truncate_tool_output
from .ledger import Ledger
from .llm_client import chat_cancellable, parse_tool_arguments
from . import prompts

WRAP_UP_SEC = 240
MAX_TURNS = 120
SCRATCH_DIR = "/tmp/ple_work"

BASE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec",
            "description": "Run a bash command in the task container workdir. Use Python scripts for all calculations. Working directory changes do not persist between calls; use absolute paths.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout_sec": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the task container (base64, max 10 MB).",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write text content to a file in the task container (max 10 MB per call; use append for larger files). Parent directories are created automatically.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                    "append": {"type": "boolean"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


class Executor:
    def __init__(
        self,
        bridge: Any,
        llm_client: Any,
        ledger: Ledger,
        ctx: ContextManager,
        mcp_router: Optional[Any] = None,
        max_turns: int = MAX_TURNS,
    ) -> None:
        self.bridge = bridge
        self.llm = llm_client
        self.ledger = ledger
        self.ctx = ctx
        self.mcp = mcp_router
        self.max_turns = max_turns
        self.turns = 0
        self.deliverables_written: set[str] = set()
        self.draft_forced = False

    # -- tool dispatch ------------------------------------------------------

    async def _run_tool(self, name: str, args: dict) -> str:
        bridge = self.bridge
        files_changed = False
        try:
            if name == "exec":
                res = await bridge.exec(
                    args.get("command", ""), args.get("timeout_sec")
                )
                out = res.get("output") or res.get("error") or ""
                if res.get("exit_code") == 0:
                    files_changed = True  # exec may change files; verifier re-checks
                return (
                    f"exit_code={res.get('exit_code')} "
                    f"timed_out={res.get('timed_out')} "
                    f"truncated={res.get('truncated')}\n{out}"
                )
            if name == "read_file":
                res = await bridge.read_file(args.get("path", ""))
                if not res.get("ok"):
                    return f"ERROR: {res.get('error', 'read failed')}"
                raw = base64.b64decode(res.get("content_b64") or "")
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return f"<binary file, {len(raw)} bytes>"
            if name == "write_file":
                path = args.get("path", "")
                content = args.get("content", "")
                res = await bridge.write_file(
                    path, content.encode("utf-8"), append=bool(args.get("append"))
                )
                if res.get("ok"):
                    files_changed = True
                    self.deliverables_written.add(path)
                    return f"WROTE {path} ({res.get('size')} bytes)"
                return f"ERROR: {res.get('error', 'write failed')}"
            if name == "mcp_find" and self.mcp is not None:
                found = self.mcp.find(args.get("query", ""))
                return json.dumps(
                    [
                        {"server": t.server, "name": t.name, "description": t.description}
                        for t in found
                    ],
                    indent=2,
                )
            if name == "mcp_call" and self.mcp is not None:
                result = await self.mcp.call(
                    args.get("server", ""), args.get("tool", ""), args.get("args") or {}
                )
                return json.dumps(result, default=str)[:20000]
            return f"ERROR: unknown tool {name}"
        finally:
            self.ledger.record_tool_call(f"{name}", files_changed=files_changed)

    def _tools(self) -> list[dict]:
        tools = list(BASE_TOOLS)
        if self.mcp is not None:
            tools.extend(self.mcp.tool_schemas_for_model())
        return tools

    # -- main loop ------------------------------------------------------------

    async def run(
        self,
        instruction: str,
        plan: dict,
        deadline: Optional[float],
        draft_deadline: float,
    ) -> dict:
        """Run the agent loop until done, wrap-up, cancel, or turn cap.

        Returns a dict with the final summary text and deliverable status.
        """
        bridge = self.bridge
        self.ctx.add({"role": "user", "content": "TASK INSTRUCTION (verbatim):\n" + instruction})
        await bridge.exec(f"mkdir -p {SCRATCH_DIR}", timeout_sec=30)

        summary = "No deliverable produced yet."

        async def _on_usage(i: int, o: int, c: int) -> None:
            self.ledger.record_call(self.llm.model, i, o, c)
            await bridge.usage(self.llm.model, i, o, c)

        while self.turns < self.max_turns:
            self.turns += 1
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= WRAP_UP_SEC:
                break  # wrap-up: stop modelling, verify + done
            if bridge.cancelled:
                break

            # Early-draft guard: past 45% with no deliverable -> force draft.
            if (
                not self.draft_forced
                and time.monotonic() >= draft_deadline
                and not self.deliverables_written
            ):
                self.draft_forced = True
                self.ctx.add(
                    {
                        "role": "user",
                        "content": (
                            "EARLY-DRAFT GUARD: over 45% of task time has passed "
                            "and no deliverable exists yet. STOP exploring. Write "
                            "a first COMPLIANT draft of every deliverable in the "
                            "contract NOW, using the best numbers you have, then "
                            "refine. A missing deliverable scores 0."
                        ),
                    }
                )

            if self.ledger.is_stagnating():
                self.ctx.add(
                    {
                        "role": "user",
                        "content": (
                            "STAGNATION GUARD: your last tool calls repeated "
                            "without changing any file. PIVOT: try a different "
                            "approach, a different file, or move on to the next "
                            "deliverable. Do not repeat the same call."
                        ),
                    }
                )

            if self.ctx.needs_compaction():
                self.ctx.compact()

            messages = self.ctx.build_messages(prompts.EXECUTOR_SYSTEM)

            try:
                # Cancellable: a plain await here could block for minutes
                # inside a streaming call while the evaluator's cancel
                # waits; chat_cancellable aborts within ~0.5 s. Cancelled
                # must re-raise (it is an Exception subclass) — swallowing
                # it would let the pipeline continue into verification
                # after a cancel.
                result = await chat_cancellable(
                    self.llm, bridge, messages, tools=self._tools(),
                    on_usage=_on_usage,
                )
            except Exception as exc:
                from taskbridge import Cancelled

                if isinstance(exc, Cancelled):
                    raise
                # Model error (incl. non-retryable 400): keep the draft, stop.
                break

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": result.text}
            if result.tool_calls:
                assistant_msg["tool_calls"] = result.tool_calls
            self.ctx.add(assistant_msg)

            if not result.tool_calls:
                # Model finished a turn without tools: treat text as progress
                # note; if it claims completion, verify via Layer 1 later.
                if result.text.strip():
                    summary = result.text.strip()[:2000]
                # Ask for the next concrete step unless time is nearly up.
                self.ctx.add(
                    {
                        "role": "user",
                        "content": (
                            "Continue: execute the next concrete step with tools, "
                            "or if all deliverables are written and verified, "
                            "reply with the single line: DONE <one-line summary>."
                        ),
                    }
                )
                if result.text.strip().upper().startswith("DONE "):
                    summary = result.text.strip()[5:][:2000]
                    break
                continue

            for tc in result.tool_calls:
                fn = tc.get("function", {})
                tool_name = fn.get("name", "")
                args = parse_tool_arguments(fn.get("arguments", ""))
                output = await self._run_tool(tool_name, args)
                self.ctx.add(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", ""),
                        "content": truncate_tool_output(output),
                    }
                )
                if bridge.cancelled:
                    break
            # Yield so the cancel pump and usage frames are processed promptly.
            await asyncio.sleep(0)

        # Wrap-up summary call: one final text-only chat (no tools) so the
        # final_message is a real summary for the rubric judge, not the last
        # tool-call echo. Only when >120 s remain (the call itself is
        # cancellable, so a deadline cancel still aborts it promptly).
        # Any failure keeps the previous summary.
        if not bridge.cancelled:
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is None or remaining > 120:
                try:
                    wrap_messages = self.ctx.build_messages(prompts.EXECUTOR_SYSTEM)
                    wrap_messages.append(
                        {
                            "role": "user",
                            "content": (
                                "WRAP-UP: the work is done. Reply with a concise "
                                "final summary for the grader: what was delivered "
                                "(file paths), the key computed results with "
                                "numbers and units, and which hard constraints "
                                "were verified. No tools. Keep it under 800 words."
                            ),
                        }
                    )
                    wrap = await chat_cancellable(
                        self.llm, bridge, wrap_messages, tools=None,
                        on_usage=_on_usage,
                    )
                    if wrap.text.strip():
                        summary = wrap.text.strip()[:4000]
                except Exception as exc:
                    from taskbridge import Cancelled

                    if isinstance(exc, Cancelled):
                        raise
                    pass  # keep the previous summary

        return {
            "summary": summary,
            "turns": self.turns,
            "deliverables_written": sorted(self.deliverables_written),
            "draft_forced": self.draft_forced,
        }
