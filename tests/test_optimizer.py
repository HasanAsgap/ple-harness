"""Unit tests for optimizer.py (v0.2) — objective-optimisation orchestration.

Fakes only: an in-memory bridge filesystem, a scripted fake LLM, the real
Executor/Ledger/ContextManager. No model calls, no network, no clone code.
"""
import asyncio
import base64
import re

import pytest
import pytest_asyncio

from src.context_mgr import ContextManager
from src.executor import Executor
from src.ledger import Ledger
from src.llm_client import ChatResult
from src.optimizer import (
    OptimizationOutcome,
    accept_optimization,
    extract_hard_fail_lines,
    extract_objective_gaps,
    extract_rubric_gaps,
    run_layer2_fail_fix,
    run_objective_optimization,
    run_targeted_fix_round,
)
from src.verifier import Finding, Layer1Report, run_layer1
from taskbridge import Cancelled

OUT = "/app/files/out.txt"


class FakeBridge:
    """In-memory filesystem + backup snapshot, speaking the bridge API."""

    def __init__(self, files=None, dirs=None):
        self.files = dict(files or {})
        self.dirs = dict(dirs or {})
        self.backup = None
        self.backup_should_fail = False
        self.cancelled = False
        self.usage_calls = []

    async def usage(self, model, i, o, c):
        self.usage_calls.append((model, i, o, c))

    async def read_file(self, path):
        if path in self.files:
            data = self.files[path]
            return {"ok": True, "size": len(data),
                    "content_b64": base64.b64encode(data).decode()}
        return {"ok": False, "error": f"not found: {path}"}

    async def write_file(self, path, content, append=False):
        if append and path in self.files:
            self.files[path] += content
        else:
            self.files[path] = bytes(content)
        return {"ok": True, "size": len(self.files[path])}

    async def exec(self, command, timeout_sec=None):
        if "cp -r" in command and "/tmp/ple_backup" in command:
            if self.backup is not None:
                self.files.update(dict(self.backup))
            return {"exit_code": 0, "output": "restored:0",
                    "timed_out": False, "truncated": False}
        if "cp --parents" in command and "/tmp/ple_backup" in command:
            if self.backup_should_fail:
                return {"exit_code": 1, "output": "cp failed",
                        "timed_out": False, "truncated": False}
            paths = re.findall(r'"([^"]+)"', command)
            self.backup = {p: self.files[p] for p in paths if p in self.files}
            return {"exit_code": 0, "output": "",
                    "timed_out": False, "truncated": False}
        if '[ -d "' in command:
            path = re.findall(r'"([^"]+)"', command)[0]
            if path in self.dirs and self.dirs[path]:
                return {"exit_code": 0, "output": "DIR_OK",
                        "timed_out": False, "truncated": False}
            if path in self.dirs:
                return {"exit_code": 0, "output": "DIR_EMPTY",
                        "timed_out": False, "truncated": False}
            return {"exit_code": 0, "output": "DIR_MISSING",
                    "timed_out": False, "truncated": False}
        return {"exit_code": 0, "output": "",
                "timed_out": False, "truncated": False}


class FakeLLM:
    """Scripted model: returns configured text + tool calls."""

    def __init__(self, text="", tool_calls=None, delay=0.0, error=None):
        self.model = "gemini-4-neon"
        self.text = text
        self.tool_calls = tool_calls or []
        self.delay = delay
        self.error = error
        self.chat_calls = 0

    async def chat(self, messages, tools=None, on_usage=None):
        self.chat_calls += 1
        if self.error is not None:
            raise self.error
        if self.delay:
            await asyncio.sleep(self.delay)
        if on_usage is not None:
            await on_usage(100, 50, 10)
        return ChatResult(text=self.text, tool_calls=list(self.tool_calls),
                          input_tokens=100, output_tokens=50,
                          cache_read_tokens=10)


def make_executor(bridge, llm):
    return Executor(bridge, llm, Ledger(model="gemini-4-neon"),
                    ContextManager())


def passing_layer1():
    return Layer1Report(checked_files=[OUT])


def failing_layer1():
    return Layer1Report(
        checked_files=[OUT],
        findings=[Finding("CRITICAL-HARD", "file-empty", "empty")],
    )


def write_call(path, content):
    return {"id": "call-1", "type": "function",
            "function": {"name": "write_file",
                         "arguments": '{"path": "%s", "content": %s}'
                         % (path, __import__("json").dumps(content))}}


# -- extraction ------------------------------------------------------------

def test_extract_gaps():
    layer2 = {"findings": [
        {"line": "[HARD-FAIL] cost: D/C 1.2 > 1.0 -> fix"},
        {"line": "[OBJECTIVE-GAP] cost: trim margin 1.5 -> 1.2"},
        {"line": "[RUBRIC-GAP] memo: no citation for wind load"},
        {"line": "PASS cost-check"},
    ]}
    assert extract_hard_fail_lines(layer2) == ["[HARD-FAIL] cost: D/C 1.2 > 1.0 -> fix"]
    assert extract_objective_gaps(layer2) == ["[OBJECTIVE-GAP] cost: trim margin 1.5 -> 1.2"]
    assert extract_rubric_gaps(layer2) == ["[RUBRIC-GAP] memo: no citation for wind load"]


def test_extract_gaps_empty():
    assert extract_objective_gaps({"findings": []}) == []
    assert extract_hard_fail_lines({}) == []


# -- accept/reject decision -------------------------------------------------

def test_accept_optimization_happy():
    before = passing_layer1()
    after = passing_layer1()
    ok, _ = accept_optimization(before, after)
    assert ok is True


def test_accept_optimization_rejects_new_hard():
    before = passing_layer1()
    after = failing_layer1()
    ok, reason = accept_optimization(before, after)
    assert ok is False
    assert "fails Layer 1" in reason


def test_accept_optimization_rejects_new_zero_score_risk():
    before = passing_layer1()
    after = Layer1Report(checked_files=[OUT],
                         zero_score_risks=["deliverable is empty: /app/files/x.txt"])
    ok, reason = accept_optimization(before, after)
    assert ok is False
    assert "zero-score" in reason


# -- shared fix round -------------------------------------------------------

@pytest.mark.asyncio
async def test_fix_round_executes_tool_calls():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM(text="fixed it", tool_calls=[write_call(OUT, "good improved\n")])
    executor = make_executor(bridge, llm)
    result = await run_targeted_fix_round(
        bridge=bridge, llm=llm, executor=executor,
        ledger=executor.ledger, system_prompt="sys",
        user_content="fix the gap",
    )
    assert result["tool_calls_executed"] == 1
    assert bridge.files[OUT] == b"good improved\n"
    assert bridge.usage_calls  # usage recorded via on_usage


@pytest.mark.asyncio
async def test_fix_round_model_error_is_returned_not_raised():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM(error=RuntimeError("boom"))
    executor = make_executor(bridge, llm)
    result = await run_targeted_fix_round(
        bridge=bridge, llm=llm, executor=executor,
        ledger=executor.ledger, system_prompt="sys", user_content="fix",
    )
    assert "boom" in result["error"]
    assert result["tool_calls_executed"] == 0


@pytest.mark.asyncio
async def test_fix_round_cancel_propagates():
    bridge = FakeBridge(files={OUT: b"good\n"})
    bridge.cancelled = True
    llm = FakeLLM(text="slow", delay=5.0)
    executor = make_executor(bridge, llm)
    with pytest.raises(Cancelled):
        await run_targeted_fix_round(
            bridge=bridge, llm=llm, executor=executor,
            ledger=executor.ledger, system_prompt="sys", user_content="fix",
        )


# -- objective optimisation -------------------------------------------------

@pytest.mark.asyncio
async def test_optimization_accepted():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM(text="trimmed", tool_calls=[write_call(OUT, "good improved\n")])
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"],
        remaining_sec=3600.0,
    )
    assert outcome.status == "accepted"
    assert bridge.files[OUT] == b"good improved\n"
    assert bridge.backup is not None  # backup was taken first


@pytest.mark.asyncio
async def test_optimization_rolled_back_on_regression():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM(text="broke it", tool_calls=[write_call(OUT, "")])
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"],
        remaining_sec=3600.0,
    )
    assert outcome.status == "rolled_back"
    assert bridge.files[OUT] == b"good\n"  # restored
    assert outcome.layer1_after is not None
    assert outcome.layer1_after.passed is True


@pytest.mark.asyncio
async def test_optimization_skipped_no_gaps():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM()
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(), gaps=[], remaining_sec=3600.0,
    )
    assert outcome.status == "skipped_no_gaps"
    assert llm.chat_calls == 0


@pytest.mark.asyncio
async def test_optimization_skipped_no_pass():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM()
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=failing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"], remaining_sec=3600.0,
    )
    assert outcome.status == "skipped_no_pass"
    assert llm.chat_calls == 0


@pytest.mark.asyncio
async def test_optimization_skipped_time():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM()
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"], remaining_sec=300.0,
    )
    assert outcome.status == "skipped_time"
    assert llm.chat_calls == 0


@pytest.mark.asyncio
async def test_optimization_skipped_budget():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM()
    executor = make_executor(bridge, llm)
    executor.ledger.record_call("gemini-4-neon", 4_000_000, 0, 0)  # $12 > $10 cap
    assert executor.ledger.over_soft_cap() is True
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"], remaining_sec=3600.0,
    )
    assert outcome.status == "skipped_budget"
    assert llm.chat_calls == 0


@pytest.mark.asyncio
async def test_optimization_failed_when_backup_fails():
    bridge = FakeBridge(files={OUT: b"good\n"})
    bridge.backup_should_fail = True
    llm = FakeLLM(text="x", tool_calls=[write_call(OUT, "changed\n")])
    executor = make_executor(bridge, llm)
    outcome = await run_objective_optimization(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer1_before=passing_layer1(),
        gaps=["[OBJECTIVE-GAP] cost: trim margin"], remaining_sec=3600.0,
    )
    assert outcome.status == "failed"
    assert "backup failed" in outcome.detail
    assert llm.chat_calls == 0  # fail closed: no fix round at all
    assert bridge.files[OUT] == b"good\n"


# -- Layer-2 FAIL fix -------------------------------------------------------

@pytest.mark.asyncio
async def test_layer2_fail_fix_repairs():
    bridge = FakeBridge(files={OUT: b""})
    llm = FakeLLM(text="fixed", tool_calls=[write_call(OUT, "fixed\n")])
    executor = make_executor(bridge, llm)
    layer2 = {"verdict": "FAIL (1 hard failures)", "findings": [
        {"line": "[HARD-FAIL] file-empty: out.txt is empty -> write it"},
    ]}
    result = await run_layer2_fail_fix(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer2=layer2, system_prompt="sys",
    )
    assert result["status"] == "fixed"
    assert result["layer1_after"].passed is True


@pytest.mark.asyncio
async def test_layer2_fail_fix_still_failing():
    bridge = FakeBridge(files={OUT: b""})
    llm = FakeLLM(text="no-op", tool_calls=[])
    executor = make_executor(bridge, llm)
    layer2 = {"verdict": "FAIL (1 hard failures)", "findings": [
        {"line": "[HARD-FAIL] file-empty: out.txt is empty -> write it"},
    ]}
    result = await run_layer2_fail_fix(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer2=layer2, system_prompt="sys",
    )
    assert result["status"] == "still_failing"


@pytest.mark.asyncio
async def test_layer2_fail_fix_skipped_without_hard_fails():
    bridge = FakeBridge(files={OUT: b"good\n"})
    llm = FakeLLM()
    executor = make_executor(bridge, llm)
    result = await run_layer2_fail_fix(
        bridge=bridge, llm_factory=lambda: llm, executor=executor,
        ledger=executor.ledger, contract=[{"path": OUT}],
        layer2={"verdict": "PASS", "findings": []}, system_prompt="sys",
    )
    assert result["status"] == "skipped_no_hard_fails"
    assert llm.chat_calls == 0
