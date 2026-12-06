"""Unit tests for taskbridge.py (our own code only).

A mock evaluator speaks the PLE protocol v1 over a real local WebSocket:
sends the task message, answers exec/read_file/write_file/http, and can
issue a cancel. No clone content is executed anywhere here.
"""
import asyncio
import base64
import json
import time

import pytest
import pytest_asyncio
import websockets

from taskbridge import (
    Bridge,
    Cancelled,
    MalformedRequestError,
    Task,
    TaskLimits,
    validate_frame_size,
    validate_id,
)

TASK_MSG = {
    "type": "task",
    "protocol": 1,
    "session": "test-session-1",
    "instruction": "Write hello.txt with the word HELLO.",
    "workdir": "/app",
    "limits": {
        "agent_timeout_sec": 600,
        "exec_timeout_sec": 60,
        "max_output_bytes": 100000,
        "max_write_bytes": 10000000,
    },
    "mcp_servers": [],
}


class MockEvaluator:
    """Minimal evaluator: answers requests, records one-way messages."""

    def __init__(self, tmp_path, cancel_after=None):
        self.tmp = tmp_path
        self.received_oneway = []
        self.cancel_after = cancel_after
        self.done_at = None
        self.cancel_sent_at = None

    async def handler(self, ws):
        await ws.send(json.dumps(TASK_MSG))
        cancel_task = None
        if self.cancel_after is not None:
            cancel_task = asyncio.create_task(self._send_cancel_later(ws))
        try:
            async for raw in ws:
                msg = json.loads(raw)
                mtype = msg.get("type")
                if mtype in ("log", "usage", "done", "error"):
                    self.received_oneway.append(msg)
                    if mtype == "done":
                        self.done_at = time.monotonic()
                    continue
                if mtype == "exec":
                    # Answer in a background task: a real evaluator handles
                    # requests concurrently, so the read loop must stay free
                    # (e.g. to receive `done` while a long exec is pending).
                    asyncio.create_task(self._answer_exec(ws, msg))
                elif mtype == "read_file":
                    p = self.tmp / msg["path"].lstrip("/")
                    if p.is_file():
                        data = p.read_bytes()
                        await ws.send(json.dumps({
                            "type": "result", "id": msg["id"], "ok": True,
                            "content_b64": base64.b64encode(data).decode(),
                            "size": len(data), "truncated": False,
                        }))
                    else:
                        await ws.send(json.dumps({
                            "type": "result", "id": msg["id"], "ok": False,
                            "error": "no such file",
                        }))
                elif mtype == "write_file":
                    p = self.tmp / msg["path"].lstrip("/")
                    p.parent.mkdir(parents=True, exist_ok=True)
                    data = base64.b64decode(msg["content_b64"])
                    mode = "ab" if msg.get("append") else "wb"
                    with open(p, mode) as fh:
                        fh.write(data)
                    await ws.send(json.dumps({
                        "type": "result", "id": msg["id"], "ok": True,
                        "size": p.stat().st_size,
                    }))
                elif mtype == "http":
                    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}}).encode()
                    await ws.send(json.dumps({
                        "type": "result", "id": msg["id"], "ok": True,
                        "status": 200, "headers": {"Content-Type": "application/json"},
                        "body_b64": base64.b64encode(body).decode(),
                        "truncated": False,
                    }))
                else:
                    await ws.send(json.dumps({
                        "type": "result", "id": msg.get("id"), "ok": False,
                        "error": f"unknown type {mtype}",
                    }))
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            if cancel_task is not None:
                cancel_task.cancel()

    async def _answer_exec(self, ws, msg):
        await asyncio.sleep(0.05)
        cmd = msg.get("command", "")
        if cmd.startswith("sleep "):
            await asyncio.sleep(float(cmd.split()[1]))
            out = "slept"
        elif cmd.startswith("echo "):
            out = cmd[5:]
        else:
            out = "ok"
        try:
            await ws.send(json.dumps({
                "type": "result", "id": msg["id"],
                "exit_code": 0, "output": out,
                "truncated": False, "timed_out": False,
            }))
        except websockets.exceptions.ConnectionClosed:
            pass

    async def _send_cancel_later(self, ws):
        await asyncio.sleep(self.cancel_after)
        self.cancel_sent_at = time.monotonic()
        await ws.send(json.dumps({"type": "cancel", "reason": "timeout"}))


@pytest_asyncio.fixture
async def mock_server(tmp_path):
    evaluator = MockEvaluator(tmp_path)
    server = await websockets.serve(evaluator.handler, "127.0.0.1", 0, max_size=16 * 1024 * 1024, ping_interval=None)
    port = server.sockets[0].getsockname()[1]
    yield evaluator, port
    server.close()
    await server.wait_closed()


async def _connect(port):
    ws = await websockets.connect(f"ws://127.0.0.1:{port}", max_size=16 * 1024 * 1024, ping_interval=None)
    bridge = Bridge(ws)
    task = await bridge.recv_task()
    return ws, bridge, task


@pytest.mark.asyncio
async def test_task_message_parsed(mock_server):
    _, port = mock_server
    ws, bridge, task = await _connect(port)
    try:
        assert task.session == "test-session-1"
        assert task.workdir == "/app"
        assert task.limits.agent_timeout_sec == 600
        assert task.limits.exec_timeout_sec == 60
        assert task.instruction.startswith("Write hello.txt")
        assert task.time_left_sec() is not None and task.time_left_sec() <= 600
    finally:
        await bridge.close()
        await ws.close()


@pytest.mark.asyncio
async def test_exec_read_write_roundtrip(mock_server, tmp_path):
    evaluator, port = mock_server
    ws, bridge, _ = await _connect(port)
    try:
        res = await bridge.exec("echo HELLO-WORLD")
        assert res["exit_code"] == 0 and res["output"] == "HELLO-WORLD"

        w = await bridge.write_file("out/hello.txt", b"HELLO")
        assert w["ok"] is True and w["size"] == 5
        w2 = await bridge.write_file("out/hello.txt", b"!", append=True)
        assert w2["size"] == 6

        r = await bridge.read_file("out/hello.txt")
        assert r["ok"] is True
        assert base64.b64decode(r["content_b64"]) == b"HELLO!"

        missing = await bridge.read_file("nope.txt")
        assert missing["ok"] is False
    finally:
        await bridge.close()
        await ws.close()


@pytest.mark.asyncio
async def test_http_roundtrip(mock_server):
    _, port = mock_server
    ws, bridge, _ = await _connect(port)
    try:
        res = await bridge.http(
            "POST", "http://127.0.0.1:8000/mcp/",
            headers={"Content-Type": "application/json"},
            body=b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}',
        )
        assert res["ok"] is True and res["status"] == 200
        assert json.loads(base64.b64decode(res["body_b64"]))["result"] == {"ok": True}
    finally:
        await bridge.close()
        await ws.close()


@pytest.mark.asyncio
async def test_usage_log_done_oneway(mock_server):
    evaluator, port = mock_server
    ws, bridge, _ = await _connect(port)
    try:
        await bridge.log("stage=execute turns=3")
        await bridge.usage("gemini-4-neon", 100, 50, 10)
        await bridge.done("Wrote out/hello.txt")
        await asyncio.sleep(0.2)
        types = [m["type"] for m in evaluator.received_oneway]
        assert types == ["log", "usage", "done"]
        usage = evaluator.received_oneway[1]
        assert usage["input_tokens"] == 100 and usage["cache_read_tokens"] == 10
    finally:
        await bridge.close()
        await ws.close()


@pytest.mark.asyncio
async def test_cancel_raises_and_done_within_2s(tmp_path):
    evaluator = MockEvaluator(tmp_path, cancel_after=0.3)
    server = await websockets.serve(evaluator.handler, "127.0.0.1", 0, max_size=16 * 1024 * 1024, ping_interval=None)
    port = server.sockets[0].getsockname()[1]
    ws, bridge, _ = await _connect(port)
    try:
        with pytest.raises(Cancelled):
            await bridge.exec("sleep 30", timeout_sec=30)
        assert bridge.cancelled is True
        t0 = time.monotonic()
        await bridge.done("Best draft delivered before cancel.")
        await asyncio.sleep(0.2)
        assert evaluator.done_at is not None
        assert evaluator.done_at - evaluator.cancel_sent_at < 2.0
        assert time.monotonic() - t0 < 2.0
    finally:
        await bridge.close()
        await ws.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_eight_concurrent_limit(mock_server):
    _, port = mock_server
    ws, bridge, _ = await _connect(port)
    try:
        # 9 slow execs (0.5 s each on the mock). With max 8 concurrent the
        # batch must take ~1.0 s (8 + 1), not 0.5 s (all at once).
        t0 = time.monotonic()
        results = await asyncio.gather(
            *[bridge.exec("sleep 0.5") for _ in range(9)]
        )
        elapsed = time.monotonic() - t0
        assert all(r["exit_code"] == 0 for r in results)
        assert elapsed >= 0.9, f"9th request did not wait for a slot: {elapsed:.2f}s"
        assert elapsed < 2.5
    finally:
        await bridge.close()
        await ws.close()


def test_validate_id_rejects_bad_ids():
    with pytest.raises(MalformedRequestError):
        validate_id("")
    with pytest.raises(MalformedRequestError):
        validate_id(None)
    with pytest.raises(MalformedRequestError):
        validate_id("x" * 129)
    assert validate_id("abc-123") == "abc-123"


def test_validate_frame_size():
    validate_frame_size(b"x" * (16 * 1024 * 1024))
    with pytest.raises(MalformedRequestError):
        validate_frame_size(b"x" * (16 * 1024 * 1024 + 1))


@pytest.mark.asyncio
async def test_malformed_outgoing_requests_rejected(mock_server):
    _, port = mock_server
    ws, bridge, _ = await _connect(port)
    try:
        with pytest.raises(MalformedRequestError):
            await bridge.exec("")
        with pytest.raises(MalformedRequestError):
            await bridge.exec("echo hi\x00bye")
        with pytest.raises(MalformedRequestError):
            await bridge.write_file("big.bin", b"x" * (10 * 1024 * 1024 + 1))
        with pytest.raises(MalformedRequestError):
            await bridge.usage("model", -1, 0, 0)
    finally:
        await bridge.close()
        await ws.close()


def test_exec_timeout_clamping():
    limits = TaskLimits(agent_timeout_sec=600, exec_timeout_sec=60)
    task = Task(session="s", instruction="i", workdir="/app", limits=limits)
    assert task.exec_timeout_for(None) == 60  # capped by exec_timeout_sec
    assert task.exec_timeout_for(30) == 30
    assert task.exec_timeout_for(600) == 60
    # Remaining-time clamp: agent timeout 5 s, 0.5 s already elapsed ->
    # remaining ~4.5 s -> timeout is int(4.5)-2 = 2 s.
    task2 = Task(session="s", instruction="i", workdir="/app",
                 limits=TaskLimits(agent_timeout_sec=5, exec_timeout_sec=600))
    task2.received_at = time.monotonic() - 0.5
    assert task2.exec_timeout_for(120) == 2
