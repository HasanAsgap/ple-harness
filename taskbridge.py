# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""taskbridge.py — clean-room implementation of the PLE serve protocol v1.

Written from the wire specification in the competition protocol document
(WebSocket v1: task message, exec/read_file/write_file/http requests,
log/usage/done/error one-way messages, cancel handling). No code was copied
from any sample implementation; this module was authored from the spec alone.

Wire rules implemented here:
- Every frame is one UTF-8 JSON object of at most 16 MiB.
- Every request carries an ``id``: non-empty UTF-8 string, at most 128 chars,
  no unpaired surrogates. Each valid request gets exactly one
  ``{"type": "result", "id": ...}`` reply.
- At most 8 requests run concurrently; one-way messages take no slot.
- ``exec`` runs ``bash -c <command>`` in the task container workdir;
  ``timeout_sec`` defaults to 120, capped by the task's ``exec_timeout_sec``
  and by remaining task time minus 2 s (minimum 1 s).
- ``read_file``/``write_file`` move base64 bytes, capped at 10 MiB per call;
  larger writes use ``append=True`` across calls.
- ``http`` reaches only the task's declared ``mcp_servers`` URLs.
- On ``cancel`` (task timeout) all in-flight requests fail fast with
  ``Cancelled`` so the harness can send ``done`` within ~2 seconds.
- This module never logs task content. Callers must not pass instruction
  text or file contents to any logger; only stage names and numeric
  metrics may be logged (zero-task-log rule).
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

MAX_FRAME_BYTES = 16 * 1024 * 1024
MAX_CONCURRENT_REQUESTS = 8
MAX_ID_CHARS = 128
MAX_WRITE_BYTES = 10 * 1024 * 1024
DEFAULT_EXEC_TIMEOUT_SEC = 120
CANCEL_DONE_GRACE_SEC = 10


class ProtocolError(Exception):
    """Raised when the wire protocol is violated (locally or by the peer)."""


class Cancelled(Exception):
    """Raised when the evaluator cancels the task (timeout)."""


class MalformedRequestError(ValueError):
    """Raised when a request we are about to send would be malformed."""


def validate_id(request_id: Any) -> str:
    """Validate a request id per the protocol; return it unchanged."""
    if not isinstance(request_id, str) or not request_id:
        raise MalformedRequestError("request id must be a non-empty string")
    if len(request_id) > MAX_ID_CHARS:
        raise MalformedRequestError("request id exceeds 128 characters")
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in request_id):
        raise MalformedRequestError("request id contains unpaired surrogates")
    return request_id


def _check_text_field(name: str, value: Any, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise MalformedRequestError(f"{name} must be a string")
    if not allow_empty and value == "":
        raise MalformedRequestError(f"{name} must not be empty")
    if "\x00" in value:
        raise MalformedRequestError(f"{name} must not contain a NUL byte")
    return value


def validate_frame_size(payload: bytes) -> None:
    if len(payload) > MAX_FRAME_BYTES:
        raise MalformedRequestError(
            f"frame of {len(payload)} bytes exceeds the 16 MiB limit"
        )


@dataclass
class TaskLimits:
    agent_timeout_sec: Optional[int] = None
    exec_timeout_sec: int = 600
    max_output_bytes: int = 100_000
    max_write_bytes: int = 10_000_000


@dataclass
class Task:
    """The opening ``task`` message of one WebSocket session."""

    session: str
    instruction: str
    workdir: str
    limits: TaskLimits = field(default_factory=TaskLimits)
    mcp_servers: list = field(default_factory=list)
    protocol: int = 1
    received_at: float = field(default_factory=time.monotonic)

    @property
    def deadline(self) -> Optional[float]:
        """Monotonic deadline for the task, or None when untimed."""
        if self.limits.agent_timeout_sec is None:
            return None
        return self.received_at + float(self.limits.agent_timeout_sec)

    def time_left_sec(self) -> Optional[float]:
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - time.monotonic())

    def exec_timeout_for(self, requested: Optional[int]) -> int:
        """Clamp an exec timeout per protocol: default 120, capped by the
        task's exec limit and by remaining task time minus 2 s (min 1 s)."""
        timeout = DEFAULT_EXEC_TIMEOUT_SEC if requested is None else int(requested)
        timeout = min(timeout, self.limits.exec_timeout_sec)
        remaining = self.time_left_sec()
        if remaining is not None:
            timeout = min(timeout, max(1, int(remaining) - 2))
        return max(1, timeout)


class Bridge:
    """One task session over a WebSocket connection to the evaluator.

    Usage (see serve.py): create with the accepted websocket, await
    ``recv_task()``, then use ``exec``/``read_file``/``write_file``/``http``
    and finish with ``done`` or ``error``. A background pump task dispatches
    ``result`` frames to awaiting requests and converts ``cancel`` into
    ``Cancelled`` everywhere.
    """

    def __init__(self, ws: Any) -> None:
        self._ws = ws
        self._pending: dict[str, asyncio.Future] = {}
        self._counter = 0
        self._slots = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)
        self._pump_task: Optional[asyncio.Task] = None
        self._cancelled = False
        self._cancel_reason: Optional[str] = None
        self._done_sent = False
        self.task: Optional[Task] = None

    # -- session setup ----------------------------------------------------

    async def recv_task(self) -> Task:
        """Read and validate the opening ``task`` message, start the pump."""
        raw = await self._ws.recv()
        try:
            msg = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ProtocolError(f"opening frame is not valid JSON: {exc}") from exc
        if not isinstance(msg, dict) or msg.get("type") != "task":
            raise ProtocolError("first message is not a task message")
        if msg.get("protocol") != 1:
            raise ProtocolError(f"unsupported protocol version: {msg.get('protocol')!r}")
        limits_raw = msg.get("limits") or {}
        limits = TaskLimits(
            agent_timeout_sec=limits_raw.get("agent_timeout_sec"),
            exec_timeout_sec=int(limits_raw.get("exec_timeout_sec") or 600),
            max_output_bytes=int(limits_raw.get("max_output_bytes") or 100_000),
            max_write_bytes=int(limits_raw.get("max_write_bytes") or 10_000_000),
        )
        self.task = Task(
            session=str(msg.get("session") or ""),
            instruction=str(msg.get("instruction") or ""),
            workdir=str(msg.get("workdir") or "/app"),
            limits=limits,
            mcp_servers=list(msg.get("mcp_servers") or []),
            protocol=1,
        )
        self._pump_task = asyncio.create_task(self._pump())
        return self.task

    # -- pump: dispatch inbound frames ------------------------------------

    async def _pump(self) -> None:
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    continue  # malformed inbound frame: ignore, never crash
                if not isinstance(msg, dict):
                    continue
                mtype = msg.get("type")
                if mtype == "result":
                    fut = self._pending.pop(msg.get("id"), None)
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif mtype == "cancel":
                    self._cancelled = True
                    self._cancel_reason = str(msg.get("reason") or "timeout")
                    self._fail_pending(Cancelled(f"task cancelled: {self._cancel_reason}"))
                # Unknown inbound types are ignored by design.
        except asyncio.CancelledError:
            raise
        except Exception:
            # Socket closed or broken: pending requests fail fast.
            self._fail_pending(Cancelled("websocket closed"))

    def _fail_pending(self, exc: BaseException) -> None:
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(exc)
        self._pending.clear()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def check_cancelled(self) -> None:
        if self._cancelled:
            raise Cancelled(f"task cancelled: {self._cancel_reason or 'timeout'}")

    # -- low-level send ---------------------------------------------------

    async def _send(self, obj: dict) -> None:
        payload = json.dumps(obj).encode("utf-8")
        validate_frame_size(payload)
        await self._ws.send(payload)

    def _next_id(self) -> str:
        self._counter += 1
        return str(self._counter)

    async def _request(self, payload: dict) -> dict:
        """Send one request and await its matching ``result`` frame."""
        self.check_cancelled()
        request_id = validate_id(payload.get("id"))
        async with self._slots:
            self.check_cancelled()
            loop = asyncio.get_running_loop()
            fut: asyncio.Future = loop.create_future()
            self._pending[request_id] = fut
            try:
                await self._send(payload)
                return await fut
            finally:
                self._pending.pop(request_id, None)

    # -- requests (harness -> evaluator) ----------------------------------

    async def exec(self, command: str, timeout_sec: Optional[int] = None) -> dict:
        """Run ``bash -c <command>`` in the task container workdir.

        Returns the result dict with ``exit_code``, ``output``,
        ``truncated`` and ``timed_out`` (or ``ok: false`` + ``error``).
        """
        _check_text_field("command", command)
        timeout = DEFAULT_EXEC_TIMEOUT_SEC if timeout_sec is None else int(timeout_sec)
        if self.task is not None:
            timeout = self.task.exec_timeout_for(timeout)
        return await self._request(
            {
                "type": "exec",
                "id": self._next_id(),
                "command": command,
                "timeout_sec": timeout,
            }
        )

    async def read_file(self, path: str) -> dict:
        """Read a file (<=10 MiB) from the task container.

        Returns ``ok``, ``content_b64``, ``size``, ``truncated``.
        """
        _check_text_field("path", path)
        return await self._request(
            {"type": "read_file", "id": self._next_id(), "path": path}
        )

    async def write_file(self, path: str, data: bytes, append: bool = False) -> dict:
        """Write bytes to a file in the task container (<=10 MiB per call).

        Split larger files across calls with ``append=True``.
        """
        _check_text_field("path", path)
        if not isinstance(data, (bytes, bytearray)):
            raise MalformedRequestError("write_file data must be bytes")
        if len(data) > MAX_WRITE_BYTES:
            raise MalformedRequestError(
                f"write_file payload of {len(data)} bytes exceeds the 10 MiB cap; "
                "split it across append calls"
            )
        return await self._request(
            {
                "type": "write_file",
                "id": self._next_id(),
                "path": path,
                "content_b64": base64.b64encode(bytes(data)).decode("ascii"),
                "append": bool(append),
            }
        )

    async def http(
        self,
        method: str,
        url: str,
        headers: Optional[dict] = None,
        body: Optional[bytes] = None,
        timeout_sec: Optional[int] = None,
    ) -> dict:
        """HTTP request from inside the task container to an MCP server URL.

        Returns ``ok``, ``status``, ``headers``, ``body_b64``, ``truncated``.
        """
        _check_text_field("method", method)
        _check_text_field("url", url)
        if body is not None and len(body) > MAX_WRITE_BYTES:
            raise MalformedRequestError("http body exceeds the 10 MiB cap")
        payload: dict[str, Any] = {
            "type": "http",
            "id": self._next_id(),
            "method": method,
            "url": url,
        }
        if headers is not None:
            payload["headers"] = dict(headers)
        if body is not None:
            payload["body_b64"] = base64.b64encode(bytes(body)).decode("ascii")
        if timeout_sec is not None:
            payload["timeout_sec"] = int(timeout_sec)
        return await self._request(payload)

    # -- one-way messages (no reply, take no slot) ------------------------

    async def log(self, text: str) -> None:
        """Append a line to the run log.

        CALLER RULE (zero-task-log): ``text`` must contain only stage names
        and numeric metrics — never instruction text or file contents.
        """
        if self._cancelled and self._done_sent:
            return
        await self._send({"type": "log", "text": str(text)})

    async def usage(
        self,
        model: Optional[str],
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        """Report token usage for one model call (ints in 0..2**53-1)."""
        for name, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("cache_read_tokens", cache_read_tokens),
        ):
            if not isinstance(value, int) or value < 0 or value >= 2**53:
                raise MalformedRequestError(f"{name} must be an int in 0..2**53-1")
        if model is not None and not isinstance(model, str):
            raise MalformedRequestError("usage model must be a string or null")
        await self._send(
            {
                "type": "usage",
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_read_tokens": cache_read_tokens,
            }
        )

    async def done(self, final_message: str) -> None:
        """Finish the task normally; ``final_message`` goes to the grader."""
        self._done_sent = True
        await self._send({"type": "done", "final_message": str(final_message)})

    async def error(self, message: str) -> None:
        """End the task early (deliverables already written are still graded)."""
        self._done_sent = True
        await self._send({"type": "error", "message": str(message)})

    async def close(self) -> None:
        if self._pump_task is not None:
            self._pump_task.cancel()
            try:
                await self._pump_task
            except asyncio.CancelledError:
                pass
            self._pump_task = None
