# Copyright 2026 HASAN ASGAP
# Licensed under the Apache License, Version 2.0 (the "License").
"""mcp_router.py — Streamable HTTP MCP client with lazy catalog discovery.

Task MCP servers use Streamable HTTP: JSON-RPC POSTs (``initialize``,
``notifications/initialized``, ``tools/list``, ``tools/call``) with
``Accept: application/json, text/event-stream``; reuse the returned
``Mcp-Session-Id`` header and pass the ``MCP-Protocol-Version`` from
``initialize`` on later requests; handle JSON or SSE replies.

Lazy catalog (BUILD-PLAN): a task's tool catalog can hold hundreds of tools
(~500 KB). If the catalog has <=128 tools it is exposed directly; otherwise
only two compact tools are exposed to the model:
``mcp_find(query)`` (keyword search over the in-memory index) and
``mcp_call(server, tool, args)``. This saves millions of input tokens.
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

MCP_PROTOCOL_VERSION = "2025-03-26"
DIRECT_CATALOG_LIMIT = 128
FIND_TOP_K = 10


@dataclass
class MCPTool:
    server: str
    name: str
    description: str = ""
    input_schema: dict = field(default_factory=dict)

    def search_text(self) -> str:
        return f"{self.name} {self.description}".lower()


@dataclass
class MCPServerState:
    name: str
    url: str
    session_id: Optional[str] = None
    protocol_version: str = MCP_PROTOCOL_VERSION
    tools: list[MCPTool] = field(default_factory=list)
    initialized: bool = False


def parse_sse_body(body: bytes) -> list[dict]:
    """Parse a text/event-stream body into JSON-RPC message dicts."""
    text = body.decode("utf-8", errors="replace")
    messages: list[dict] = []
    data_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].strip())
        elif line.strip() == "" and data_lines:
            payload = "\n".join(data_lines)
            data_lines = []
            if payload == "[DONE]":
                continue
            try:
                messages.append(json.loads(payload))
            except ValueError:
                continue
    if data_lines:
        try:
            messages.append(json.loads("\n".join(data_lines)))
        except ValueError:
            pass
    return messages


def parse_mcp_response(body: bytes, content_type: str = "") -> dict:
    """Accept either a JSON body or an SSE body; return the JSON-RPC result."""
    if "text/event-stream" in content_type:
        messages = parse_sse_body(body)
        for msg in messages:
            if "result" in msg:
                return msg["result"]
            if "error" in msg:
                return {"_error": msg["error"]}
        raise ValueError("SSE response contained no result")
    try:
        payload = json.loads(body.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"MCP response is not valid JSON: {exc}") from exc
    if "result" in payload:
        return payload["result"]
    if "error" in payload:
        return {"_error": payload["error"]}
    return payload


class MCPRouter:
    """Lazy MCP router speaking JSON-RPC over the taskbridge ``http`` call."""

    def __init__(self, bridge: Any, servers: list[dict]) -> None:
        self._bridge = bridge
        self.servers: dict[str, MCPServerState] = {}
        for srv in servers or []:
            name = str(srv.get("name") or "")
            url = str(srv.get("url") or "")
            if name and url:
                self.servers[name] = MCPServerState(name=name, url=url)
        self._index: list[MCPTool] = []
        self._catalog_loaded = False

    # -- JSON-RPC transport -------------------------------------------------

    async def _rpc(self, server: MCPServerState, method: str, params: dict) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if server.session_id:
            headers["Mcp-Session-Id"] = server.session_id
        if server.initialized:
            headers["MCP-Protocol-Version"] = server.protocol_version
        body = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode("utf-8")
        result = await self._bridge.http("POST", server.url, headers=headers, body=body)
        if not result.get("ok"):
            raise RuntimeError(f"MCP http failed: {result.get('error', 'unknown')}")
        raw = base64.b64decode(result.get("body_b64") or "")
        resp_headers = {k.lower(): v for k, v in (result.get("headers") or {}).items()}
        if "mcp-session-id" in resp_headers:
            server.session_id = str(resp_headers["mcp-session-id"])
        return parse_mcp_response(raw, resp_headers.get("content-type", ""))

    async def _notify(self, server: MCPServerState, method: str) -> None:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if server.session_id:
            headers["Mcp-Session-Id"] = server.session_id
        body = json.dumps({"jsonrpc": "2.0", "method": method}).encode("utf-8")
        await self._bridge.http("POST", server.url, headers=headers, body=body)

    async def initialize(self, server_name: str) -> MCPServerState:
        server = self.servers[server_name]
        if server.initialized:
            return server
        result = await self._rpc(
            server,
            "initialize",
            {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "ple-harness", "version": "0.1.0"},
            },
        )
        if isinstance(result, dict) and result.get("protocolVersion"):
            server.protocol_version = str(result["protocolVersion"])
        await self._notify(server, "notifications/initialized")
        server.initialized = True
        return server

    async def list_tools(self, server_name: str) -> list[MCPTool]:
        server = await self.initialize(server_name)
        if server.tools:
            return server.tools
        tools: list[MCPTool] = []
        cursor: Optional[str] = None
        while True:
            params: dict[str, Any] = {}
            if cursor:
                params["cursor"] = cursor
            result = await self._rpc(server, "tools/list", params)
            if "_error" in result:
                raise RuntimeError(f"tools/list failed: {result['_error']}")
            for item in result.get("tools", []):
                tools.append(
                    MCPTool(
                        server=server_name,
                        name=str(item.get("name", "")),
                        description=str(item.get("description", "")),
                        input_schema=item.get("inputSchema") or {},
                    )
                )
            cursor = result.get("nextCursor")
            if not cursor:
                break
        server.tools = tools
        return tools

    async def load_catalog(self) -> list[MCPTool]:
        """Build the lazy in-memory index across all servers (once)."""
        if self._catalog_loaded:
            return self._index
        index: list[MCPTool] = []
        for name in self.servers:
            try:
                index.extend(await self.list_tools(name))
            except Exception:
                # One dead server must not kill the whole task.
                continue
        self._index = index
        self._catalog_loaded = True
        return index

    # -- model-facing tools ---------------------------------------------------

    def catalog_size(self) -> int:
        return len(self._index)

    def use_direct_catalog(self) -> bool:
        return self.catalog_size() <= DIRECT_CATALOG_LIMIT

    def find(self, query: str, top_k: int = FIND_TOP_K) -> list[MCPTool]:
        """Keyword search over the lazy index (name + description)."""
        tokens = [t for t in re.split(r"\W+", query.lower()) if len(t) > 1]
        scored: list[tuple[int, MCPTool]] = []
        for tool in self._index:
            hay = tool.search_text()
            score = 0
            for tok in tokens:
                if tok in tool.name.lower():
                    score += 3
                elif tok in hay:
                    score += 1
            if score > 0:
                scored.append((score, tool))
        scored.sort(key=lambda item: (-item[0], item[1].name))
        return [tool for _, tool in scored[:top_k]]

    async def call(self, server_name: str, tool_name: str, args: dict) -> dict:
        """Call one MCP tool via JSON-RPC ``tools/call``."""
        server = await self.initialize(server_name)
        result = await self._rpc(
            server,
            "tools/call",
            {"name": tool_name, "arguments": args or {}},
        )
        if "_error" in result:
            raise RuntimeError(f"tools/call failed: {result['_error']}")
        return result

    def tool_schemas_for_model(self) -> list[dict]:
        """OpenAI tool schemas to expose: full catalog when small, else
        only the two lazy tools (mcp_find / mcp_call)."""
        if self.use_direct_catalog():
            schemas = []
            for tool in self._index:
                schemas.append(
                    {
                        "type": "function",
                        "function": {
                            "name": f"mcp_{tool.server}_{tool.name}",
                            "description": tool.description[:500],
                            "parameters": tool.input_schema or {"type": "object", "properties": {}},
                        },
                    }
                )
            return schemas
        return [
            {
                "type": "function",
                "function": {
                    "name": "mcp_find",
                    "description": "Search the MCP tool catalog by keywords. Returns matching tools with server, name and description.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "mcp_call",
                    "description": "Call one MCP tool by server + tool name with JSON arguments.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server": {"type": "string"},
                            "tool": {"type": "string"},
                            "args": {"type": "object"},
                        },
                        "required": ["server", "tool"],
                    },
                },
            },
        ]
