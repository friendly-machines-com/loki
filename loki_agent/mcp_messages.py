"""Shared MCP JSON-RPC limits and tools-only policy for HTTP and stdio.

The transports own framing, credentials and cancellation. This module keeps
RPC envelopes, reverse-request policy and catalog bounds identical without
turning a child pipe into an HTTP session or sharing tool execution authority.
"""

from __future__ import annotations

import json
from typing import Literal, TypedDict

from . import __version__


LEGACY_VERSION = "2025-11-25"
# The Microsoft Learn MCP endpoint implements the June initialized HTTP
# binding. It uses the same tool-only framing; stdio and auto keep November.
INITIALIZED_HTTP_VERSIONS = [LEGACY_VERSION, "2025-06-18"]
STATELESS_VERSION = "2026-07-28"
MAX_REQUEST_BYTES = 128 * 1024
MAX_MESSAGES = 128
_MAX_TOOL_PAGES = 16
_MAX_WIRE_TOOLS = 256


class McpError(Exception):
    """A diagnostic assembled locally, safe to publish as a tool result."""


class McpCancelled(McpError):
    pass


def _client_info():
    return {"name": "loki", "version": __version__}


def initialization_params(protocol: str = LEGACY_VERSION) -> dict[str, object]:
    return {"protocolVersion": protocol, "capabilities": {}, "clientInfo": _client_info()}


def initialized_notification() -> dict[str, object]:
    return {"jsonrpc": "2.0", "method": "notifications/initialized"}


class McpRequest(TypedDict):
    """Wire envelope of a client request that must receive a matching result."""

    jsonrpc: Literal["2.0"]
    id: int
    method: str
    params: dict[str, object]


def discovery_request(protocol: str, request_id: int) -> McpRequest:
    # Both the authenticated connection and the owner's unauthenticated OAuth
    # probe must identify the same discovery request for a selected revision.
    if protocol == STATELESS_VERSION:
        method, params = "server/discover", stateless_params({})
    else:
        method, params = "initialize", initialization_params(protocol)
    return {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}


def stateless_params(params: dict[str, object]) -> dict[str, object]:
    return dict(params, _meta={
        "io.modelcontextprotocol/protocolVersion": STATELESS_VERSION,
        "io.modelcontextprotocol/clientInfo": _client_info(),
        "io.modelcontextprotocol/clientCapabilities": {},
    })


def require_tools(result):
    capabilities = result.get("capabilities")
    if not isinstance(capabilities, dict) or not isinstance(capabilities.get("tools"), dict):
        raise McpError("MCP server does not advertise tools")


def verify_initialization(result, protocol=LEGACY_VERSION):
    if result.get("protocolVersion") != protocol:
        raise McpError(f"MCP server does not support protocol {protocol}")
    info = result.get("serverInfo")
    if not isinstance(info, dict) or not all(isinstance(info.get(key), str) for key in ["name", "version"]):
        raise McpError("MCP server returned invalid implementation information")
    require_tools(result)


def encode(message, max_bytes=MAX_REQUEST_BYTES):
    try:
        raw = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        raise McpError("MCP request cannot be encoded as JSON") from None
    if len(raw) > max_bytes:
        raise McpError("MCP request is too large")
    return raw


def decode_json(raw):
    def pairs(fields):
        value = {}
        for key, item in fields:
            if key in value:
                raise ValueError("duplicate JSON key")
            value[key] = item
        return value

    def reject_constant(_value):
        raise ValueError("invalid JSON number")

    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise McpError("MCP server returned invalid JSON") from None


def decode(raw: bytes | str) -> dict[str, object]:
    value = decode_json(raw)
    if not isinstance(value, dict) or value.get("jsonrpc") != "2.0":
        raise McpError("MCP server returned an invalid JSON-RPC message")
    return value


def reply_result(message: dict[str, object], request_id: int) -> dict[str, object]:
    if type(message.get("id")) is not int or message["id"] != request_id:
        raise McpError("MCP reply does not match the request")
    result = message.get("result")
    if "error" in message or not isinstance(result, dict):
        raise McpError("MCP server rejected the request or returned an invalid result")
    return result


def reverse_reply(message: dict[str, object], *, initialized: bool, stateless: bool = False) -> dict[str, object] | None:
    method = message.get("method")
    if not isinstance(method, str) or not method or "result" in message or "error" in message:
        raise McpError("MCP server sent an invalid request")
    if "id" not in message:
        # Notifications do not trigger work or change the approved catalog.
        return None
    if stateless:
        raise McpError("Stateless MCP server sent a reverse request")
    request_id = message["id"]
    if (not initialized or type(request_id) not in [int, str]
            or (isinstance(request_id, str) and len(request_id) > 128)):
        raise McpError("MCP server sent an unsupported request")
    reply: dict[str, object] = {"jsonrpc": "2.0", "id": request_id}
    if method == "ping":
        reply["result"] = {}
    else:
        reply["error"] = {"code": -32601, "message": "Method not supported"}
    return reply


async def discover_tools(approved_names, call, cancel_check):
    tools = {}
    cursor = None
    seen_cursors = set()
    count = 0
    for _ in range(_MAX_TOOL_PAGES):
        page = await call("tools/list", {"cursor": cursor} if cursor is not None else {}, cancel_check)
        definitions = page.get("tools")
        if not isinstance(definitions, list):
            raise McpError("MCP server returned an invalid tool catalog")
        count += len(definitions)
        if count > _MAX_WIRE_TOOLS:
            raise McpError("MCP server returned too many tools")
        for definition in definitions:
            name = definition.get("name") if isinstance(definition, dict) else None
            if isinstance(name, str) and name in approved_names:
                if name in tools:
                    raise McpError("MCP server repeated an approved tool name")
                tools[name] = definition
        cursor = page.get("nextCursor")
        if cursor is None:
            return tools
        if not isinstance(cursor, str) or not 1 <= len(cursor) <= 2048 or cursor in seen_cursors:
            raise McpError("MCP server returned an invalid catalog cursor")
        seen_cursors.add(cursor)
    raise McpError("MCP server returned too many catalog pages")
