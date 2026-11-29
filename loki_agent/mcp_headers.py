"""MCP HTTP request headers, including mirrors compiled from approved schemas.

These are routing data, not authorization. A schema can select a name only
inside Mcp-Param- and a value only under its own argument path. Normal model
and hook schemas do not receive the wire annotation.
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass

from .mcp_messages import STATELESS_VERSION, McpError


_SUFFIX = re.compile(r"[!#$%&'*+.^_`|~A-Za-z0-9-]{1,64}")
_SAFE_INTEGER = 2**53 - 1
_MAX_MIRROR_BYTES = 8192
_MAX_TOTAL_BYTES = 32 * 1024
SESSION_ID = "MCP-Session-Id"


@dataclass(frozen=True)
class ParameterHeader:
    name: str
    path: list[str]
    kind: str


def parameter_header(suffix, path, kind):
    if (not path or not isinstance(suffix, str) or not _SUFFIX.fullmatch(suffix)
            or kind not in ["string", "integer", "boolean"]):
        raise ValueError("invalid MCP parameter header annotation")
    return ParameterHeader(f"Mcp-Param-{suffix}", list(path), kind)


def _encode_value(value):
    if len(value) > _MAX_MIRROR_BYTES:
        raise McpError("MCP routing header value is too large")
    try:
        raw = value.encode("utf-8")
    except UnicodeEncodeError:
        raise McpError("MCP routing header value is not valid UTF-8") from None
    sentinel = value.startswith("=?base64?") and value.endswith("?=")
    if (sentinel or value != value.strip(" \t") or any(byte != 9 and not 32 <= byte <= 126 for byte in raw)):
        value = "=?base64?" + base64.b64encode(raw).decode("ascii") + "?="
    if len(value) > _MAX_MIRROR_BYTES:
        raise McpError("MCP routing header value is too large")
    return value


def _path_value(arguments, path):
    value = arguments
    for name in path:
        if not isinstance(value, dict) or name not in value:
            return None
        value = value[name]
    return value


def _render(value, kind):
    if kind == "boolean" and type(value) is bool:
        return "true" if value else "false"
    if kind == "integer" and type(value) is int and -_SAFE_INTEGER <= value <= _SAFE_INTEGER:
        return str(value)
    if kind == "string" and isinstance(value, str):
        return _encode_value(value)
    raise McpError("MCP argument cannot be represented in its routing header")


def request_headers(protocol, message, *, parameters=None, initialized=False, session_id=None):
    # Anonymous OAuth discovery and a credentialed connection send the same
    # wire request. Only an initialized legacy connection adds routing state.
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if protocol != STATELESS_VERSION:
        if initialized:
            headers["MCP-Protocol-Version"] = protocol
        if session_id is not None:
            headers[SESSION_ID] = session_id
        return headers
    headers.update({"MCP-Protocol-Version": protocol, "Mcp-Method": message["method"]})
    if message["method"] == "tools/call":
        params = message["params"]
        headers["Mcp-Name"] = _encode_value(params["name"])
        total = 0
        for field in parameters or []:
            value = _path_value(params["arguments"], field.path)
            if value is None:
                continue
            rendered = _render(value, field.kind)
            total += len(field.name) + len(rendered) + 4
            if total > _MAX_TOTAL_BYTES:
                raise McpError("MCP routing headers are too large")
            headers[field.name] = rendered
    return headers
