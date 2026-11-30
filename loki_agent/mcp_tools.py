"""Session-owned connections and approved function tools.

Only the terminal can open these connections, from supervisor metadata. The
static registry describes Loki's built-ins; this overlay supplies handlers
bound to specific live clients. A turn borrows the overlay, not an address or
credential lookup that it could retarget. Neither client nor handler is saved.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from dataclasses import dataclass

from . import mcp_clients, mcp_headers, mcp_profiles, mcp_stdio_clients, tool_runtime
from .authentications import CredentialError
from .credential_capabilities import McpCredentialError, McpCredentialReason
from .lifetimes import OperationCancelled, finish_cleanup, wait_with_cancel
from .mcp_messages import McpCancelled, McpError


_MAX_CONNECTED_TOOLS = 64
_MAX_SCHEMA_BYTES = 16384
_MAX_RESULT_CHARS = 16384
_SCHEMA_FIELDS = {
    "object": {"properties", "required", "additionalProperties"},
    "array": {"items", "minItems", "maxItems"},
    "string": {"enum", "minLength", "maxLength"},
    "integer": {"minimum", "maximum"},
    "number": {"minimum", "maximum"},
    "boolean": set(),
    "null": set(),
}


def _text(value, maximum):
    if not isinstance(value, str) or len(value) > maximum:
        raise ValueError("invalid MCP text metadata")
    # JSON may decode escaped lone surrogates which can't enter the transcript
    # or a UTF-8 request to a model provider.
    value.encode("utf-8")


def _schema(value, depth=0, *, mirror_headers=False, argument_path=None):
    # The built-in registry closes object schemas and the runtime validates
    # only particular keywords. Admit a checked subset without rewriting the
    # server's semantics or pretending unknown constraints were validated.
    if depth > 10 or not isinstance(value, dict):
        raise ValueError("unsupported MCP input schema")
    kind = value.get("type")
    if (not isinstance(kind, str) or kind not in _SCHEMA_FIELDS
            or set(value) - (_SCHEMA_FIELDS[kind] | {"type", "description", "default", "x-mcp-header"})):
        raise ValueError("unsupported MCP input schema")
    # These annotations do not constrain an argument. HTTP can consume its
    # routing hint; a peer's default (e.g. Microsoft Learn's default: null on
    # a string property) must never insert a value the caller didn't supply.
    cleaned = {key: item for key, item in value.items() if key not in {"default", "x-mcp-header"}}
    parameters = []
    if mirror_headers and "x-mcp-header" in value:
        parameters.append(mcp_headers.parameter_header(value["x-mcp-header"], argument_path, kind))
    if "description" in value:
        _text(value["description"], 1024)
    if kind == "object":
        props = value.get("properties", {})
        required = value.get("required", [])
        if (not isinstance(props, dict) or len(props) > 64
                or not isinstance(required, list) or len(required) > len(props)
                or not all(isinstance(name, str) and name in props for name in required)
                or len(set(required)) != len(required)
                or type(value.get("additionalProperties", True)) is not bool):
            raise ValueError("unsupported MCP object schema")
        if "properties" in value:
            cleaned["properties"] = {}
        for name, subschema in props.items():
            _text(name, 128)
            path = [*argument_path, name] if argument_path is not None else None
            child, mirrors = _schema(subschema, depth + 1, mirror_headers=mirror_headers, argument_path=path)
            cleaned["properties"][name] = child
            parameters.extend(mirrors)
    if kind == "array":
        # Array members are not statically reachable by property keys.
        cleaned["items"], mirrors = _schema(value.get("items"), depth + 1, mirror_headers=mirror_headers)
        parameters.extend(mirrors)
    if "enum" in value:
        options = value["enum"]
        if not isinstance(options, list) or not 1 <= len(options) <= 64:
            raise ValueError("unsupported MCP enum")
        for option in options:
            _text(option, 256)
        if len(set(options)) != len(options):
            raise ValueError("unsupported MCP enum")
    for field_name in ["minItems", "maxItems", "minLength", "maxLength"]:
        if field_name in value and (type(value[field_name]) is not int or not 0 <= value[field_name] <= 65536):
            raise ValueError("unsupported MCP size constraint")
    for field_name in ["minimum", "maximum"]:
        if field_name in value:
            limit = value[field_name]
            if type(limit) not in [int, float] or not -1e18 <= limit <= 1e18 or not math.isfinite(limit):
                raise ValueError("unsupported MCP numeric constraint")
    return cleaned, parameters


def _declaration(profile, name, definition, *, mirror_headers):
    description = definition.get("description", "")
    _text(description, 1024)
    raw_schema = definition.get("inputSchema")
    try:
        if len(json.dumps(raw_schema).encode("ascii")) > _MAX_SCHEMA_BYTES:
            raise ValueError("unsupported MCP tool input schema")
    except RecursionError:
        raise ValueError("unsupported MCP tool input schema") from None
    schema, parameters = _schema(raw_schema, mirror_headers=mirror_headers, argument_path=[] if mirror_headers else None)
    if schema["type"] != "object" or len({item.name.lower() for item in parameters}) != len(parameters):
        raise ValueError("unsupported MCP tool input schema or duplicate parameter headers")
    # Aliases must fit all providers and must not be reused when an approval
    # is replaced. Wire tool names are sent unchanged, not recovered from aliases.
    digest = hashlib.sha256(f"{profile.binding_id}\0{name}".encode("ascii")).hexdigest()[:16]
    label = f"{profile.server_id}__{name}".replace(".", "_")[:42]
    alias = f"mcp__{label}_{digest}"
    declaration = {"type": "function", "function": {
        "name": alias, "description": description, "parameters": schema, "strict": False,
    }}
    return declaration, parameters


def _project_result(response):
    is_error = response.get("isError", False)
    content = response.get("content")
    if type(is_error) is not bool or not isinstance(content, list):
        raise McpError("MCP server returned an invalid tool result")
    text = []
    non_text = False
    truncated = False
    remaining = _MAX_RESULT_CHARS
    for block in content:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            raise McpError("MCP server returned an invalid content block")
        if block["type"] != "text":
            non_text = True
            continue
        value = block.get("text")
        if not isinstance(value, str):
            raise McpError("MCP server returned an invalid text result")
        # Truncation is presentation only; validate every block, including
        # those that won't contribute text to the bounded result.
        if truncated:
            continue
        if text:
            remaining -= 1  # one newline between blocks
        if len(value) > remaining:
            if remaining > 0:
                text.append(value[:remaining])
            text.append("[MCP result truncated.]")
            truncated = True
            continue
        text.append(value)
        remaining -= len(value)
    if non_text:
        text.append("[Non-text MCP content omitted.]")
    output = "\n".join(text) or "MCP tool returned no text."
    return tool_runtime.tool_result(not is_error, output.encode("utf-8", "replace").decode("utf-8"))


@dataclass
class _Connection:
    client: mcp_clients.McpHttpClient | mcp_stdio_clients.McpStdioClient
    entries: dict | None = None

    def ready_entries(self) -> dict | None:
        return None if self.client.closed else self.entries


class McpConnections:
    def __init__(self, profiles, authority, owner_active, *, create_exec=None, report_scopes=None, report_cleanup_failure=None):
        self._profiles = dict(profiles)
        self._authority = authority
        self._owner_active = owner_active
        self._create_exec = create_exec
        self._report_scopes = report_scopes
        self._report_cleanup_failure = report_cleanup_failure
        self._connections: dict[str, _Connection] = {}
        # A transcript replacement or reconnect doesn't revoke a peer's
        # memory. Keep bounded reflection protection at runtime scope.
        self._http_secrets: dict[str, mcp_clients.McpResponseSecrets] = {}
        # Synchronous transcript replacement and owner revocation must close
        # admission immediately, while teardown still has a process to join.
        self._retiring: set[mcp_stdio_clients.McpStdioClient] = set()

    def status(self):
        lines = []
        for name in sorted(self._profiles):
            selected = self._connections.get(name)
            entries = selected.ready_entries() if selected is not None else None
            lines.append(f"{name}: " + (", ".join(sorted(entries)) if entries is not None else "not connected"))
        return lines

    def tool_entries(self):
        ready = {}
        for connection in self._connections.values():
            entries = connection.ready_entries()
            if entries is not None:
                ready.update(entries)
        return ready

    def _retire(self, client):
        client.close()
        if isinstance(client, mcp_stdio_clients.McpStdioClient):
            self._retiring.add(client)

    def disconnect(self, name):
        connection = self._connections.pop(name, None)
        if connection is None:
            return any(client.profile.server_id == name for client in self._retiring)
        self._retire(connection.client)
        return True

    def disconnect_all(self):
        for connection in self._connections.values():
            self._retire(connection.client)
        self._connections.clear()

    async def settle(self):
        # The foreground command or session close joins the retired owners;
        # even repeated cancellation can't abandon their native handles.
        retiring = self._retiring.copy()
        if not retiring:
            return
        try:
            results = await finish_cleanup(asyncio.gather(*(client.aclose() for client in retiring), return_exceptions=True))
        finally:
            # Failed Windows stops keep native authority for an explicit
            # retry. POSIX guardian loss, in contrast, leaves no handle to retry.
            self._retiring.difference_update(client for client in retiring if client.retired)
        if any(isinstance(result, BaseException) for result in results):
            raise McpError("Could not finish closing a local MCP server")

    async def connect(self, name, cancel_check):
        profile = self._profiles.get(name)
        if profile is None:
            raise McpError("MCP server is not approved in this runtime")
        prior = self._connections.get(name)
        if prior is not None:
            if not prior.client.closed:
                if prior.entries is None:
                    raise McpError("MCP server is already connecting")
                return len(prior.entries)
            self.disconnect(name)
        await self.settle()
        if not self._owner_active() or cancel_check():
            raise McpCancelled("MCP connection cancelled")
        if isinstance(profile, mcp_profiles.McpStdioProfile):
            if self._create_exec is None:
                raise McpError("Local MCP servers require an interactive terminal runtime")
            client = mcp_stdio_clients.McpStdioClient(
                profile, self._create_exec, report_cleanup_failure=self._report_cleanup_failure,
            )
        else:
            protected = self._http_secrets.setdefault(profile.binding_id, mcp_clients.McpResponseSecrets())
            client = mcp_clients.McpHttpClient(profile, self._authority, secrets=protected)
        # The tentative owner is visible to shutdown, but not to sampling.
        connection = _Connection(client)
        self._connections[name] = connection
        cancel = lambda: client.closed or not self._owner_active() or cancel_check()
        try:
            # The cached description selects what to ask the broker to admit;
            # it is never permission to dial or start a new child by itself.
            try:
                await wait_with_cancel(self._authority.admit_mcp(profile), None, cancel)
            except OperationCancelled:
                raise McpCancelled("MCP connection cancelled") from None
            except CredentialError as error:
                if isinstance(error, McpCredentialError):
                    if error.reason == McpCredentialReason.REVOKED:
                        raise McpError("MCP server approval was removed or changed; restart Loki") from None
                    if error.reason == McpCredentialReason.RETRY:
                        raise McpError("Could not read MCP server approval; try again") from None
                raise McpError("MCP server approval is unavailable") from None
            definitions = await client.discover(cancel)
            if client.closed or cancel():
                raise McpCancelled("MCP connection cancelled")
            entries = {}
            for tool_name, definition in sorted(definitions.items()):
                try:
                    declaration, parameters = _declaration(profile, tool_name, definition, mirror_headers=client.uses_parameter_headers)
                except ValueError:
                    continue
                alias = declaration["function"]["name"]
                if alias in entries:
                    raise McpError("MCP tool names conflict")
                entries[alias] = self._entry(client, tool_name, declaration, parameters)
            if not entries:
                raise McpError("MCP server has no approved tools with supported input schemas")
            published = self.tool_entries()
            if published.keys() & entries.keys() or len(published) + len(entries) > _MAX_CONNECTED_TOOLS:
                raise McpError("Too many connected MCP tools or conflicting names")
            connection.entries = entries
            return len(entries)
        except mcp_clients.McpScopeRequired as error:
            self._show_scopes(profile.server_id, error)
            raise
        finally:
            if connection.entries is None:
                self._retire(client)
                if self._connections.get(name) is connection:
                    del self._connections[name]
                await self.settle()

    def _show_scopes(self, server_id, error):
        # The terminal gets validated scope names directly, not via a tool
        # result, hook payload or event that might be saved or sent to a model.
        if self._report_scopes is not None and error.scopes:
            self._report_scopes(server_id, error.scopes)

    def _entry(self, client, wire_name, declaration, parameters):
        async def call(arguments, *, extra_context):
            cancel_check = (extra_context or {}).get("cancel_check")
            try:
                response = await client.call_tool(
                    wire_name, arguments, lambda: not self._owner_active() or (cancel_check is not None and cancel_check()),
                    parameters=parameters,
                )
                return _project_result(response)
            except McpError as error:
                if isinstance(error, mcp_clients.McpScopeRequired):
                    self._show_scopes(client.profile.server_id, error)
                return tool_runtime.tool_result(False, str(error))

        return {
            "definition": declaration, "tool_kind": "function", "schema": declaration["function"]["parameters"],
            "async_handler": call, "explore": False, "plan": False, "repair_builtin": False,
        }
