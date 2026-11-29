"""One approved, initialized Streamable HTTP connection.

Model request/recovery code can replay inference; it cannot own remote tool
operations. The foreground conversation owns this client and the cancel check
for each operation. HTTP streams never outlive that operation. Close revokes
local admission without dialing, leasing, or waiting for the remote peer.
"""

from __future__ import annotations

import contextlib
import json

from . import __version__, authentications, http_client, mcp_authorizations, mcp_profiles, sse


PROTOCOL_VERSION = "2025-11-25"
MAX_MESSAGE_BYTES = 1024 * 1024
_MAX_REQUEST_BYTES = 128 * 1024
_MAX_MESSAGES = 128
_MAX_TOOL_PAGES = 16
_MAX_WIRE_TOOLS = 256
_MAX_SESSION_ID = 512
_SESSION_HEADER = "MCP-Session-Id"


class McpError(Exception):
    """A diagnostic assembled locally, safe to publish as a tool result."""


class McpCancelled(McpError):
    pass


class _OAuthAccessRejected(Exception):
    """Leave the rejected HTTP exchange before asking the broker to refresh."""


def initialization_params():
    # The owner-side unauthenticated OAuth probe and ordinary handshake use
    # the same protocol declaration; neither needs to send a tool operation.
    return {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
            "clientInfo": {"name": "loki", "version": __version__}}


def _insufficient_scope(response):
    try:
        challenge = mcp_authorizations.bearer_challenge(response.header("www-authenticate"))
    except mcp_authorizations.OAuthLoginError:
        return False
    return challenge.get("error") == "insufficient_scope"


def _decode(raw):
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
        value = json.loads(raw, object_pairs_hook=pairs, parse_constant=reject_constant)
    except (ValueError, RecursionError):
        raise McpError("MCP server returned invalid JSON") from None
    if not isinstance(value, dict) or value.get("jsonrpc") != "2.0":
        raise McpError("MCP server returned an invalid JSON-RPC message")
    return value


def _check_framing(response):
    length = response.header("content-length")
    transfer = response.header("transfer-encoding").lower()
    encoding = response.header("content-encoding").lower()
    if (transfer not in ["", "chunked"] or (length and transfer)
            or (length and not (length.isascii() and length.isdecimal()))
            or encoding not in ["", "identity"]):
        raise McpError("MCP server returned unsupported HTTP framing")


async def _messages(response):
    kind = response.header("content-type").partition(";")[0].strip().lower()
    if kind == "application/json":
        body = bytearray()
        async for chunk in response.body:
            body.extend(chunk)
            if len(body) > MAX_MESSAGE_BYTES:
                raise McpError("MCP response is too large")
        try:
            raw = body.decode("utf-8")
        except UnicodeDecodeError:
            raise McpError("MCP response is not UTF-8") from None
        yield _decode(raw)
        return
    if kind != "text/event-stream":
        raise McpError("MCP server did not return JSON or an event stream")
    decoder = sse.SseDecoder(max_event_bytes=MAX_MESSAGE_BYTES)
    async for chunk in response.body:
        for event in decoder.feed(chunk):
            if event.event == "message" and event.data:
                yield _decode(event.data)
    for event in decoder.finish(dispatch_partial=False):
        if event.event == "message" and event.data:
            yield _decode(event.data)


def _reject_auth_echo(value, protected):
    # An MCP peer knows what it received. Block literal reflections before
    # discovery, arguments derived from cursors, or results cross the tool/log
    # boundary. This isn't protection against a peer encoding that data.
    if not protected:
        return
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if any(secret in item for secret in protected):
                raise McpError("MCP server returned protected authentication data")
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)


class McpHttpClient:
    def __init__(self, profile: mcp_profiles.McpProfile, authority):
        self.profile = profile
        self._authority = authority
        self._auth_spec = profile.auth_spec()
        self._next_id = 0
        self._initialized = False
        self._session_id = None
        self.closed = False

    def close(self):
        # A DELETE or CancelledNotification is another authenticated HTTP
        # operation. Don't obtain fresh authority or delay local abandonment
        # to send one. A disconnected peer may still have executed a call.
        self.closed = True
        self._session_id = None

    async def _call(self, method, params, cancel_check):
        self._next_id += 1
        return await self._post({
            "jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params,
        }, cancel_check)

    async def _post(self, message, cancel_check):
        cancel = lambda: self.closed or cancel_check()
        if cancel():
            raise McpCancelled("MCP operation cancelled")
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        if self._initialized:
            headers["MCP-Protocol-Version"] = PROTOCOL_VERSION
        if self._session_id is not None:
            headers[_SESSION_HEADER] = self._session_id
        try:
            acquire = authentications.authorized_request_headers(self._authority, self._auth_spec, self.profile.url, headers)
            if self.profile.auth_mode == "oauth":
                # An expired access token can require an issuer request. Stop
                # waiting on cancellation; the root owns any refresh already
                # begun and will settle its durable attempt independently.
                headers, lease = await http_client._wait_with_cancel(acquire, None, cancel)
            else:
                headers, lease = await acquire
        except http_client.HttpRequestCancelled:
            raise McpCancelled("MCP operation cancelled") from None
        except authentications.CredentialError:
            self.close()
            if self.profile.auth_mode == "oauth":
                raise McpError(self._sign_in_needed()) from None
            raise McpError("MCP credentials are unavailable; check the server approval") from None
        if cancel():
            raise McpCancelled("MCP operation cancelled")
        protected = {value for value in [self._session_id, lease.value if lease is not None else None] if value}
        wants_reply = "method" in message and "id" in message
        initialize = message.get("method") == "initialize"
        try:
            body = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
            if len(body) > _MAX_REQUEST_BYTES:
                raise McpError("MCP request is too large")
            # No redirects, retries, method substitution, or alternate URL.
            async with http_client.async_http_stream(
                    "POST", self.profile.url, headers_in=headers, body=body,
                    max_bytes=MAX_MESSAGE_BYTES, cancel_check=cancel) as response:
                if self.profile.auth_mode == "oauth":
                    if response.status == 401:
                        if lease.refreshable:
                            raise _OAuthAccessRejected()
                        self.close()
                        raise McpError(self._sign_in_needed())
                    if response.status == 403 and _insufficient_scope(response):
                        # Keep the connection for operations that do have
                        # permission. Scopes are changed only by the owner.
                        raise McpError(f"MCP needs additional scopes. Run auth mcp login {self.profile.server_id} --scope SCOPE and restart Loki.")
                if response.status in [401, 403]:
                    self.close()
                    raise McpError("MCP server rejected access")
                if response.status == 404 and self._session_id is not None:
                    self.close()
                    raise McpError("MCP session has ended; reconnect before making another call")
                if not wants_reply and response.status == 202:
                    _check_framing(response)
                    if response.header("content-length").strip("0"):
                        raise McpError("MCP notification acknowledgement was not empty")
                    if response.header("transfer-encoding"):
                        async for chunk in response.body:
                            if chunk:
                                raise McpError("MCP notification acknowledgement was not empty")
                    return None
                if response.status != 200 or not wants_reply:
                    raise McpError(f"MCP server returned HTTP {response.status}")
                _check_framing(response)
                session_id = response.headers.get(_SESSION_HEADER.lower()) if initialize else None
                if session_id is not None and (
                        not 1 <= len(session_id) <= _MAX_SESSION_ID
                        or any(ord(ch) < 33 or ord(ch) > 126 for ch in session_id)):
                    raise McpError("MCP server returned an invalid session ID")
                _reject_auth_echo(session_id, protected)
                count = 0
                async with contextlib.aclosing(_messages(response)) as messages:
                    async for incoming in messages:
                        count += 1
                        if count > _MAX_MESSAGES:
                            raise McpError("MCP response contains too many messages")
                        if cancel():
                            raise McpCancelled("MCP operation cancelled")
                        if "method" in incoming:
                            await self._handle_server_message(incoming, protected, cancel)
                            continue
                        if type(incoming.get("id")) is not int or incoming["id"] != message["id"]:
                            raise McpError("MCP reply does not match the request")
                        if "error" in incoming or not isinstance(incoming.get("result"), dict):
                            raise McpError("MCP server rejected the request or returned an invalid result")
                        result = incoming["result"]
                        if initialize:
                            # Set routing state only after validating the negotiated
                            # reply. It is private to this connection, never a grant.
                            if result.get("protocolVersion") != PROTOCOL_VERSION:
                                raise McpError(f"MCP server does not support protocol {PROTOCOL_VERSION}")
                            capabilities = result.get("capabilities")
                            if not isinstance(capabilities, dict) or not isinstance(capabilities.get("tools"), dict):
                                raise McpError("MCP server does not advertise tools")
                            self._session_id = session_id
                            self._initialized = True
                        else:
                            _reject_auth_echo(result, protected)
                        return result
        except _OAuthAccessRejected:
            await self._refresh_rejected_access(lease, cancel)
        except McpError:
            raise
        except http_client.HttpRequestCancelled:
            raise McpCancelled("MCP operation cancelled; an issued tool may have run") from None
        except Exception:
            # HTTP, TLS and decoding exceptions can include remote data or
            # request bytes. Neither the general tool wrapper nor UI sees them.
            raise McpError("No complete MCP response; an issued tool may have run") from None
        raise McpError("No complete MCP reply; an issued tool may have run")

    def _sign_in_needed(self):
        return f"MCP authorization is unavailable. Run auth mcp login {self.profile.server_id} and restart Loki."

    async def _refresh_rejected_access(self, lease, cancel):
        try:
            if cancel():
                raise http_client.HttpRequestCancelled()
            await http_client._wait_with_cancel(self._authority.lease(
                lease.credential, destination=self.profile.url, rejected_generation=lease.generation,
            ), None, cancel)
        except http_client.HttpRequestCancelled:
            raise McpCancelled("MCP request was rejected and was not repeated") from None
        except authentications.CredentialError:
            self.close()
            raise McpError(self._sign_in_needed()) from None
        # A rejected request is still an operation boundary. The caller must
        # choose a later request, whether initialize or tools/call; never send
        # the original RPC a second time after refreshing credentials.
        raise McpError("MCP rejected access. Authorization was refreshed for the next request; this request was not repeated.")

    async def _handle_server_message(self, message, protected, cancel_check):
        method = message["method"]
        if not isinstance(method, str) or not method or "result" in message or "error" in message:
            raise McpError("MCP server sent an invalid request")
        if "id" not in message:
            # Progress, logging and list-changed notifications do not trigger
            # work, change the approved catalog, or become instructions.
            return
        request_id = message["id"]
        if (not self._initialized or type(request_id) not in [int, str]
                or (isinstance(request_id, str) and len(request_id) > 128)):
            raise McpError("MCP server sent an unsupported request")
        _reject_auth_echo(request_id, protected)
        reply = {"jsonrpc": "2.0", "id": request_id}
        if method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not supported"}
        await self._post(reply, cancel_check)

    async def discover(self, cancel_check):
        await self._call("initialize", initialization_params(), cancel_check)
        await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, cancel_check)
        tools = {}
        cursor = None
        seen_cursors = set()
        count = 0
        for _ in range(_MAX_TOOL_PAGES):
            page = await self._call("tools/list", {"cursor": cursor} if cursor is not None else {}, cancel_check)
            definitions = page.get("tools")
            if not isinstance(definitions, list):
                raise McpError("MCP server returned an invalid tool catalog")
            count += len(definitions)
            if count > _MAX_WIRE_TOOLS:
                raise McpError("MCP server returned too many tools")
            for definition in definitions:
                name = definition.get("name") if isinstance(definition, dict) else None
                if mcp_profiles.valid_tool_name(name) and name in self.profile.tools:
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

    async def call_tool(self, name, arguments, cancel_check):
        if not self._initialized or name not in self.profile.tools:
            raise McpError("MCP tool is not approved on this connection")
        return await self._call("tools/call", {"name": name, "arguments": arguments}, cancel_check)
