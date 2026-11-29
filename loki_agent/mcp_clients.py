"""One approved, initialized Streamable HTTP connection.

Model request/recovery code can replay inference; it cannot own remote tool
operations. The foreground conversation owns this client and the cancel check
for each operation. HTTP streams never outlive that operation. Close revokes
local admission without dialing, leasing, or waiting for the remote peer.
"""

from __future__ import annotations

import contextlib

from . import authentications, http_client, mcp_authorizations, mcp_headers, mcp_messages, mcp_profiles, sse
from .mcp_messages import McpCancelled, McpError


PROTOCOL_VERSION = mcp_messages.LEGACY_VERSION
MAX_MESSAGE_BYTES = 1024 * 1024
_MAX_SESSION_ID = 512
_SESSION_HEADER = "MCP-Session-Id"


class _OAuthAccessRejected(Exception):
    """Leave the rejected HTTP exchange before asking the broker to refresh."""


class _LegacyDiscoveryRequired(McpError):
    """Only a completed, non-auth rejection of the modern discovery probe."""


def _insufficient_scope(response):
    try:
        challenge = mcp_authorizations.bearer_challenge(response.header("www-authenticate"))
    except mcp_authorizations.OAuthLoginError:
        return False
    return challenge.get("error") == "insufficient_scope"


def _check_framing(response):
    length = response.header("content-length")
    transfer = response.header("transfer-encoding").lower()
    encoding = response.header("content-encoding").lower()
    if (transfer not in ["", "chunked"] or (length and transfer)
            or (length and not (length.isascii() and length.isdecimal()))
            or encoding not in ["", "identity"]):
        raise McpError("MCP server returned unsupported HTTP framing")


async def _read_body(response):
    body = bytearray()
    async for chunk in response.body:
        body.extend(chunk)
        if len(body) > MAX_MESSAGE_BYTES:
            raise McpError("MCP response is too large")
    return bytes(body)


async def _legacy_fallback(response):
    # Do not downgrade for an authentication challenge, a partial response,
    # or a recognized modern JSON-RPC error. There is no legacy SSE probe.
    if response.header("www-authenticate"):
        return False
    _check_framing(response)
    body = (await _read_body(response)).strip()
    if not body:
        return True
    kind = response.header("content-type").partition(";")[0].strip().lower()
    if kind == "text/event-stream":
        return False
    if kind != "application/json" and not body.startswith(b"{"):
        return True
    try:
        reply = mcp_messages.decode_json(body)
    except McpError:
        return False
    if not isinstance(reply, dict):
        return False
    error = reply.get("error")
    if reply.get("jsonrpc") == "2.0":
        code = error.get("code") if isinstance(error, dict) else None
        return type(code) is int and code == -32600 and "result" not in reply
    return error not in ["invalid_token", "invalid_request", "insufficient_scope", "invalid_client"]


async def _messages(response):
    kind = response.header("content-type").partition(";")[0].strip().lower()
    if kind == "application/json":
        yield mcp_messages.decode(await _read_body(response))
        return
    if kind != "text/event-stream":
        raise McpError("MCP server did not return JSON or an event stream")
    decoder = sse.SseDecoder(max_event_bytes=MAX_MESSAGE_BYTES)
    async for chunk in response.body:
        for event in decoder.feed(chunk):
            if event.event == "message" and event.data:
                yield mcp_messages.decode(event.data)
    for event in decoder.finish(dispatch_partial=False):
        if event.event == "message" and event.data:
            yield mcp_messages.decode(event.data)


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
        self._protocol = profile.protocol if profile.protocol in mcp_messages.INITIALIZED_HTTP_VERSIONS else mcp_messages.STATELESS_VERSION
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

    @property
    def uses_parameter_headers(self):
        return self._protocol == mcp_messages.STATELESS_VERSION

    async def _call(self, method, params, cancel_check, *, parameters=None):
        self._next_id += 1
        if self.uses_parameter_headers:
            params = mcp_messages.stateless_params(params)
        return await self._post({
            "jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params,
        }, cancel_check, parameters=parameters)

    async def _post(self, message, cancel_check, *, parameters=None):
        cancel = lambda: self.closed or cancel_check()
        if cancel():
            raise McpCancelled("MCP operation cancelled")
        headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
        stateless = self.uses_parameter_headers
        if stateless:
            headers.update(mcp_headers.request_headers(message, parameters))
        else:
            if self._initialized:
                headers["MCP-Protocol-Version"] = self._protocol
            if self._session_id is not None:
                headers[_SESSION_HEADER] = self._session_id
        body = mcp_messages.encode(message)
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
        probe = stateless and self.profile.protocol == "auto" and message.get("method") == "server/discover"
        try:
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
                if probe and response.status == 400 and await _legacy_fallback(response):
                    raise _LegacyDiscoveryRequired("MCP server rejected stateless discovery")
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
                        if count > mcp_messages.MAX_MESSAGES:
                            raise McpError("MCP response contains too many messages")
                        if cancel():
                            raise McpCancelled("MCP operation cancelled")
                        if "method" in incoming:
                            reply = mcp_messages.reverse_reply(incoming, initialized=self._initialized, stateless=stateless)
                            if reply is not None:
                                _reject_auth_echo(reply["id"], protected)
                                await self._post(reply, cancel)
                            continue
                        result = mcp_messages.reply_result(incoming, message["id"])
                        if stateless:
                            if result.get("resultType") == "input_required":
                                raise McpError("MCP server requires unsupported client input; the request was not repeated")
                            if result.get("resultType") != "complete":
                                raise McpError("MCP server returned an invalid stateless result type")
                        if initialize:
                            # A legacy session ID is private routing state, not
                            # a credential or anything a stateless peer can set.
                            mcp_messages.verify_initialization(result, self._protocol)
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

    async def discover(self, cancel_check):
        if self.uses_parameter_headers:
            try:
                result = await self._call("server/discover", {}, cancel_check)
            except _LegacyDiscoveryRequired:
                # Negotiation happens only at discovery. Never reinterpret or
                # retry a tool call under a different wire contract.
                self._protocol = PROTOCOL_VERSION
            else:
                versions = result.get("supportedVersions")
                if not isinstance(versions, list) or mcp_messages.STATELESS_VERSION not in versions:
                    raise McpError("MCP server does not advertise the stateless protocol version")
                mcp_messages.require_tools(result)
                self._initialized = True
        if not self.uses_parameter_headers:
            await self._call("initialize", mcp_messages.initialization_params(self._protocol), cancel_check)
            await self._post(mcp_messages.initialized_notification(), cancel_check)
        return await mcp_messages.discover_tools(self.profile.tools, self._call, cancel_check)

    async def call_tool(self, name, arguments, cancel_check, *, parameters=None):
        if not self._initialized or name not in self.profile.tools:
            raise McpError("MCP tool is not approved on this connection")
        return await self._call("tools/call", {"name": name, "arguments": arguments}, cancel_check, parameters=parameters)
