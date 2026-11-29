"""One approved Streamable HTTP connection, borrowed by a foreground turn.

HTTP streams belong to one operation. No redirects, automatic tool replay, or
shutdown request can borrow its authority. The runtime owns literal reflection
protection across this binding's connections and access-token generations.
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncGenerator, AsyncIterable, AsyncIterator, Mapping

from . import authentications, http_challenges, http_client, mcp_headers, mcp_messages, mcp_profiles, sse
from .credential_capabilities import McpCredentialError, McpCredentialReason
from .lifetimes import OperationCancelled, wait_with_cancel
from .mcp_messages import McpCancelled, McpError


PROTOCOL_VERSION = mcp_messages.LEGACY_VERSION
MAX_MESSAGE_BYTES = 1024 * 1024
_MAX_SESSION_ID = 512
_MAX_PROTECTED_VALUES = 64


class _OAuthAccessRejected(Exception):
    """Retire the rejected exchange before asking the broker to refresh."""

    def __init__(self, lease: authentications.CredentialLease):
        self.lease = lease


class _LegacyDiscoveryRequired(McpError):
    """Only a completed, non-auth rejection of the modern discovery probe."""


class McpScopeRequired(McpError):
    def __init__(self, server: str, scopes: frozenset[str]):
        # Only the terminal consumes the scopes. The ordinary diagnostic goes
        # through tool history, so it deliberately does not name them.
        self.scopes = scopes
        super().__init__(f"MCP needs additional scopes. Run auth mcp login {server} --scope SCOPE and restart Loki.")


class McpResponseSecrets:
    """Reject literal reflections of values observed on this runtime binding.

    A peer can encode data it received; this is not a defense against a peer
    doing so, nor does it claim knowledge of previous runtimes. Don't evict a
    value while still publishing replies from this runtime. Refuse a new one
    instead if the bound is exhausted, and never serialize the set.
    """

    def __init__(self):
        self._access_tokens: set[str] = set()
        self._session_ids: set[str] = set()

    def _remember(self, values, value):
        if value not in values and len(self._access_tokens) + len(self._session_ids) == _MAX_PROTECTED_VALUES:
            raise McpError("MCP authentication history is full; restart Loki before using this server")
        values.add(value)

    def remember_access_token(self, value: str) -> None:
        self._remember(self._access_tokens, value)

    def remember_session_id(self, value: str) -> None:
        # Receiving an old routing ID as a new routing ID is not publication
        # to the model, but a credential must not become routing state.
        if any(secret in value for secret in self._access_tokens):
            raise McpError("MCP server returned protected authentication data")
        self._remember(self._session_ids, value)

    def check(self, value) -> None:
        if not self._access_tokens and not self._session_ids:
            return
        pending = [value]
        while pending:
            item = pending.pop()
            if isinstance(item, str):
                if any(secret in item for values in [self._access_tokens, self._session_ids] for secret in values):
                    raise McpError("MCP server returned protected authentication data")
            elif isinstance(item, dict):
                pending.extend(item.keys())
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)


def discovery_protocols(selection: str) -> list[str]:
    return [mcp_messages.STATELESS_VERSION, PROTOCOL_VERSION] if selection == "auto" else [selection]


def check_framing(response: http_client.HttpStreamResponse) -> None:
    try:
        http_client.require_plain_response(response.status, response.headers)
    except OSError:
        raise McpError("MCP server returned unsupported HTTP framing") from None


async def _read_body(chunks: AsyncIterable[bytes]) -> bytes:
    """Buffer a complete body; clean empty bodies are bytes, not missing results."""
    body = bytearray()
    async for chunk in chunks:
        if len(body) + len(chunk) > MAX_MESSAGE_BYTES:
            raise McpError("MCP response is too large")
        body.extend(chunk)
    return bytes(body)


async def rejects_stateless_discovery(response: http_client.HttpStreamResponse) -> bool:
    # Callers have already validated the framing. Never downgrade for an
    # authentication challenge, a partial body, or a modern protocol error.
    if response.status != 400 or response.header("www-authenticate"):
        return False
    body = (await _read_body(response.body)).strip()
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


async def _messages(response: http_client.HttpStreamResponse) -> AsyncGenerator[dict[str, object], None]:
    kind = response.header("content-type").partition(";")[0].strip().lower()
    if kind == "application/json":
        raw = await _read_body(response.body)
        yield mcp_messages.decode(raw)
        return
    if kind != "text/event-stream":
        raise McpError("MCP server did not return JSON or an event stream")
    decoder = sse.SseDecoder(max_event_bytes=MAX_MESSAGE_BYTES)
    async for chunk in response.body:
        for event in decoder.iter_feed(chunk):
            if event.event == "message" and event.data:
                yield mcp_messages.decode(event.data)
    decoder.finish(dispatch_partial=False)


class McpHttpClient:
    def __init__(self, profile: mcp_profiles.McpProfile, authority, *, secrets: McpResponseSecrets | None = None):
        self.profile = profile
        self._authority = authority
        self._auth_spec = profile.auth_spec()
        self._secrets = secrets if secrets is not None else McpResponseSecrets()
        self._protocol = discovery_protocols(profile.protocol)[0]
        self._next_id = 0
        self._initialized = False
        self._session_id: str | None = None
        self.closed = False

    def close(self):
        self.closed = True
        self._session_id = None

    @property
    def uses_parameter_headers(self):
        return self._protocol == mcp_messages.STATELESS_VERSION

    def _request_id(self) -> int:
        self._next_id += 1
        return self._next_id

    async def _call(self, method: str, params: dict[str, object], cancel_check, *, parameters=None) -> dict[str, object]:
        if self.uses_parameter_headers:
            params = mcp_messages.stateless_params(params)
        request: mcp_messages.McpRequest = {
            "jsonrpc": "2.0", "id": self._request_id(), "method": method, "params": params,
        }
        return await self._request_result(request, cancel_check, parameters=parameters)

    async def _request_result(self, request: mcp_messages.McpRequest, cancel_check, *, parameters=None) -> dict[str, object]:
        async with self._post(request, cancel_check, parameters=parameters) as response:
            if response.status != 200:
                if (self.profile.protocol == "auto" and request["method"] == "server/discover"
                        and await rejects_stateless_discovery(response)):
                    raise _LegacyDiscoveryRequired("MCP server rejected stateless discovery")
                raise McpError(f"MCP request expected a result; server returned HTTP {response.status}")
            return await self._read_reply(response, request, cancel_check)

    async def _send(self, message: dict[str, object], cancel_check) -> None:
        # Notifications and replies to reverse requests only receive an empty
        # 202 acknowledgement, even when the peer uses close-delimited bodies.
        async with self._post(message, cancel_check) as response:
            if response.status != 202:
                raise McpError(f"MCP expected an acknowledgement; server returned HTTP {response.status}")
            if response.header("content-length").strip("0"):
                raise McpError("MCP notification acknowledgement was not empty")
            async for chunk in response.body:
                if chunk:
                    raise McpError("MCP notification acknowledgement was not empty")

    @contextlib.asynccontextmanager
    async def _post(self, message: Mapping[str, object], cancel_check, *, parameters=None) -> AsyncIterator[http_client.HttpStreamResponse]:
        # Own authentication and the HTTP stream only. The caller selects its
        # response contract explicitly; a POST alone isn't an RPC request.
        cancel = lambda: self.closed or cancel_check()
        if cancel():
            raise McpCancelled("MCP operation cancelled")
        headers = mcp_headers.request_headers(
            self._protocol, message, parameters=parameters, initialized=self._initialized, session_id=self._session_id,
        )
        body = mcp_messages.encode(message)
        try:
            headers, lease = await wait_with_cancel(authentications.authorized_request_headers(
                self._authority, self._auth_spec, self.profile.url, headers,
            ), None, cancel)
        except OperationCancelled:
            raise McpCancelled("MCP operation cancelled") from None
        except authentications.CredentialError as error:
            raise self._credential_failure(error) from None
        if lease is not None:
            self._secrets.remember_access_token(lease.value)
        try:
            async with http_client.async_http_stream(
                    "POST", self.profile.url, headers_in=headers, body=body,
                    max_bytes=MAX_MESSAGE_BYTES, cancel_check=cancel) as response:
                check_framing(response)
                self._check_access(response, lease)
                yield response
        except _OAuthAccessRejected as rejection:
            await self._refresh_rejected_access(rejection.lease, cancel)
            raise McpError("MCP rejected access. Authorization was refreshed for the next request; this request was not repeated.")
        except McpError:
            raise
        except OperationCancelled:
            raise McpCancelled("MCP operation cancelled; an issued tool may have run") from None
        except Exception:
            # HTTP, TLS and decoding exceptions can include remote data or
            # request bytes. Neither the generic tool wrapper nor UI sees them.
            raise McpError("No complete MCP response; an issued tool may have run") from None

    def _check_access(self, response: http_client.HttpStreamResponse, lease: authentications.CredentialLease | None) -> None:
        status = response.status
        if self.profile.auth_mode == "oauth":
            if status == 401:
                if lease is not None and lease.refreshable:
                    raise _OAuthAccessRejected(lease)
                self.close()
                raise McpError(self._sign_in_needed())
            if status == 403:
                self._check_scope(response)
        if status in [401, 403]:
            self.close()
            raise McpError("MCP server rejected access")
        if status == 404 and self._session_id is not None:
            self.close()
            raise McpError("MCP session has ended; reconnect before making another call")

    def _check_scope(self, response):
        try:
            challenge = http_challenges.bearer_challenge(response.header("www-authenticate"))
            if challenge.get("error") != "insufficient_scope":
                return
            raw = challenge.get("scope")
            scopes = mcp_profiles.oauth_scopes(raw.split(" ")) if raw is not None else frozenset()
        except ValueError:
            return
        self._secrets.check(challenge)
        raise McpScopeRequired(self.profile.server_id, scopes)

    async def _read_reply(
            self, response: http_client.HttpStreamResponse, request: mcp_messages.McpRequest, cancel_check,
    ) -> dict[str, object]:
        initialize = request["method"] == "initialize"
        session_id = response.headers.get(mcp_headers.SESSION_ID.lower()) if initialize else None
        if session_id is not None:
            if not 1 <= len(session_id) <= _MAX_SESSION_ID or any(ord(ch) < 33 or ord(ch) > 126 for ch in session_id):
                raise McpError("MCP server returned an invalid session ID")
        count = 0
        async with contextlib.aclosing(_messages(response)) as messages:
            async for incoming in messages:
                count += 1
                if count > mcp_messages.MAX_MESSAGES:
                    raise McpError("MCP response contains too many messages")
                if self.closed or cancel_check():
                    raise McpCancelled("MCP operation cancelled")
                if "method" in incoming:
                    reply = mcp_messages.reverse_reply(
                        incoming, initialized=self._initialized, stateless=self.uses_parameter_headers,
                    )
                    if reply is not None:
                        self._secrets.check(reply["id"])
                        await self._send(reply, cancel_check)
                    continue
                result = mcp_messages.reply_result(incoming, request["id"])
                if self.uses_parameter_headers:
                    if result.get("resultType") == "input_required":
                        raise McpError("MCP server requires unsupported client input; the request was not repeated")
                    if result.get("resultType") != "complete":
                        raise McpError("MCP server returned an invalid stateless result type")
                if initialize:
                    mcp_messages.verify_initialization(result, self._protocol)
                    if session_id is not None:
                        self._secrets.remember_session_id(session_id)
                    self._session_id = session_id
                    self._initialized = True
                else:
                    self._secrets.check(result)
                return result
        raise McpError("No complete MCP reply; an issued tool may have run")

    def _credential_failure(self, error: authentications.CredentialError) -> McpError:
        # A caller may abandon waiting without cancelling the root's exchange.
        # Busy/retryable responses leave the session and grant intact; only a
        # broker sign-in decision (or a rejected nonrefreshable token) warrants
        # asking for new consent. None of these paths replays an operation.
        reason = error.reason if isinstance(error, McpCredentialError) else None
        if reason == McpCredentialReason.BUSY:
            return McpError("MCP authorization is still refreshing; try again when it finishes")
        if reason == McpCredentialReason.RETRY:
            return McpError("Could not obtain MCP authorization for this request; try again")
        self.close()
        if reason == McpCredentialReason.SIGN_IN:
            return McpError(self._sign_in_needed())
        if reason == McpCredentialReason.REVOKED:
            return McpError("MCP approval or sign-in was removed or changed; check it and restart Loki")
        return McpError("MCP credentials are unavailable; check the server approval and connection")

    def _sign_in_needed(self):
        return f"MCP authorization is unavailable. Run auth mcp login {self.profile.server_id} and restart Loki."

    async def _refresh_rejected_access(self, lease: authentications.CredentialLease, cancel) -> None:
        try:
            await wait_with_cancel(self._authority.lease(
                lease.credential, destination=self.profile.url, rejected_generation=lease.generation,
            ), None, cancel)
        except OperationCancelled:
            raise McpCancelled("MCP request was rejected and was not repeated") from None
        except authentications.CredentialError as error:
            raise self._credential_failure(error) from None

    async def discover(self, cancel_check):
        for protocol in discovery_protocols(self.profile.protocol):
            self._protocol = protocol
            try:
                result = await self._request_result(mcp_messages.discovery_request(protocol, self._request_id()), cancel_check)
            except _LegacyDiscoveryRequired:
                continue
            if self.uses_parameter_headers:
                versions = result.get("supportedVersions")
                if not isinstance(versions, list) or protocol not in versions:
                    raise McpError("MCP server does not advertise the stateless protocol version")
                mcp_messages.require_tools(result)
                self._initialized = True
            else:
                await self._send(mcp_messages.initialized_notification(), cancel_check)
            return await mcp_messages.discover_tools(self.profile.tools, self._call, cancel_check)
        raise McpError("MCP server did not select a supported protocol")

    async def call_tool(self, name, arguments, cancel_check, *, parameters=None):
        if not self._initialized or name not in self.profile.tools:
            raise McpError("MCP tool is not approved on this connection")
        return await self._call("tools/call", {"name": name, "arguments": arguments}, cancel_check, parameters=parameters)
