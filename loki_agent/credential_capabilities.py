"""Async credential capabilities over anonymous Unix socket pairs.

A delegated process receives only its end of a fresh socket pair.  Nested
subagents never inherit that upstream descriptor: their parent serves a new
socket through a restricted relay.  This makes delegation recursive without
requiring nonportable descriptor passing or a pathname-addressed service.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import json
import os
import socket
from enum import StrEnum

from . import host_ipc, mcp_profiles
from .credential_errors import CredentialStorageError
from .lifetimes import discard_reply, finish_cleanup
from .authentications import (
    LOGIN_PROVIDERS,
    MCP_HTTP_CREDENTIAL_KIND,
    CredentialAuthority,
    CredentialBroker,
    CredentialError,
    CredentialLease,
    CredentialRef,
    CredentialUnavailable,
    LoginChangedError,
    validate_destination_url,
    RefreshIndeterminateError,
    RefreshPermanentError,
    RefreshTransientError,
)


CAPABILITY_MAX_MESSAGE_BYTES = 64 * 1024


class CapabilityError(CredentialError):
    pass


class SubscriptionRestartRequired(CapabilityError):
    """Only a new supervisor can use the replacement login.

    Relays preserve this distinction so the terminal can offer to resume
    the conversation. Other callers need only the safe recovery message.
    """


class McpCredentialReason(StrEnum):
    BUSY = "mcp-busy"
    RETRY = "mcp-retry"
    REVOKED = "mcp-revoked"
    SIGN_IN = "mcp-sign-in"


class McpCredentialError(CapabilityError):
    """A broker decision for admission or a lease, not a transport failure."""

    def __init__(self, reason: McpCredentialReason, message: str):
        self.reason = reason
        super().__init__(message)


def _mcp_credential_reason(error: Exception) -> McpCredentialReason | None:
    if isinstance(error, McpCredentialError):
        return error.reason
    if isinstance(error, CredentialStorageError):
        # The owner couldn't check protected state. That is not proof of
        # revocation. A possibly sent refresh is classified by storage first.
        return McpCredentialReason.RETRY
    if isinstance(error, RefreshTransientError):
        return McpCredentialReason.SIGN_IN if error.request_may_have_been_sent else McpCredentialReason.RETRY
    if isinstance(error, RefreshPermanentError):
        return McpCredentialReason.SIGN_IN
    if isinstance(error, CredentialUnavailable):
        return McpCredentialReason.REVOKED
    return None


def _error_from_wire(message: dict) -> CapabilityError:
    text = str(message["error"])
    if message.get("error_code") == "subscription-restart":
        return SubscriptionRestartRequired(text)
    try:
        reason = McpCredentialReason(message.get("error_code"))
    except (TypeError, ValueError):
        return CapabilityError(text)
    return McpCredentialError(reason, text)


def _endpoint_from_fd(
        fd: int | socket.socket | host_ipc.PipeEndpoint,
) -> socket.socket | host_ipc.PipeEndpoint:
    """Take synchronous ownership of an inherited capability descriptor.

    This is deliberately not async. Delegated-process startup races capability
    initialization against owner revocation; ownership must transfer before
    that race can cancel the initialization task, or a task canceled before
    its first instruction could leave the inherited credential FD open.
    """
    if isinstance(fd, host_ipc.PipeEndpoint):
        # Windows pipe endpoint: the handles already are the transport.
        return fd
    if isinstance(fd, socket.socket):
        # A connected socket end, already wrapped.
        fd.setblocking(False)
        return fd
    try:
        os.set_inheritable(fd, False)
        endpoint = socket.socket(fileno=fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    endpoint.setblocking(False)
    return endpoint


async def _streams_from_endpoint(
        endpoint: socket.socket | host_ipc.PipeEndpoint):
    try:
        return await host_ipc.open_streams(
            endpoint,
            limit=CAPABILITY_MAX_MESSAGE_BYTES,
        )
    except BaseException:
        host_ipc.close_end(endpoint)
        raise


def _encode(message: dict) -> bytes:
    data = json.dumps(
        message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(data) + 1 > CAPABILITY_MAX_MESSAGE_BYTES:
        raise CapabilityError("credential capability message is too large")
    return data + b"\n"


def _decode(raw: bytes) -> dict:
    if len(raw) > CAPABILITY_MAX_MESSAGE_BYTES:
        raise CapabilityError("credential capability message is too large")
    try:
        message = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CapabilityError(
            "credential capability emitted invalid JSON") from error
    if not isinstance(message, dict):
        raise CapabilityError(
            "credential capability message must be an object")
    return message


def _safe_error_text(error: Exception) -> str:
    """Return capability diagnostics that cannot contain credential values."""
    if isinstance(error, CapabilityError):
        return str(error)
    if isinstance(error, CredentialUnavailable):
        return str(error)
    if isinstance(error, RefreshPermanentError):
        return "Sign in again. Run 'loki auth --help' for instructions."
    if isinstance(error, RefreshTransientError):
        return "Could not renew your login. Try again later."
    return "credential request failed"


class _CredentialClientInitializer:
    """Own a capability socket until its async transport takes ownership."""

    def __init__(
            self, client_class,
            endpoint: socket.socket | host_ipc.PipeEndpoint):
        self._client_class = client_class
        self._endpoint = endpoint

    async def connect(self):
        endpoint = self._endpoint
        try:
            reader, writer = await _streams_from_endpoint(endpoint)
        finally:
            # open_connection() either transferred ownership to its transport
            # or _streams_from_endpoint() closed the socket on failure.
            self._endpoint = None
        return await self._client_class._from_streams(reader, writer)

    def close_now(self):
        endpoint = self._endpoint
        self._endpoint = None
        if endpoint is not None:
            endpoint.close()


class _CapabilityConnection(abc.ABC):
    """One physical channel lifetime, not shared RPC/authority policy.

    Both peers revoke synchronously and retain one closer through cancellation.
    Reader completion signals logical owner loss; transport retirement must not
    recursively wait from that reader or discard pending native I/O ownership.
    Public socket transports and inherited pipe streams expose the same abort
    seam. Each peer implements the abstract reader loop; this owner schedules
    and retires it. No extra close lock or independent writer lifecycle is necessary.
    """

    def __init__(self, reader, writer, name):
        self._reader = reader
        self._writer = writer
        self._closed = False
        self._close_task = None
        self._reader_task = asyncio.create_task(self._read_messages(), name=name)

    @abc.abstractmethod
    async def _read_messages(self) -> None:
        raise NotImplementedError

    @property
    def closed(self):
        """Logical revocation, independent of pending physical retirement."""
        return self._closed

    def close_now(self):
        self._closed = True
        try:
            if not self._writer.transport.is_closing():
                self._writer.transport.abort()
        finally:
            if (not self._reader_task.done()
                    and self._reader_task is not asyncio.current_task(loop=self._reader_task.get_loop())):
                self._reader_task.cancel()
            if self._close_task is None:
                self._close_task = asyncio.create_task(
                    self._retire(), name=self._reader_task.get_name() + '-close')

    async def _retire(self):
        try:
            try:
                if not self._writer.transport.is_closing():
                    self._writer.transport.abort()
            finally:
                with contextlib.suppress(ConnectionError):
                    await self._writer.wait_closed()
        finally:
            await asyncio.gather(self._reader_task, return_exceptions=True)

    async def close(self):
        failed = True
        try:
            self.close_now()
            failed = False
        finally:
            await finish_cleanup(self._close_task, preserve_failure=failed)

    async def wait_closed(self):
        """Observe broker loss without cancelling its shared reader/closer."""
        await asyncio.shield(self._reader_task)


class CredentialClient(_CapabilityConnection):
    """Multiplex async credential requests over one delegated capability."""

    def __init__(self, reader: asyncio.StreamReader,
                 writer: asyncio.StreamWriter):
        self._write_lock = asyncio.Lock()
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._available: frozenset[CredentialRef] = frozenset()
        self.routing_digest: str | None = None
        self.mcp_profiles: dict[str, mcp_profiles.McpServerProfile] = {}
        super().__init__(reader, writer, 'credential-capability-client')

    @classmethod
    def from_fd(cls, fd: int):
        """Return an initialization awaitable after taking ownership of FD."""
        initializer = cls.take_fd(fd)

        async def connect():
            try:
                return await initializer.connect()
            finally:
                initializer.close_now()

        return connect()

    @classmethod
    def take_fd(cls, fd: int) -> _CredentialClientInitializer:
        """Take FD now so a later task cancellation cannot leak it."""
        return _CredentialClientInitializer(
            cls, _endpoint_from_fd(fd))

    @classmethod
    async def _from_streams(
            cls, reader, writer) -> "CredentialClient":
        client = cls(reader, writer)
        try:
            description = await client._request("describe", {})
            if (not isinstance(description, dict)
                    or description.keys() not in [{"refs", "mcp_profiles"}, {"refs", "mcp_profiles", "routing_digest"}]
                    or not isinstance(description.get("routing_digest"), str | None)
                    or not isinstance(description["refs"], list)
                    or not isinstance(description["mcp_profiles"], list)
                    or len(description["mcp_profiles"]) > mcp_profiles.MAX_PROFILES):
                raise CapabilityError("invalid credential capability description")
            # Only inference/account credentials are available to the existing
            # inventory and to downstream relays. An MCP client learns its ref
            # from the supervisor's route, never from provider configuration.
            client.routing_digest = description.get("routing_digest")
            client._available = frozenset(CredentialRef.decode(value) for value in description["refs"])
            if any(ref.kind == MCP_HTTP_CREDENTIAL_KIND for ref in client._available):
                raise CapabilityError("MCP credentials cannot be offered as provider credentials")
            profiles = [mcp_profiles.profile_from_metadata(value) for value in description["mcp_profiles"]]
            client.mcp_profiles = {profile.server_id: profile for profile in profiles}
            if (len(client.mcp_profiles) != len(profiles)
                    or len({profile.binding_id for profile in profiles}) != len(profiles)):
                raise CapabilityError("duplicate MCP server profiles")
            return client
        except BaseException as error:
            await client.close()
            if isinstance(error, ValueError):
                raise CapabilityError(
                    "credential capability returned an invalid reference"
                ) from error
            raise

    def available(self) -> frozenset[CredentialRef]:
        return self._available

    async def admit_mcp(self, profile: mcp_profiles.McpServerProfile) -> None:
        if self.mcp_profiles.get(profile.server_id) != profile:
            raise CapabilityError("MCP profile is not delegated")
        await self._request("mcp.admit", {"binding_id": profile.binding_id})

    async def unapproved_destinations(self, credential, destinations):
        result = await self._request("approvals.status", {
            "credential": credential.encode(), "destinations": destinations})
        if (not isinstance(result, list)
                or any(not isinstance(value, str) or value not in destinations
                       for value in result)):
            raise CapabilityError("approval response is invalid")
        return result

    async def approve_destinations(self, credential, destinations):
        await self._request("approvals.record", {
            "credential": credential.encode(), "destinations": destinations})

    async def lease(
            self, credential: CredentialRef, destination: str,
            rejected_generation: int | None = None) -> CredentialLease:
        result = await self._request("lease", {
            "credential": credential.encode(),
            "destination": destination,
            "rejected_generation": rejected_generation,
        })
        try:
            lease = CredentialLease.from_wire(result)
        except ValueError as error:
            raise CapabilityError(
                "credential capability returned an invalid lease") from error
        if lease.credential != credential:
            raise CapabilityError(
                "credential capability returned the wrong credential")
        return lease

    async def _request(self, method: str, params: dict):
        if self._closed:
            raise CapabilityError("credential capability is closed")
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            encoded = _encode({
                "id": request_id,
                "method": method,
                "params": params,
            })
            async with self._write_lock:
                if self._closed:
                    raise CapabilityError(
                        "credential capability is closed")
                self._writer.write(encoded)
                await self._writer.drain()
            return await future
        except OSError as error:
            raise CapabilityError(
                "credential capability is closed") from error
        finally:
            self._pending.pop(request_id, None)
            discard_reply(future)

    async def _read_messages(self):
        failure = None
        try:
            while True:
                raw = await self._reader.readline()
                if not raw:
                    failure = CapabilityError(
                        "credential capability closed by its owner")
                    break
                message = _decode(raw)
                request_id = message.get("id")
                if not isinstance(request_id, int):
                    raise CapabilityError(
                        "credential capability response has no integer id")
                future = self._pending.get(request_id)
                if future is None or future.done():
                    # A caller may be cancelled while its request completes.
                    continue
                error = message.get("error")
                if error is not None:
                    future.set_exception(_error_from_wire(message))
                elif "result" in message:
                    future.set_result(message["result"])
                else:
                    future.set_exception(CapabilityError(
                        "credential capability response has no result"))
        except asyncio.CancelledError:
            failure = CapabilityError("credential capability closed")
            raise
        except Exception as error:
            failure = (
                error if isinstance(error, CapabilityError)
                else CapabilityError(
                    f"credential capability failed: {error}"))
        finally:
            failure = failure or CapabilityError(
                "credential capability closed")
            for future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(failure)
            self.close_now()


class CredentialCapabilityServer(_CapabilityConnection):
    """Serve a fixed subset of an authority through one socket endpoint."""

    def __init__(
            self, authority: CredentialAuthority,
            allowed: frozenset[CredentialRef],
            reader: asyncio.StreamReader,
            writer: asyncio.StreamWriter, *,
            destinations=None, manage_approvals=False, profiles=None):
        if not allowed.issubset(authority.available()):
            raise ValueError(
                "delegated credentials exceed the upstream authority")
        self.authority = authority
        self.allowed = allowed
        if any(ref.kind == MCP_HTTP_CREDENTIAL_KIND for ref in allowed):
            raise ValueError("Provider delegation cannot include MCP credentials")
        self._profiles: dict[str, mcp_profiles.McpServerProfile] = {}
        for profile in profiles or []:
            if not isinstance(authority, CredentialBroker):
                raise ValueError("MCP profiles require a root delegation")
            if profile.credential is not None and not authority.has_mcp_http(profile):
                raise ValueError("MCP profile has no root credential")
            if profile.binding_id in self._profiles:
                raise ValueError("MCP bindings must be unique")
            self._profiles[profile.binding_id] = profile
        self._mcp_leases: dict[CredentialRef, asyncio.Task] = {}
        # A relay may narrow URLs as well as references. It never gains access
        # to approval mutation merely because its upstream has that permission.
        self.destinations = (
            frozenset(destinations) if destinations is not None else None)
        self.manage_approvals = manage_approvals
        super().__init__(reader, writer, 'credential-capability-server')

    @classmethod
    async def create(
            cls, authority: CredentialAuthority,
            allowed=None, *, destinations=None, manage_approvals=False, profiles=None
    ) -> tuple["CredentialCapabilityServer", int]:
        permitted = authority.available() if allowed is None else frozenset(allowed)
        if not permitted.issubset(authority.available()):
            raise ValueError(
                "delegated credentials exceed the upstream authority")
        parent_end, child_end = host_ipc.socket_pair()
        writer = None
        try:
            # Acquire the child's transport reference before publishing a
            # server task. Duplication failure must leave no active authority.
            child_end = host_ipc.prepare_child_socket(child_end)
            reader, writer = await host_ipc.open_streams(
                parent_end,
                limit=CAPABILITY_MAX_MESSAGE_BYTES,
            )
            server = cls(
                authority, permitted, reader, writer,
                destinations=destinations, manage_approvals=manage_approvals, profiles=profiles)
            return server, child_end
        except BaseException:
            try:
                host_ipc.close_end(child_end)
            finally:
                if writer is None:
                    host_ipc.close_end(parent_end)
                else:
                    # The transport, not the borrowed socket/endpoint, owns
                    # this side after stream adoption. Join its real closer
                    # even if acquisition is cancelled a second time.
                    writer.transport.abort()

                    async def wait_closed():
                        with contextlib.suppress(ConnectionError):
                            await writer.wait_closed()

                    await finish_cleanup(wait_closed(), preserve_failure=True)
            raise

    def _delegated_mcp_ref(self, params):
        if not self._profiles or not isinstance(params, dict):
            return None
        try:
            ref = CredentialRef.decode(params.get("credential"))
        except ValueError:
            return None
        profile = self._profiles.get(ref.name) if ref.kind == MCP_HTTP_CREDENTIAL_KIND else None
        return ref if profile is not None and profile.credential == ref else None

    async def _read_messages(self):
        try:
            while True:
                raw = await self._reader.readline()
                if not raw:
                    break
                message = _decode(raw)
                # Only a delegated MCP lease can leave the ordered provider
                # lane. Its issuer can wait indefinitely; do not let that
                # block inference. Bound work to one request per binding and
                # let the existing request IDs demultiplex the replies.
                ref = self._delegated_mcp_ref(message.get("params")) if message.get("method") == "lease" else None
                if ref is None:
                    await self._answer(message)
                elif ref in self._mcp_leases:
                    await self._answer(message, mcp_lease=True, failure=McpCredentialError(
                        McpCredentialReason.BUSY, "An MCP lease is already pending for this server",
                    ))
                else:
                    self._mcp_leases[ref] = asyncio.create_task(self._answer_mcp(ref, message))
        except (CapabilityError, ConnectionError, OSError, ValueError):
            pass
        finally:
            try:
                self.close_now()
            finally:
                tasks = list(self._mcp_leases.values())
                for task in tasks:
                    task.cancel()
                if tasks:
                    await finish_cleanup(asyncio.gather(*tasks, return_exceptions=True))

    async def _answer_mcp(self, ref, message):
        try:
            await self._answer(message, mcp_lease=True)
        except Exception:
            self.close_now()
        finally:
            del self._mcp_leases[ref]

    async def _answer(self, message: dict, *, mcp_lease: bool = False, failure: CapabilityError | None = None):
        request_id = message.get("id")
        if not isinstance(request_id, int):
            return
        try:
            if failure is not None:
                raise failure
            result = await self._dispatch(message.get("method"), message.get("params"))
            response = {"id": request_id, "result": result}
        except Exception as error:
            # The authority may wrap a third-party response or future storage
            # backend. Never trust its exception text across the boundary:
            # arbitrary diagnostics can contain a refresh token.
            response = {
                "id": request_id,
                "error": _safe_error_text(error),
            }
            if mcp_lease or message.get("method") == "mcp.admit":
                reason = _mcp_credential_reason(error)
                if reason is not None:
                    response["error_code"] = reason.value
            elif isinstance(error, SubscriptionRestartRequired):
                response["error_code"] = "subscription-restart"
        try:
            encoded = _encode(response)
            if self._closed:
                return
            self._writer.write(encoded)
            await self._writer.drain()
        except (BrokenPipeError, ConnectionError, OSError):
            pass

    async def _dispatch(self, method, params):
        if method == "describe":
            description = {
                "refs": [credential.encode() for credential in sorted(self.allowed)],
                "mcp_profiles": [profile.to_metadata() for profile in self._profiles.values()],
            }
            if isinstance(self.authority, CredentialBroker) and self.authority.routing_digest is not None:
                description["routing_digest"] = self.authority.routing_digest
            return description
        if not isinstance(params, dict):
            raise CapabilityError("unsupported credential capability request")
        if method == "mcp.admit":
            binding_id = params.get("binding_id")
            profile = self._profiles.get(binding_id) if isinstance(binding_id, str) else None
            if profile is None or not isinstance(self.authority, CredentialBroker):
                raise CapabilityError("MCP server is not delegated")
            self.authority.admit_mcp(profile)
            return None
        credential = CredentialRef.decode(params.get("credential"))
        if credential not in self.allowed and (method != "lease" or self._delegated_mcp_ref(params) is None):
            raise CapabilityError(f"credential {credential.encode()!r} is not delegated")
        if method in {"approvals.status", "approvals.record"}:
            if not self.manage_approvals:
                raise CapabilityError("approval requests are not available")
            destinations = params.get("destinations")
            if not isinstance(destinations, list) or not destinations:
                raise CapabilityError("request destinations are required")
            for destination in destinations:
                validate_destination_url(destination)
            if method == "approvals.status":
                return await self.authority.unapproved_destinations(
                    credential, destinations)
            authority = self.authority
            if not isinstance(authority, CredentialBroker):
                raise CapabilityError(
                    "approval changes are not available through this connection")
            # Only the local broker can check this channel's lifetime at the
            # durable commit. A remote approval RPC cannot carry the callback;
            # checking before forwarding would leave an upstream lock-wait race.
            await authority.approve_destinations(
                credential, destinations, before_commit=self._check_live)
            return None
        if method != "lease":
            raise CapabilityError("unsupported credential capability request")
        destination = params.get("destination")
        validate_destination_url(destination)
        if (self.destinations is not None
                and destination not in self.destinations):
            raise CapabilityError("this request destination is not available in this session")
        rejected = params.get("rejected_generation")
        if (rejected is not None
                and (not isinstance(rejected, int)
                     or isinstance(rejected, bool))):
            raise CapabilityError(
                "rejected credential generation must be an integer or null")
        try:
            lease = await self.authority.lease(
                credential, destination=destination, rejected_generation=rejected)
        except RefreshPermanentError as error:
            # This is the last point with both the approved reference and the
            # refresh decision. Neither provider prose nor a caller-supplied
            # credential name is safe to put into a suggested shell command.
            provider = LOGIN_PROVIDERS.get(credential)
            if provider is None:
                raise  # MCP has its own sign-in and revocation rules.
            if isinstance(error, LoginChangedError):
                raise SubscriptionRestartRequired(
                    "Your saved login changed. Restart Loki to use it.") from None
            detail = ("Could not confirm your login renewal." if isinstance(error, RefreshIndeterminateError)
                      else "Could not renew your login.")
            raise SubscriptionRestartRequired(
                f"{detail} Run 'loki auth login {provider}' in your shell, then restart Loki.") from None
        return lease.to_wire()

    def _check_live(self):
        if self._closed:
            raise CapabilityError("approval was cancelled")
