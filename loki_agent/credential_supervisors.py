"""Root credential ownership and delegation to isolated Loki runtimes.

Every public Loki entrypoint follows the same authority model:

* a supervisor captures environment secrets and owns the root broker;
* each model/tool runtime receives a sanitized environment, an owner-lifetime
  pipe, and one anonymous credential capability; and
* runtimes may relay narrower capabilities to subagents, but can never create
  a root broker or obtain refresh tokens.

The owner pipe and credential socket are intentionally distinct.  Closing the
socket revokes authentication, while closing the owner pipe revokes the
runtime itself even if it is not currently requesting a credential.
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
from dataclasses import dataclass

from . import connections, credential_capabilities, google_subscriptions, host_ipc, mcp_profiles, protocols
from . import diagnostics, runtime_isolation, settings
from .authentications import CredentialBroker, CredentialUnavailable
from .credential_errors import CredentialStorageError
from .credentials import CredentialInventory, CredentialStore
from .lifetimes import finish_cleanup


class CredentialSupervisor:
    """Credential-owning state shared by terminal and ACP supervisors."""

    def __init__(self, credentials: CredentialStore, storage=None):
        self.environment = credentials.sanitized_environment()
        self.broker = CredentialBroker(storage=storage)
        credentials.install_static_credentials(self.broker)
        self.storage = storage
        self._inventory = None
        self._startup_lock = asyncio.Lock()
        self._routes_installed = False
        stored_openai = stored_anthropic = stored_google = None
        if storage is not None:
            # This must happen before a runtime starts.  Even an empty
            # credential directory has to exist when Linux establishes the
            # runtime's cover mount; creating it after that point would expose
            # a later login file in an already-running runtime.
            storage.ensure_directory()
            stored_openai = storage.load_openai_subscription()
            stored_anthropic = storage.load_anthropic_subscription(strict=False)
            if google_subscriptions.OAUTH_CLIENT_ID is not None:
                stored_google = storage.load_google_ai_subscription(strict=False)
        if not any(stored is not None and stored.state == "refreshing"
                   for stored in [stored_openai, stored_anthropic, stored_google]):
            self._finish_startup(stored_openai, stored_anthropic, stored_google)

    @property
    def startup_pending(self) -> bool:
        return self._inventory is None

    @property
    def inventory(self) -> CredentialInventory:
        if self._inventory is None:
            raise RuntimeError("startup credential capture is not complete")
        return self._inventory

    async def prepare_startup(self):
        # A refreshing record has no tokens to snapshot. Settle it once,
        # before any delegation or advertised inventory; do not reload
        # logins into a supervisor that has already started its runtimes.
        # ACP can pump input during this wait. Its first worker and the
        # startup task share the same gate, which cancellation never publishes.
        if self.startup_pending:
            async with self._startup_lock:
                if self.startup_pending:
                    stored_openai = await self.storage.wait_for_openai_refresh()
                    stored_anthropic = await self.storage.wait_for_anthropic_refresh()
                    stored_google = None
                    if google_subscriptions.OAUTH_CLIENT_ID is not None:
                        stored_google = await self.storage.wait_for_google_ai_refresh()
                    self._finish_startup(stored_openai, stored_anthropic, stored_google)

    def _finish_startup(self, stored_openai, stored_anthropic, stored_google):
        if stored_openai is not None and stored_openai.state == "active" and stored_openai.tokens is not None:
            self.broker.install_openai_subscription(stored_openai.tokens, rotate=self.storage.rotate_openai_subscription)
        if (stored_anthropic is not None
                and stored_anthropic.state == "active"
                and stored_anthropic.tokens is not None):
            self.broker.install_anthropic_subscription(
                stored_anthropic.tokens,
                rotate=self.storage.rotate_anthropic_subscription,
            )
        if stored_google is not None and stored_google.state == "active" and stored_google.tokens is not None:
            # A registration change disables the old grant. Other providers
            # still start; only a new Google login can use the new client.
            with contextlib.suppress(CredentialUnavailable):
                self.broker.install_google_ai_subscription(
                    stored_google.tokens, rotate=self.storage.rotate_google_ai_subscription,
                )
        inventory = CredentialInventory(self.environment, self.broker.available())

        # Use the same pure configuration/route derivation as the runtime.
        # Only the captured explicit connection is prior consent; saved logs
        # and catalog selections cannot claim to be launch configuration.
        if connections.explicit_api_base_configured(inventory):
            try:
                config = connections.build_config_from_env(credentials=inventory)
            except (ValueError, protocols.ProtocolError):
                # The runtime reports invalid configuration through its usual
                # UI. It must not create any implicit destination permissions.
                config = None
            if config is not None and config.auth_spec is not None:
                self.broker.allow_startup_destinations(
                    config.auth_spec.credential, config.credential_destinations())
        self._inventory = inventory

    async def _install_routes(self):
        # Only the supervisor's own trusted read grants startup authority.
        # Never grant a derived /models or account route, even when it shares
        # the configured host. Subscription scopes remain broker-defined.
        try:
            configuration = await settings.load_settings(strict=True, on_error=lambda warning: None)
        except settings.SettingsError:
            # The frontend reports invalid settings before admitting work.
            # If repaired between reads, a changed routing digest fails closed.
            configuration = settings.Settings()
        for descriptor in configuration.named_connections.values():
            ref = descriptor.credential_ref
            if ref is not None and ref.kind == "env" and self.inventory.has_ref(ref):
                destinations = [descriptor.chat_url]
                if descriptor.models_url is not None:
                    destinations.append(descriptor.models_url)
                self.broker.allow_startup_destinations(ref, destinations)
        self.broker.routing_digest = configuration.routing_digest()
        self._routes_installed = True

    async def delegate(self, allowed=None, *, manage_approvals=False, profiles=None) -> "RuntimeDelegation":
        await self.prepare_startup()
        async with self._startup_lock:
            if not self._routes_installed:
                await self._install_routes()
        refs = self.inventory.credential_refs() if allowed is None else frozenset(allowed)
        return await RuntimeDelegation.create(
            self.broker, refs, manage_approvals=manage_approvals, profiles=profiles)

    def _mcp_snapshot(self) -> list[mcp_profiles.McpServerProfile]:
        # Terminal startup installs bindings and delegates metadata from the
        # same validated read. Discard the owner-only records before launch.
        if self.storage is None:
            return []
        try:
            approvals = self.storage.load_mcp_profiles()
        except (CredentialStorageError, OSError):
            diagnostics.report("Could not load approved MCP servers. Check 'loki auth mcp list'.", bracketed=True)
            return []
        for stored in approvals:
            profile = stored.profile
            if isinstance(profile, mcp_profiles.McpProfile) and profile.credential is not None:
                grant = stored.grant
                self.broker.install_mcp_http(profile, grant_id=grant.grant_id if grant is not None else None)
        return [stored.profile for stored in approvals]

    async def run_terminal_runtime(
            self, executable: str, arguments: list[str], *, allow_abstract_unix: bool = False) -> int:
        """Run one terminal/headless child while serving its credentials."""
        # The Windows workspace gate runs before any channel is created.
        workspace = runtime_isolation.configured_workspace(arguments)
        import getopt
        from .arguments import parse_cli_args
        try:
            options, _positional = parse_cli_args(arguments)
            interactive = not any(name == "--headless" for name, _value in options)
        except getopt.GetoptError:
            interactive = False  # The runtime reports its CLI error.
        profiles = self._mcp_snapshot() if interactive else []
        delegation = await self.delegate(manage_approvals=interactive, profiles=profiles)
        process = None
        try:
            process = await runtime_isolation.start_runtime(
                executable, arguments, workspace, self.environment,
                delegation, allow_abstract_unix=allow_abstract_unix, credential_directory=(
                    self.storage.directory_handle
                    if self.storage is not None else None))
            delegation.child_spawned()
            return await process.wait()
        finally:
            async def retire():
                try:
                    if process is not None:
                        await process.wait()
                finally:
                    try:
                        await delegation.close()
                    finally:
                        # A failed waiter is not exit. Keep native control
                        # intact on that error path; delegation still retires.
                        if process is not None and process.returncode is not None:
                            runtime_isolation.close_runtime_process(process)

            try:
                # Owner EOF cancels the actual runtime and lets it restore tty
                # state and join jobs. Only the job owner applies signal grace;
                # another supervisor deadline can cut that retirement short.
                delegation.revoke_now()
            finally:
                await finish_cleanup(retire(), preserve_failure=sys.exc_info()[0] is not None)


@dataclass
class RuntimeDelegation:
    """Parent-owned lifetime and credential channels for one runtime."""

    credential_server: credential_capabilities.CredentialCapabilityServer
    owner_child: object | None
    owner_parent: object | None
    credential_child: object | None

    @classmethod
    async def create(cls, authority, allowed=None, *, manage_approvals=False, profiles=None):
        owner_parent, owner_child = host_ipc.owner_channel()
        credential_server = None
        credential_child = None
        try:
            credential_server, credential_child = await (
                credential_capabilities.CredentialCapabilityServer.create(
                    authority, allowed, manage_approvals=manage_approvals, profiles=profiles))
            return cls(
                credential_server,
                owner_child,
                owner_parent,
                credential_child,
            )
        except BaseException:
            async with contextlib.AsyncExitStack() as cleanup:
                if credential_server is not None:
                    cleanup.push_async_callback(credential_server.close)
                for end in [credential_child, owner_child, owner_parent]:
                    if end is not None:
                        cleanup.callback(host_ipc.close_end, end)
            raise

    def child_arguments(self) -> list[str]:
        if self.owner_child is None or self.credential_child is None:
            raise RuntimeError("runtime delegation was already handed off")
        return [
            "--session-owner-fd", str(host_ipc.reference(self.owner_child)),
            "--credential-capability-fd",
            str(host_ipc.reference(self.credential_child)),
        ]

    def child_spawn_kwargs(self, credential_directory=None) -> dict:
        if self.owner_child is None or self.credential_child is None:
            raise RuntimeError("runtime delegation was already handed off")
        inherited = [self.owner_child, self.credential_child]
        if credential_directory is not None:
            # The storage owner keeps this descriptor; only the child's copy
            # is consumed by its early namespace setup, before agent imports.
            inherited.append(credential_directory)
        return host_ipc.spawn_kwargs(inherited)

    def child_spawned(self) -> None:
        """Close the supervisor's copies of the ends the child owns."""
        with contextlib.ExitStack() as cleanup:
            for attribute in ['credential_child', 'owner_child']:
                end = getattr(self, attribute)
                setattr(self, attribute, None)
                if end is not None:
                    cleanup.callback(host_ipc.close_end, end)

    def revoke_now(self) -> None:
        """Synchronously revoke runtime lifetime and credential authority."""
        owner_parent = self.owner_parent
        self.owner_parent = None
        try:
            if owner_parent is not None:
                host_ipc.close_end(owner_parent)
        finally:
            self.credential_server.close_now()

    async def close(self) -> None:
        # Each cleanup action is independently necessary. A transport error
        # must not retain the child-owned descriptor copies or the owner pipe.
        try:
            self.revoke_now()
        finally:
            try:
                self.child_spawned()
            finally:
                await self.credential_server.close()
