import asyncio
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from loki_agent import authentication_commands, authentications, connections
from loki_agent import credential_capabilities, credential_storages, credential_supervisors
from loki_agent import formats, http_client, loki, mcp_clients, mcp_profiles, mcp_tools
from loki_agent import runtime_isolation, savefiles, sessions, terminal_frontend, tool_runtime
from loki_agent.credentials import CredentialInventory, CredentialStore


URL = "https://docs.example.invalid/mcp"
TOKEN = "mcp-private-test-value"
SESSION_ID = "session-private-test-value"
PROFILE_ID = "0123456789abcdef0123456789abcdef"


def profile(*, auth="bearer", header=None, binding=PROFILE_ID, tools=None):
    return mcp_profiles.McpProfile(
        "docs", binding, URL, auth, header, frozenset(tools if tools is not None else ["search"]),
    )


def definition(name="search"):
    return {"name": name, "description": "Search the docs", "inputSchema": {
        "type": "object", "properties": {"query": {"type": "string"}},
        "required": ["query"], "additionalProperties": False,
    }}


def rpc_response(message, result):
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def response(body=b"", *, status=200, media="application/json", headers=None, length=None):
    if isinstance(body, dict):
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    fields = {"Content-Length": str(len(body) if length is None else length), "Content-Type": media}
    fields.update(headers or {})
    return (f"HTTP/1.1 {status} Test\r\n" + "".join(f"{key}: {value}\r\n" for key, value in fields.items()) + "\r\n").encode("ascii") + body


class _FragmentedReader(asyncio.StreamReader):
    async def read(self, n=-1):
        return await super().read(min(n, 17) if n >= 0 else n)


class WirePeer:
    """Exercise the production HTTP encoder, framing and cleanup without DNS."""

    def __init__(self, handle=None):
        self.handle = handle or self.standard
        self.requests = []
        self.dials = []
        self.closed = 0

    async def connect(self, host, port, **kwargs):
        self.dials.append({"host": host, "port": port, **kwargs})
        reader = _FragmentedReader()
        peer = self

        class Writer:
            def write(self, data):
                raw_headers, _, body = data.partition(b"\r\n\r\n")
                lines = raw_headers.decode("iso-8859-1").split("\r\n")
                headers = {}
                for line in lines[1:]:
                    key, _, value = line.partition(": ")
                    headers[key.lower()] = value
                message = json.loads(body)
                peer.requests.append({"request": lines[0], "headers": headers, "message": message})
                packet = peer.handle(message)
                if packet is not None:
                    reader.feed_data(packet)
                    reader.feed_eof()

            async def drain(self):
                pass

            def close(self):
                peer.closed += 1
                reader.feed_eof()

            async def wait_closed(self):
                pass

        return reader, Writer()

    def methods(self):
        return [request["message"].get("method") for request in self.requests]

    @staticmethod
    def standard(message):
        method = message.get("method")
        if method == "initialize":
            return response(rpc_response(message, {
                "protocolVersion": mcp_clients.PROTOCOL_VERSION, "capabilities": {"tools": {}},
                "serverInfo": {"name": "fixture", "version": "1"},
            }), headers={"Mcp-Session-Id": SESSION_ID})
        if method == "notifications/initialized" or method is None:
            return response(status=202)
        if method == "tools/list":
            return response(rpc_response(message, {"tools": [definition()]}))
        if method == "tools/call":
            return response(rpc_response(message, {"content": [{"type": "text", "text": "Doc found."}]}))
        raise AssertionError(method)


class McpAuthorityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.storage = credential_storages.JsonCredentialStorage(temporary.name)
        self.addCleanup(self.storage.close)

    async def test_approval_is_owner_only_and_cannot_be_rebound(self):
        approved = profile()
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, TOKEN))
        supervisor = credential_supervisors.CredentialSupervisor(
            CredentialStore({"LOKI_API_KEY": "provider-key"}), self.storage)
        supervisor.broker.install_mcp_http(approved)
        fallback = await supervisor.delegate()
        self.addAsyncCleanup(fallback.close)
        endpoint, fallback.credential_child = fallback.credential_child, None
        fallback_client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(fallback_client.close)
        self.assertEqual(fallback_client.mcp_profiles, {})
        with self.assertRaises(credential_capabilities.CapabilityError):
            await fallback_client.lease(approved.credential, URL)

        terminal = await supervisor.delegate(manage_approvals=True, profiles=self.storage.load_mcp_profiles())
        self.addAsyncCleanup(terminal.close)
        endpoint, terminal.credential_child = terminal.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(client.close)
        provider = authentications.CredentialRef.environment("LOKI_API_KEY")
        self.assertEqual(client.available(), {provider})
        self.assertEqual(client.mcp_profiles, {"docs": approved})
        self.assertNotIn(TOKEN, repr(client.mcp_profiles))
        inventory = CredentialInventory({"LOKI_API_BASE": "https://api.example.invalid/v1",
                                         "LOKI_PROVIDER": "openai_chat",
                                         "LOKI_CREDENTIAL_REF": approved.credential.encode()}, client.available())
        with self.assertRaisesRegex(ValueError, "unavailable credential"):
            connections.build_config_from_env(credentials=inventory)
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.approve_destinations(approved.credential, [URL])
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(provider, URL)
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(approved.credential, URL + "/other")
        self.assertEqual((await client.lease(approved.credential, URL)).value, TOKEN)

        # Even when a provider credential is valid for this URL, it cannot
        # stand in for a separate, typed MCP approval.
        await client.approve_destinations(provider, [URL])
        self.assertEqual((await client.lease(provider, URL)).value, "provider-key")
        with self.assertRaises(ValueError):
            mcp_profiles.profile_from_metadata(dict(approved.to_metadata(), credential_ref=provider.encode()))

        def redirected(message):
            if message.get("method") == "tools/call":
                return response(status=307, headers={"Location": "https://other.example.invalid/mcp"})
            return WirePeer.standard(message)

        peer = WirePeer(redirected)
        transport = mcp_clients.McpHttpClient(approved, client)
        patched = mcp_clients.McpHttpClient(replace(approved, url=URL + "/other"), client)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await transport.discover(lambda: False)
            with self.assertRaisesRegex(mcp_clients.McpError, "HTTP 307"):
                await transport.call_tool("search", {"query": "test"}, lambda: False)
            sent = len(peer.requests)
            self.assertEqual(peer.methods().count("tools/call"), 1)
            self.assertEqual({dial["host"] for dial in peer.dials}, {"docs.example.invalid"})
            self.assertTrue(all(request["headers"]["authorization"] == f"Bearer {TOKEN}" for request in peer.requests))
            with self.assertRaises(mcp_clients.McpError):
                await patched.discover(lambda: False)
            await self.storage.remove_mcp_profile("docs")
            await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(profile(binding="f" * 32), "new-token"))
            with self.assertRaises(mcp_clients.McpError):
                await transport.call_tool("search", {"query": "test"}, lambda: False)
            self.assertEqual(len(peer.requests), sent)
            self.assertEqual(len(peer.dials), sent)
        with self.assertRaisesRegex(credential_capabilities.CapabilityError, "removed or changed"):
            await client.lease(approved.credential, URL)

    async def test_only_interactive_terminal_launch_delegates_profiles(self):
        approved = profile()
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, TOKEN))
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        received = []

        async def adopt(_image, _args, _workspace, _environment, delegation, **_kwargs):
            endpoint, delegation.credential_child = delegation.credential_child, None
            client = await credential_capabilities.CredentialClient.from_fd(endpoint)
            try:
                received.append(client.mcp_profiles)
            finally:
                await client.close()
            return mock.Mock(wait=mock.AsyncMock(return_value=0), returncode=0)

        # Run the actual launch policy and broker IPC, substituting only the
        # native process start so the fixture can observe the child's endpoint.
        with mock.patch.object(runtime_isolation, "configured_workspace", return_value="."), \
                mock.patch.object(runtime_isolation, "start_runtime", new=adopt), \
                mock.patch.object(runtime_isolation, "close_runtime_process"):
            await supervisor.run_terminal_runtime("selected-launcher", [])
            await supervisor.run_terminal_runtime("selected-launcher", ["--headless"])
        self.assertEqual(received, [{"docs": approved}, {}])

    async def test_deferred_provider_inventory_never_contains_mcp_bindings(self):
        approved = profile()
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, TOKEN))
        captured = CredentialStore({"LOKI_API_KEY": "provider-fixture", "LOKI_API_BASE": URL,
                                    "LOKI_PROVIDER": "openai_chat", "LOKI_CREDENTIAL_REF": approved.credential.encode()})
        with mock.patch.object(self.storage, "load_anthropic_subscription", return_value=mock.Mock(state="refreshing")), \
                mock.patch.object(self.storage, "wait_for_anthropic_refresh", new=mock.AsyncMock(return_value=None)):
            root = credential_supervisors.CredentialSupervisor(captured, self.storage)
            root.broker.install_mcp_http(approved)
            self.assertTrue(root.startup_pending)
            delegation = await root.delegate(profiles=[approved])
        self.addAsyncCleanup(delegation.close)
        self.assertEqual(root.inventory.credential_refs(), {authentications.CredentialRef.environment("LOKI_API_KEY")})
        descriptor, delegation.credential_child = delegation.credential_child, None
        authority = await credential_capabilities.CredentialClient.from_fd(descriptor)
        self.addAsyncCleanup(authority.close)
        self.assertEqual(authority.mcp_profiles, {approved.server_id: approved})
        self.assertEqual((await authority.lease(approved.credential, URL)).value, TOKEN)

    async def test_removed_uncredentialed_approvals_cannot_initiate_connections(self):
        remote = profile(auth="none")
        local = mcp_profiles.McpStdioProfile("local", "f" * 32, [sys.executable], os.getcwd(), frozenset(["check"]))
        for approved in [remote, local]:
            await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, None))
        root = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        delegation = await root.delegate(profiles=self.storage.load_mcp_profiles())
        self.addAsyncCleanup(delegation.close)
        descriptor, delegation.credential_child = delegation.credential_child, None
        authority = await credential_capabilities.CredentialClient.from_fd(descriptor)
        self.addAsyncCleanup(authority.close)
        launch = mock.AsyncMock()
        owner = mcp_tools.McpConnections(authority.mcp_profiles, authority, lambda: True, create_exec=launch)
        peer = WirePeer()
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await owner.connect(remote.server_id, lambda: False)
            owner.disconnect(remote.server_id)
            attempts = len(peer.dials)
            for approved in [remote, local]:
                self.assertTrue(await self.storage.remove_mcp_profile(approved.server_id))
                with self.assertRaisesRegex(mcp_clients.McpError, "approval was removed"):
                    await owner.connect(approved.server_id, lambda: False)
            self.assertEqual(len(peer.dials), attempts)
        launch.assert_not_awaited()

    async def test_unreadable_storage_denies_admission_and_leasing_without_revocation(self):
        approved = profile()
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, TOKEN))
        root = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        root.broker.install_mcp_http(approved)
        delegation = await root.delegate(profiles=[approved])
        self.addAsyncCleanup(delegation.close)
        endpoint, delegation.credential_child = delegation.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(client.close)
        owner = mcp_tools.McpConnections(client.mcp_profiles, client, lambda: True)
        peer = WirePeer()
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            with mock.patch.object(self.storage, "load_mcp_profile", side_effect=OSError):
                with self.assertRaisesRegex(mcp_clients.McpError, "try again"):
                    await owner.connect(approved.server_id, lambda: False)
                self.assertEqual(peer.dials, [])
            await owner.connect(approved.server_id, lambda: False)
            entry = next(iter(owner.tool_entries().values()))
            with mock.patch.object(self.storage, "load_mcp_profile", side_effect=credential_storages.CredentialStorageError):
                failure = await entry["async_handler"]({"query": "fixture"}, extra_context={})
                self.assertFalse(failure["ok"])
                self.assertIn("try again", failure["content"])
                self.assertNotIn("tools/call", peer.methods())
                self.assertTrue(owner.tool_entries())
            self.assertTrue((await entry["async_handler"]({"query": "retry"}, extra_context={}))["ok"])
            self.assertEqual(peer.methods().count("tools/call"), 1)

    async def test_auth_commands_require_consent_and_keep_value_private(self):
        arguments = ["mcp", "add", "docs", "--url", URL, "--auth", "header", "--header-name", "X-Api-Key", "--tool", "search"]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), \
                mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                mock.patch("builtins.input", side_effect=["no", "yes"]), \
                mock.patch.object(authentication_commands.getpass, "getpass", return_value=TOKEN) as masked:
            self.assertEqual(await authentication_commands.run(arguments, storage=self.storage), 1)
            self.assertIsNone(self.storage.load_mcp_profile("docs"))
            masked.assert_not_called()
            self.assertEqual(await authentication_commands.run(arguments, storage=self.storage), 0)
            self.assertEqual(await authentication_commands.run(["mcp", "list"], storage=self.storage), 0)
        masked.assert_called_once()
        self.assertIn(URL, output.getvalue())
        self.assertNotIn(TOKEN, output.getvalue())
        stored = self.storage.load_mcp_profile("docs")
        self.assertEqual(stored.profile.header_name, "X-Api-Key")
        self.assertEqual(stored.secret, TOKEN)
        self.assertNotIn(TOKEN, repr(stored))

    async def test_provider_updates_preserve_mcp_profile(self):
        approved = profile(auth="none")
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, None))
        openai = await self.storage.store_openai_login(authentications.OpenAITokenSet("access-a", "refresh-a"))
        anthropic = await self.storage.store_anthropic_login(authentications.AnthropicTokenSet(
            "access-b", "refresh-b", authentications.ANTHROPIC_OAUTH_CLIENT_ID, authentications.ANTHROPIC_OAUTH_SCOPES,
        ))
        self.assertEqual(self.storage.load_mcp_profiles(), [approved])
        await self.storage.rotate_openai_subscription(
            openai.tokens, refresh=mock.AsyncMock(return_value=authentications.RefreshResult("access-c")),
        )
        await self.storage.rotate_anthropic_subscription(
            anthropic.tokens, refresh=mock.AsyncMock(return_value=authentications.AnthropicRefreshResult("access-d")),
        )
        self.assertEqual(self.storage.load_mcp_profiles(), [approved])
        self.assertTrue(await self.storage.remove_openai_subscription())
        self.assertTrue(await self.storage.remove_anthropic_subscription())
        self.assertEqual(self.storage.load_mcp_profiles(), [approved])

    def test_profile_does_not_accept_ambiguous_routes_or_reserved_headers(self):
        values = profile().to_metadata()
        for url in ["http://docs.example.invalid/mcp", URL + "?token=key", URL + "#fragment",
                    "https://user@docs.example.invalid/mcp", "https://[::1]/mcp", "https://[v1.test]/mcp", URL + "\x00"]:
            with self.subTest(url=url), self.assertRaises(ValueError):
                mcp_profiles.McpProfile.from_metadata(dict(values, url=url))
        for name in ["HOST", "Content-Length", "AuthoriZation", "Mcp-Session-Id", "Cookie", "bad\nheader"]:
            with self.subTest(header=name), self.assertRaises(ValueError):
                profile(auth="header", header=name)
        with self.assertRaises(ValueError):
            profile(tools=["*"])


class McpHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_credentialed_http_request_preserves_the_approved_path(self):
        approved = replace(profile(), url=URL + ";")
        authority = mock.AsyncMock()
        authority.lease.return_value = authentications.CredentialLease(approved.credential, TOKEN)
        peer = WirePeer()
        client = mcp_clients.McpHttpClient(approved, authority)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await client.discover(lambda: False)
        self.assertTrue(peer.requests)
        for sent in peer.requests:
            self.assertEqual(sent["request"], "POST /mcp; HTTP/1.1")
        for lease in authority.lease.await_args_list:
            self.assertEqual(lease.kwargs["destination"], approved.url)

    async def test_explicit_june_pin_supports_default_annotation_without_inserting_values(self):
        # Actual Microsoft Learn discovery returned this revision and schema.
        june = "2025-06-18"
        approved = replace(profile(auth="none"), protocol=june)
        tool = {"name": "search", "inputSchema": {"type": "object", "properties": {
            "query": {"type": "string", "default": None},
        }}}

        def handle(message):
            if message["method"] == "initialize":
                return response(rpc_response(message, {
                    "protocolVersion": june, "capabilities": {"tools": {}}, "serverInfo": {"name": "fixture", "version": "1"},
                }), headers={"Mcp-Session-Id": SESSION_ID})
            if message["method"] == "tools/list":
                return response(rpc_response(message, {"tools": [tool]}))
            return WirePeer.standard(message)

        peer = WirePeer(handle)
        owner = mcp_tools.McpConnections({"docs": approved}, mock.AsyncMock(), lambda: True)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await owner.connect("docs", lambda: False)
            entry = next(iter(owner.tool_entries().values()))
            self.assertNotIn("default", entry["schema"]["properties"]["query"])
            result = await entry["async_handler"]({}, extra_context={})
            self.assertTrue(result["ok"])
        self.assertEqual(peer.methods(), ["initialize", "notifications/initialized", "tools/list", "tools/call"])
        self.assertEqual(peer.requests[0]["message"]["params"]["protocolVersion"], june)
        self.assertEqual(peer.requests[-1]["message"]["params"]["arguments"], {})
        for request in peer.requests[1:]:
            self.assertEqual(request["headers"]["mcp-protocol-version"], june)
            self.assertEqual(request["headers"]["mcp-session-id"], SESSION_ID)
        peer = WirePeer(handle)
        pinned_november = mcp_clients.McpHttpClient(profile(auth="none"), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            with self.assertRaisesRegex(mcp_clients.McpError, "does not support protocol 2025-11-25"):
                await pinned_november.discover(lambda: False)
        self.assertEqual(peer.methods(), ["initialize"])

    async def test_broker_headers_session_and_sse_catalogue(self):
        approved = profile(auth="header", header="X-Api-Key", tools=["search", "read_file"])
        authority = mock.AsyncMock()
        authority.lease.return_value = authentications.CredentialLease(approved.credential, TOKEN)

        def handle(message):
            if message.get("method") != "tools/list":
                return WirePeer.standard(message)
            if message["params"].get("cursor") == "next-page":
                return response(rpc_response(message, {"tools": [definition("read_file"), definition("not_approved")]}))
            parts = [
                {"jsonrpc": "2.0", "method": "notifications/progress"},
                {"jsonrpc": "2.0", "method": "sampling/createMessage", "id": "server-request"},
                rpc_response(message, {"tools": [definition()], "nextCursor": "next-page"}),
            ]
            return response("".join(f"data: {json.dumps(part)}\n\n" for part in parts).encode(), media="text/event-stream")

        client = mcp_clients.McpHttpClient(approved, authority)
        peer = WirePeer(handle)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            discovered = await client.discover(lambda: False)
            await client.call_tool("search", {"query": "docs"}, lambda: False)
            with self.assertRaises(mcp_clients.McpError):
                await client.call_tool("not_approved", {}, lambda: False)
        self.assertEqual(set(discovered), {"search", "read_file"})
        self.assertEqual(peer.methods(), ["initialize", "notifications/initialized", "tools/list", None, "tools/list", "tools/call"])
        self.assertEqual(peer.requests[3]["message"]["error"]["code"], -32601)
        self.assertEqual(peer.requests[3]["message"]["id"], "server-request")
        self.assertEqual(authority.lease.await_count, len(peer.requests))
        for attempt in authority.lease.await_args_list:
            self.assertEqual(attempt.args[0], approved.credential)
            self.assertEqual(attempt.kwargs["destination"], URL)
        self.assertTrue(all(dial["ssl"].check_hostname for dial in peer.dials))
        for index, request in enumerate(peer.requests):
            self.assertEqual(request["request"], "POST /mcp HTTP/1.1")
            self.assertEqual(request["headers"]["x-api-key"], TOKEN)
            self.assertEqual(request["headers"].get("mcp-session-id"), SESSION_ID if index else None)
            self.assertEqual(request["headers"].get("mcp-protocol-version"), mcp_clients.PROTOCOL_VERSION if index else None)
        self.assertEqual(peer.closed, len(peer.requests))

    async def test_failed_calls_are_not_replayed_and_diagnostics_do_not_echo(self):
        failures = [
            lambda message: response(status=302, headers={"Location": "https://other.example.invalid/"}),
            lambda message: response(status=404),
            lambda message: response(b"ignored", length=mcp_clients.MAX_MESSAGE_BYTES + 1),
            lambda message: response(f"data: {json.dumps(rpc_response(message, {}))}\n".encode(), media="text/event-stream"),
            lambda message: response({"jsonrpc": "2.0", "id": message["id"] + 1, "result": {}}),
            lambda message: response(rpc_response(message, {"content": [{"type": "text", "text": SESSION_ID}]})),
        ]
        for fail in failures:
            with self.subTest(failure=fail):
                peer = WirePeer(lambda message: fail(message) if message.get("method") == "tools/call" else WirePeer.standard(message))
                client = mcp_clients.McpHttpClient(profile(auth="none"), None)
                with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                    await client.discover(lambda: False)
                    with self.assertRaises(mcp_clients.McpError) as caught:
                        await client.call_tool("search", {"query": "test"}, lambda: False)
                self.assertNotIn(SESSION_ID, str(caught.exception))
                self.assertEqual(peer.methods().count("tools/call"), 1)
                self.assertEqual({dial["host"] for dial in peer.dials}, {"docs.example.invalid"})
                self.assertEqual(peer.closed, len(peer.dials))

    async def test_empty_json_reply_is_not_a_tool_result(self):
        peer = WirePeer(lambda message: response() if message.get("method") == "tools/call" else WirePeer.standard(message))
        client = mcp_clients.McpHttpClient(profile(auth="none"), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await client.discover(lambda: False)
            with self.assertRaisesRegex(mcp_clients.McpError, "invalid JSON"):
                await client.call_tool("search", {"query": "fixture"}, lambda: False)
        self.assertEqual(peer.methods().count("tools/call"), 1)
        self.assertEqual(peer.closed, len(peer.dials))

    async def test_discovery_requires_an_rpc_result_not_an_http_acknowledgement(self):
        for protocol in [mcp_clients.PROTOCOL_VERSION, "auto"]:
            approved = replace(profile(auth="none"), protocol=protocol)
            expected_method = "server/discover" if protocol == "auto" else "initialize"
            peer = WirePeer(lambda _message: response(status=202))
            client = mcp_clients.McpHttpClient(approved, None)
            with self.subTest(protocol=protocol), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                with self.assertRaisesRegex(mcp_clients.McpError, "expected a result; server returned HTTP 202"):
                    await client.discover(lambda: False)
                self.assertEqual(peer.methods(), [expected_method])
                self.assertEqual(peer.closed, len(peer.dials))

    async def test_discovery_rejects_unsupported_schemas_and_bad_acknowledgements(self):
        def unsupported(message):
            invalid = definition()
            invalid["inputSchema"]["oneOf"] = []
            return response(rpc_response(message, {"tools": [invalid]}))

        for reject_method, reject in [
                ["tools/list", unsupported],
                ["notifications/initialized", lambda _message: response(status=200)],
                ["notifications/initialized", lambda _message: response(b"body", status=202)],
                ["notifications/initialized", lambda _message: b"HTTP/1.1 202 OK\r\n\r\nbody"],
                ["notifications/initialized", lambda _message: b"HTTP/1.1 202 OK\r\n"]]:
            peer = WirePeer(lambda message: reject(message) if message.get("method") == reject_method else WirePeer.standard(message))
            connections = mcp_tools.McpConnections({"docs": profile(auth="none")}, mock.AsyncMock(), lambda: True)
            with self.subTest(method=reject_method), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                with self.assertRaises(mcp_clients.McpError):
                    await connections.connect("docs", lambda: False)
                self.assertEqual(connections.tool_entries(), {})
                self.assertEqual(peer.methods()[-1], reject_method)
                self.assertEqual(peer.closed, len(peer.dials))

    async def test_malformed_initialized_results_do_not_publish_or_succeed(self):
        def missing_info(message):
            self.assertEqual(message.get("method"), "initialize")
            return response(rpc_response(message, {"protocolVersion": mcp_clients.PROTOCOL_VERSION, "capabilities": {"tools": {}}}))

        peer = WirePeer(missing_info)
        owner = mcp_tools.McpConnections({"docs": profile(auth="none")}, mock.AsyncMock(), lambda: True)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            with self.assertRaisesRegex(mcp_clients.McpError, "implementation information"):
                await owner.connect("docs", lambda: False)
        self.assertFalse(owner.tool_entries())
        self.assertEqual(peer.methods(), ["initialize"])

        def missing_content(message):
            if message.get("method") == "tools/call":
                return response(rpc_response(message, {"isError": False}))
            return WirePeer.standard(message)

        peer = WirePeer(missing_content)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await owner.connect("docs", lambda: False)
            entry = next(iter(owner.tool_entries().values()))
            result = await entry["async_handler"]({"query": "fixture"}, extra_context={})
        self.assertFalse(result["ok"])
        self.assertIn("invalid tool result", result["content"])
        self.assertEqual(peer.methods().count("tools/call"), 1)

    def test_result_budget_does_not_skip_validation_of_later_blocks(self):
        first = {"type": "text", "text": "x" * (mcp_tools._MAX_RESULT_CHARS + 1)}
        with self.assertRaisesRegex(mcp_clients.McpError, "invalid text result"):
            mcp_tools._project_result({"content": [first, {"type": "text"}]})
        result = mcp_tools._project_result({"content": [first, {"type": "text", "text": "valid later text"}]})
        self.assertTrue(result["ok"])
        self.assertIn("[MCP result truncated.]", result["content"])
        self.assertNotIn("valid later text", result["content"])

    async def test_cancelled_completed_dial_still_closes_writer(self):
        cancel = asyncio.Event()
        peer = WirePeer()

        async def connect(host, port, **kwargs):
            result = await peer.connect(host, port, **kwargs)
            cancel.set()
            return result

        client = mcp_clients.McpHttpClient(profile(auth="none"), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=connect):
            with self.assertRaises(mcp_clients.McpCancelled):
                await client.discover(cancel.is_set)
        self.assertEqual(len(peer.dials), 1)
        self.assertEqual(peer.requests, [])
        self.assertEqual(peer.closed, 1)

    async def test_buffered_cancelled_completed_dial_still_closes_writer(self):
        cancel = asyncio.Event()
        peer = WirePeer()

        async def connect(host, port, **kwargs):
            opened = await peer.connect(host, port, **kwargs)
            cancel.set()
            return opened

        with mock.patch.object(http_client.asyncio, "open_connection", new=connect):
            with self.assertRaises(http_client.HttpRequestCancelled):
                await http_client.async_http_request("POST", URL, body=b"{}", cancel_check=cancel.is_set)
        self.assertEqual(len(peer.dials), 1)
        self.assertEqual(peer.requests, [])
        self.assertEqual(peer.closed, 1)

    async def _cancel_pending(self, started, cancel, operation):
        task = asyncio.create_task(operation)
        reached = asyncio.create_task(started.wait())
        try:
            await asyncio.wait({reached, task}, return_when=asyncio.FIRST_COMPLETED)
            self.assertTrue(started.is_set(), "operation exited before reaching the pending I/O")
            self.assertFalse(task.done())
            cancel.set()
            with self.assertRaises(mcp_clients.McpCancelled):
                await task
        finally:
            for child in [reached, task]:
                if not child.done():
                    child.cancel()
            await asyncio.gather(reached, task, return_exceptions=True)

    async def test_cancellation_retires_a_pending_connect(self):
        started, cancel, retired = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def connect(_host, _port, **_kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                retired.set()

        client = mcp_clients.McpHttpClient(profile(auth="none"), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=connect):
            await self._cancel_pending(started, cancel, client.discover(cancel.is_set))
        self.assertTrue(retired.is_set())

    async def test_cancellation_while_reading_a_tool_reply_does_not_resend_the_call(self):
        started, cancel = asyncio.Event(), asyncio.Event()

        def handle(message):
            if message.get("method") == "tools/list":
                return response(rpc_response(message, {"tools": [definition("update")]}))
            if message.get("method") != "tools/call":
                return WirePeer.standard(message)
            return None

        peer = WirePeer(handle)

        async def connect(host, port, **kwargs):
            reader, writer = await peer.connect(host, port, **kwargs)
            read, write = reader.read, writer.write

            async def read_body(size=-1):
                if peer.methods()[-1] == "tools/call":
                    started.set()
                return await read(size)

            def write_request(data):
                write(data)
                if peer.methods()[-1] == "tools/call":
                    # Valid headers, no EOF: the body wait must be cancelled.
                    reader.feed_data(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 10\r\n\r\n")

            reader.read = read_body
            writer.write = write_request
            return reader, writer

        client = mcp_clients.McpHttpClient(profile(auth="none", tools=["update"]), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=connect):
            self.assertEqual(set(await client.discover(lambda: False)), {"update"})
            await self._cancel_pending(started, cancel, client.call_tool("update", {"query": "fixture"}, cancel.is_set))
        self.assertEqual(peer.methods(), ["initialize", "notifications/initialized", "tools/list", "tools/call"])
        self.assertEqual(peer.closed, len(peer.dials))

    async def test_cancel_during_read_does_not_publish_or_retry(self):
        cancel = asyncio.Event()

        def handle(message):
            cancel.set()
            return None

        peer = WirePeer(handle)
        connections = mcp_tools.McpConnections({"docs": profile(auth="none")}, mock.AsyncMock(), lambda: True)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            with self.assertRaises(mcp_clients.McpCancelled):
                await connections.connect("docs", cancel.is_set)
        self.assertEqual(connections.tool_entries(), {})
        self.assertEqual(peer.methods(), ["initialize"])
        self.assertEqual(peer.closed, 1)


class McpToolLoopTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        storage = credential_storages.JsonCredentialStorage(temporary.name)
        self.addCleanup(storage.close)
        approved = profile()
        await storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(approved, TOKEN))
        root = credential_supervisors.CredentialSupervisor(CredentialStore({}), storage)
        root.broker.install_mcp_http(approved)
        delegation = await root.delegate(profiles=storage.load_mcp_profiles())
        self.addAsyncCleanup(delegation.close)
        endpoint, delegation.credential_child = delegation.credential_child, None
        authority = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(authority.close)
        self.session = sessions.Session(credential_authority=authority)
        self.addAsyncCleanup(self.session.close_state)
        self.session.mcp_connections = mcp_tools.McpConnections(authority.mcp_profiles, authority, lambda: self.session.active)
        self.peer = WirePeer(self.handle)
        self.reflect = False
        for patch in [mock.patch.object(loki, "_DEFAULT_SESSION", self.session),
                      mock.patch.object(http_client.asyncio, "open_connection", new=self.peer.connect)]:
            patch.start()
            self.addCleanup(patch.stop)
        with contextlib.redirect_stderr(io.StringIO()):
            await terminal_frontend._run_mcp_command("/mcp connect docs", mock.Mock(cancel_event=asyncio.Event()))
        self.alias = next(iter(self.session.mcp_connections.tool_entries()))

    def handle(self, message):
        if message.get("method") == "tools/call" and self.reflect:
            return response(rpc_response(message, {"content": [{"type": "text", "text": TOKEN}]}))
        return WirePeer.standard(message)

    async def run_turn(self, *, mode="normal", prompt="Search the docs", hook_pipeline=None, before_call=None, on_event=None):
        self.session.agent_mode = mode
        transcript = self.session.transcript_items
        transcript.append(formats.message_item("user", prompt))
        advertisements = []

        async def sample(_items, **kwargs):
            advertisements.append(kwargs["tools"])
            if len(advertisements) == 1:
                if before_call is not None:
                    await before_call()
                return formats.DecodedTurn([formats.tool_call_item("model-call", self.alias, {"query": "test"})])
            return formats.DecodedTurn([formats.message_item("assistant", "Finished.")])

        with mock.patch.object(loki, "async_chat_completion", new=sample):
            await loki.run_tool_loop_async(transcript, hook_pipeline=hook_pipeline or tool_runtime.ToolHookPipeline(), on_event=on_event)
        names = {tool["function"]["name"] for tool in advertisements[0] if tool["type"] == "function"}
        result = next(item for item in reversed(transcript) if item["type"] == "tool_result")
        return names, result

    async def test_approved_call_uses_existing_pipeline_and_no_auth_in_history(self):
        pipeline = tool_runtime.ToolHookPipeline()
        seen = []
        pipeline.add_gate("capture", lambda invocation: seen.append(invocation.to_hook_dict()))
        names, result = await self.run_turn(hook_pipeline=pipeline)
        self.assertIn(self.alias, names)
        self.assertEqual(formats.item_text(result), "Doc found.")
        self.assertEqual(self.peer.requests[-1]["headers"]["authorization"], f"Bearer {TOKEN}")
        self.assertEqual(self.peer.requests[-1]["message"]["params"], {"name": "search", "arguments": {"query": "test"}})
        self.assertEqual(len(seen), 1)
        serialized = json.dumps([self.session.transcript_items, self.session.session_toolsets, seen])
        self.assertNotIn(TOKEN, serialized)
        self.assertNotIn(SESSION_ID, serialized)
        self.session.replace_transcript(self.session.transcript_items, [], self.session.session_toolsets, {}, "")
        self.assertFalse(self.session.mcp_connections.tool_entries())

    async def test_hook_denial_and_invalid_rewrite_make_no_remote_call(self):
        for outcome in [tool_runtime.PreHookDecision(action="deny"),
                        tool_runtime.PreHookDecision(arguments={"query": 123})]:
            pipeline = tool_runtime.ToolHookPipeline()
            pipeline.add_pre("deny-or-rewrite", lambda _invocation: outcome)
            names, result = await self.run_turn(hook_pipeline=pipeline)
            self.assertIn(self.alias, names)
            self.assertTrue(result["is_error"])
        self.assertNotIn("tools/call", self.peer.methods())

    async def test_unoffered_alias_cannot_run_in_plan_or_question_turn(self):
        for mode, prompt in [["plan", "Plan a change"], ["explore", "Inspect the docs"], ["normal", "What is the answer?"]]:
            names, result = await self.run_turn(mode=mode, prompt=prompt)
            self.assertNotIn(self.alias, names)
            self.assertTrue(result["is_error"])
        self.assertNotIn("tools/call", self.peer.methods())

    async def test_old_turn_cannot_use_a_reconnected_server(self):
        async def replace():
            owner = self.session.mcp_connections
            owner.disconnect("docs")
            await owner.connect("docs", lambda: False)

        names, result = await self.run_turn(before_call=replace)
        self.assertIn(self.alias, names)
        self.assertTrue(result["is_error"])
        self.assertNotIn("tools/call", self.peer.methods())

    async def test_reflected_auth_does_not_enter_result(self):
        self.reflect = True
        _, result = await self.run_turn()
        self.assertTrue(result["is_error"])
        self.assertNotIn(TOKEN, formats.item_text(result))

    async def test_transport_error_is_sanitized_in_model_history_and_terminal_output(self):
        private = f"raw transport extra: {TOKEN} and {SESSION_ID}"
        events = []
        with mock.patch.object(http_client.asyncio, "open_connection", side_effect=OSError(private)) as dial:
            _, result = await self.run_turn(on_event=events.append)
        dial.assert_awaited_once()
        self.assertTrue(result["is_error"])
        self.assertIn("No complete MCP response", formats.item_text(result))
        shown = io.StringIO()
        terminal = mock.Mock()
        terminal.write_text.side_effect = lambda value, **_kwargs: shown.write(value)
        with contextlib.redirect_stdout(shown), mock.patch.object(terminal_frontend, "terminal", terminal):
            event, = [event for event in events if event["type"] == "tool_result"]
            terminal_frontend._terminal_agent_event(event)
        self.assertIn("No complete MCP response", shown.getvalue())
        for text in [json.dumps(self.session.transcript_items), json.dumps(events), shown.getvalue()]:
            for marker in [TOKEN, SESSION_ID, "raw transport extra"]:
                self.assertNotIn(marker, text)

    async def test_saved_toolsets_and_injected_mcp_metadata_restore_no_live_authority(self):
        with tempfile.TemporaryDirectory() as directory:
            descriptor, filename = tempfile.mkstemp(dir=directory)
            os.close(descriptor)
            os.unlink(filename)
            loki.new_chat_log(filename)
            advertised, result = await self.run_turn()
            self.assertIn(self.alias, advertised)
            self.assertFalse(result["is_error"])
            self.assertTrue(loki.save_chat_log())
            with open(filename, encoding="utf-8") as source:
                saved = source.read()
            self.assertIn(self.alias, saved)
            self.assertNotIn(TOKEN, saved)
            self.assertNotIn(SESSION_ID, saved)
            self.assertNotIn(URL, saved)

            archived = savefiles.read_chat_log_snapshot(filename)
            forged = dict(archived.state, mcp_profiles=[dict(profile().to_metadata(), server_id="forged")])
            with open(filename, "w", encoding="utf-8") as destination:
                destination.write(savefiles.serialize_chat_log(archived.events, archived.todos, forged, toolsets=archived.toolsets))
            sent = list(self.peer.methods())
            authority = self.session.credential_authority
            resumed = sessions.Session(credential_authority=authority)
            resumed.mcp_connections = mcp_tools.McpConnections(authority.mcp_profiles, authority, lambda: resumed.active)
            self.addAsyncCleanup(resumed.close_state)
            with mock.patch.object(loki, "_DEFAULT_SESSION", resumed), mock.patch.object(self, "session", resumed):
                loki.load_chat_log(filename)
                self.assertFalse(resumed.mcp_connections.tool_entries())
                self.assertTrue(resumed.session_toolsets)
                with self.assertRaisesRegex(mcp_clients.McpError, "not approved"):
                    await resumed.mcp_connections.connect("forged", lambda: False)
                advertised, failure = await self.run_turn()
                self.assertNotIn(self.alias, advertised)
                self.assertTrue(failure["is_error"])
            self.assertEqual(self.peer.methods(), sent)
