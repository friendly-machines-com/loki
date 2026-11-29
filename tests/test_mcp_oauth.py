import asyncio
import base64
import contextlib
import hashlib
import io
import json
import socket
import tempfile
import unittest
import urllib.parse
from unittest import mock

from test_mcp import WirePeer, profile, response
from loki_agent import authentication_commands, authentications, credential_capabilities, credential_storages
from loki_agent import credential_supervisors, http_client, mcp_authorizations, mcp_clients, mcp_profiles, oauth_logins
from loki_agent.credentials import CredentialStore


RESOURCE = "https://docs.example.invalid/mcp"
ISSUER = "https://auth.example.invalid/tenant"
TOKEN_URL = "https://auth.example.invalid/tenant/token"
AUTHORIZE_URL = "https://auth.example.invalid/tenant/authorize"
PRM = "https://docs.example.invalid/protected-metadata"
CLIENT_ID = "public-fixture-client"
SCOPES = frozenset(["docs.read"])


def settings(port=41937):
    return mcp_profiles.McpOAuthSettings(ISSUER, CLIENT_ID, port)


def tokens(access="access-one", refresh="refresh-one", expiry=None):
    return mcp_profiles.McpOAuthTokens(access, refresh, expiry, SCOPES)


def json_response(url, data, status=200):
    return http_client.HttpResponse(url, status, "Fixture", {"content-type": "application/json"}, json.dumps(data).encode())


def metadata(**overrides):
    return dict({"issuer": ISSUER, "authorization_endpoint": AUTHORIZE_URL, "token_endpoint": TOKEN_URL,
                 "code_challenge_methods_supported": ["S256"], "token_endpoint_auth_methods_supported": ["none"],
                 "authorization_response_iss_parameter_supported": True}, **overrides)


class DiscoveryTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def probe(header):
        @contextlib.asynccontextmanager
        async def request(method, url, *, body, headers_in, **kwargs):
            if method != "POST" or url != RESOURCE or json.loads(body)["method"] != "initialize" or set(headers_in) != {"Accept", "Content-Type"}:
                raise AssertionError("OAuth discovery must make an unauthenticated MCP probe")
            yield http_client.HttpStreamResponse(url, 401, "Unauthorized", {"www-authenticate": header}, None)
        return request

    async def test_challenge_then_exact_pinned_issuer_discovery(self):
        request = mock.AsyncMock(side_effect=[
            json_response(PRM, {"resource": RESOURCE, "authorization_servers": ["https://other.example.invalid", ISSUER],
                                "scopes_supported": ["docs.write"]}),
            json_response(ISSUER, metadata()),
        ])
        authorization = await mcp_authorizations.discover(profile(auth="oauth"), settings(), request=request, stream=self.probe(
            f'Basic realm="another, scheme", Bearer resource_metadata="{PRM}", scope="docs.read"',
        ))
        self.assertEqual(authorization.challenged_scopes, SCOPES)
        self.assertEqual(authorization.supported_scopes, frozenset())
        self.assertTrue(authorization.require_issuer)
        self.assertEqual(authorization.token_endpoint, TOKEN_URL)
        self.assertEqual([call.args[1] for call in request.await_args_list], [
            PRM, "https://auth.example.invalid/.well-known/oauth-authorization-server/tenant",
        ])
        for call in request.await_args_list:
            self.assertEqual(call.args[0], "GET")
            self.assertEqual(call.kwargs["headers_in"], {"Accept": "application/json"})
            self.assertEqual(call.kwargs["retry_max_attempts"], 1)

    async def test_well_known_discovery_and_oidc_path_fallback(self):
        fallback = json_response(RESOURCE, {}, status=404)
        request = mock.AsyncMock(side_effect=[
            fallback,
            json_response(PRM, {"resource": RESOURCE, "authorization_servers": [ISSUER], "scopes_supported": ["docs.read"]}),
            fallback, fallback,
            json_response(ISSUER, metadata(authorization_response_iss_parameter_supported=False)),
        ])
        selected = await mcp_authorizations.discover(profile(auth="oauth"), settings(), request=request, stream=self.probe("Bearer"))
        self.assertEqual(selected.supported_scopes, SCOPES)
        self.assertFalse(selected.require_issuer)
        self.assertEqual([call.args[1] for call in request.await_args_list], [
            "https://docs.example.invalid/.well-known/oauth-protected-resource/mcp",
            "https://docs.example.invalid/.well-known/oauth-protected-resource",
            "https://auth.example.invalid/.well-known/oauth-authorization-server/tenant",
            "https://auth.example.invalid/.well-known/openid-configuration/tenant",
            "https://auth.example.invalid/tenant/.well-known/openid-configuration",
        ])

    async def test_wrong_origin_or_ambiguous_challenge_is_never_fetched(self):
        for challenge in [
                'Bearer resource_metadata="https://elsewhere.example.invalid/metadata"',
                'Bearer resource_metadata="http://docs.example.invalid/metadata"',
                'Bearer resource_metadata="https://docs.example.invalid:8443/metadata"',
                f'Bearer resource_metadata="{PRM}", Bearer resource_metadata="{PRM}"',
                f'Bearer resource_metadata="{PRM}", resource_metadata="{PRM}"']:
            request = mock.AsyncMock()
            with self.subTest(challenge=challenge), self.assertRaises(oauth_logins.OAuthLoginError):
                await mcp_authorizations.discover(profile(auth="oauth"), settings(), request=request, stream=self.probe(challenge))
            request.assert_not_awaited()

    async def test_wrong_resource_issuer_pkce_or_token_endpoint_fails_closed(self):
        permitted_prm = {"resource": RESOURCE, "authorization_servers": [ISSUER]}
        for prm, server, calls in [
                [dict(permitted_prm, resource=RESOURCE + "/"), metadata(), 1],
                [dict(permitted_prm, authorization_servers=[ISSUER + "/"]), metadata(), 1],
                [permitted_prm, metadata(issuer=ISSUER + "/"), 2],
                [permitted_prm, metadata(code_challenge_methods_supported=["plain"]), 2],
                [permitted_prm, metadata(token_endpoint="https://other.example.invalid/token"), 2],
                [permitted_prm, metadata(token_endpoint_auth_methods_supported=["client_secret_post"]), 2]]:
            request = mock.AsyncMock(side_effect=[json_response(PRM, prm), json_response(ISSUER, server)])
            with self.assertRaises(oauth_logins.OAuthLoginError):
                await mcp_authorizations.discover(profile(auth="oauth"), settings(), request=request, stream=self.probe(f'Bearer resource_metadata="{PRM}"'))
            self.assertEqual(request.await_count, calls)


class LoginTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_loopback_checks_state_host_path_and_issuer_before_exchange(self):
        # Retain the actual bound socket so another test can't take the
        # ephemeral port between choosing it and starting the listener.
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.addCleanup(listener.close)
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        native = asyncio.start_server

        async def start(callback, *, host, port, limit):
            bound_host, bound_port = listener.getsockname()
            self.assertEqual([host, port], [bound_host, bound_port])
            return await native(callback, sock=listener, limit=limit)

        authorization = mcp_authorizations.McpAuthorization(AUTHORIZE_URL, TOKEN_URL, True, SCOPES, frozenset())
        exchange = mock.AsyncMock(return_value=json_response(TOKEN_URL, {
            "token_type": "Bearer", "access_token": "issued-access", "refresh_token": "issued-refresh", "expires_in": 3600,
        }))
        with mock.patch.object(oauth_logins.asyncio, "start_server", new=start):
            login = await mcp_authorizations.start_login(profile(auth="oauth"), settings(port), authorization, SCOPES, request=exchange)
        self.addAsyncCleanup(login.aclose)
        auth_query = urllib.parse.parse_qs(urllib.parse.urlsplit(login.authorization_url).query)
        redirect = mcp_profiles.oauth_redirect_uri(ISSUER, port)
        self.assertEqual(auth_query["redirect_uri"], [redirect])
        self.assertEqual(auth_query["resource"], [RESOURCE])
        self.assertEqual(auth_query["code_challenge_method"], ["S256"])
        self.assertEqual(auth_query["scope"], ["docs.read"])
        target = urllib.parse.urlsplit(redirect)

        async def callback(parameters, *, path=target.path, host=target.netloc):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                query = urllib.parse.urlencode(parameters)
                writer.write(f"GET {path}?{query} HTTP/1.1\r\nHost: {host}\r\n\r\n".encode("ascii"))
                await writer.drain()
                return await reader.read()
            finally:
                writer.close()
                await writer.wait_closed()

        parameters = {"code": "valid-once-code", "state": auth_query["state"][0], "iss": ISSUER}
        for rejected in [await callback(dict(parameters, state="wrong")),
                         await callback(dict(parameters, iss=ISSUER + "/")),
                         await callback({key: value for key, value in parameters.items() if key != "iss"}),
                         await callback(parameters, host="wrong.example.invalid"),
                         await callback(parameters, path=mcp_profiles.oauth_callback_path("https://another.example.invalid"))]:
            self.assertNotIn(b"200 OK", rejected)
            self.assertNotIn(b"valid-once-code", rejected)
            exchange.assert_not_awaited()
        self.assertIn(b"200 OK", await callback(parameters))
        result = await login.complete()
        self.assertEqual(result.access_token, "issued-access")
        self.assertEqual(result.scopes, SCOPES)
        exchange.assert_awaited_once()
        self.assertEqual(exchange.await_args.args, ("POST", TOKEN_URL))
        body = urllib.parse.parse_qs(exchange.await_args.kwargs["body"].decode())
        self.assertEqual(body["resource"], [RESOURCE])
        self.assertEqual(body["code"], ["valid-once-code"])
        self.assertEqual(body["client_id"], [CLIENT_ID])
        verifier = body["code_verifier"][0].encode("ascii")
        digest = base64.urlsafe_b64encode(hashlib.sha256(verifier).digest()).rstrip(b"=").decode("ascii")
        self.assertEqual(auth_query["code_challenge"], [digest])
        self.assertNotIn("client_secret", body)
        self.assertNotIn("authorization", {key.lower() for key in exchange.await_args.kwargs["headers_in"]})

    async def test_unadvertised_issuer_can_omit_parameter_only_on_its_own_callback(self):
        path = mcp_profiles.oauth_callback_path(ISSUER)
        reader = asyncio.StreamReader()
        reader.feed_data(f"GET {path}?state=state-value&code=code-value HTTP/1.1\r\nHost: 127.0.0.1:41937\r\n\r\n".encode())
        result = await oauth_logins._read_callback(reader, "state-value", "MCP", path, expected_host="127.0.0.1:41937", issuer=ISSUER)
        self.assertEqual(result[2], "code-value")
        self.assertNotEqual(path, mcp_profiles.oauth_callback_path(ISSUER + "/"))


class GrantTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.storage = credential_storages.JsonCredentialStorage(self.temporary.name)
        self.addCleanup(self.storage.close)
        self.approved = profile(auth="oauth")
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(self.approved, None, settings()))
        self.initial = self.storage.load_mcp_profile("docs")
        self.grant = await self.storage.store_mcp_login(self.initial, TOKEN_URL, tokens())

    async def test_shared_durable_generation_deduplicates_cross_supervisor_rejections(self):
        other = credential_storages.JsonCredentialStorage(self.temporary.name)
        self.addCleanup(other.close)
        primary = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        sibling = credential_supervisors.CredentialSupervisor(CredentialStore({}), other)
        for supervisor in [primary, sibling]:
            supervisor.broker.install_mcp_http(self.approved)
        started = asyncio.Event()
        release = asyncio.Event()
        waiting = asyncio.Event()

        async def exchange(approval, registration, grant):
            self.assertEqual(approval, self.approved)
            self.assertEqual(registration, settings())
            self.assertEqual(grant.tokens.refresh_token, "refresh-one")
            started.set()
            await release.wait()
            return tokens("access-two", "refresh-two")

        refresh = mock.AsyncMock(side_effect=exchange)
        self.enterContext(mock.patch.object(mcp_authorizations, "refresh", new=refresh))

        async def later():
            waiting.set()
            return await sibling.broker.lease(self.approved.credential, RESOURCE, self.grant.generation)

        first = asyncio.create_task(primary.broker.lease(self.approved.credential, RESOURCE, self.grant.generation))
        second = None
        try:
            await started.wait()
            marker = other.load_mcp_profile("docs").grant
            self.assertEqual(marker.state, "refreshing")
            self.assertIsNone(marker.tokens)
            self.assertNotIn("refresh-one", json.dumps(other.load_document()))
            second = asyncio.create_task(later())
            await waiting.wait()
            self.assertFalse(second.done())
            release.set()
            result = await asyncio.gather(first, second)
            self.assertGreater(result[0].generation, self.grant.generation)
            self.assertEqual(result[0], result[1])
            self.assertEqual(result[1].value, "access-two")
            self.assertEqual(other.load_mcp_profile("docs").grant.tokens.refresh_token, "refresh-two")
            refresh.assert_awaited_once()
        finally:
            await self._retire([first, second])

    async def _retire(self, tasks):
        pending = [task for task in tasks if task is not None]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    async def test_logout_wins_while_refresh_is_in_flight(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def exchange(*_args):
            started.set()
            await release.wait()
            return tokens("late-access", "late-refresh")

        task = asyncio.create_task(self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=exchange))
        try:
            await started.wait()
            self.assertTrue(await self.storage.remove_mcp_login("docs"))
            release.set()
            with self.assertRaises(authentications.CredentialUnavailable):
                await task
            self.assertIsNone(self.storage.load_mcp_profile("docs").grant)
            self.assertNotIn("late-refresh", json.dumps(self.storage.load_document()))
        finally:
            await self._retire([task])

    async def test_only_proven_unsent_refresh_preserves_old_token_and_generation(self):
        refresh = mock.AsyncMock(side_effect=[
            authentications.RefreshTransientError("not sent", request_may_have_been_sent=False),
            authentications.RefreshTransientError("unknown", request_may_have_been_sent=True),
        ])
        with self.assertRaises(authentications.RefreshTransientError):
            await self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=refresh)
        self.assertEqual(self.storage.load_mcp_profile("docs").grant, self.grant)
        with self.assertRaises(authentications.RefreshIndeterminateError):
            await self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=refresh)
        self.assertIsNone(self.storage.load_mcp_profile("docs").grant.tokens)
        with self.assertRaises(authentications.RefreshPermanentError):
            await self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=refresh)
        self.assertEqual(refresh.await_count, 2)

    async def test_cancelled_refresh_cannot_replay_consumed_token(self):
        started = asyncio.Event()

        async def exchange(*_args):
            started.set()
            await asyncio.Event().wait()

        task = asyncio.create_task(self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=exchange))
        try:
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertIsNone(self.storage.load_mcp_profile("docs").grant.tokens)
            unused = mock.AsyncMock()
            with self.assertRaises(authentications.RefreshPermanentError):
                await self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation, refresh=unused)
            unused.assert_not_awaited()
        finally:
            await self._retire([task])

    async def test_lease_has_only_access_token_and_cannot_switch_grants(self):
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        supervisor.broker.install_mcp_http(self.approved)
        delegation = await supervisor.delegate(profiles=self.storage.load_mcp_profiles())
        self.addAsyncCleanup(delegation.close)
        endpoint, delegation.credential_child = delegation.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(client.close)
        self.assertNotIn(ISSUER, repr(client.mcp_profiles))
        self.assertNotIn(self.approved.credential, client.available())
        lease = await client.lease(self.approved.credential, RESOURCE)
        self.assertEqual(lease.generation, self.grant.generation)
        self.assertEqual(lease.value, "access-one")
        self.assertTrue(lease.refreshable)
        self.assertNotIn("refresh-one", repr(lease.to_wire()))
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(self.approved.credential, TOKEN_URL)
        before_reauth = self.storage.load_mcp_profile("docs")
        await self.storage.remove_mcp_login("docs")
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(self.approved.credential, RESOURCE)
        with self.assertRaises(credential_storages.CredentialStorageError):
            await self.storage.store_mcp_login(before_reauth, TOKEN_URL, tokens("late-access"))
        await self.storage.store_mcp_login(self.storage.load_mcp_profile("docs"), TOKEN_URL, tokens("different-login"))
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(self.approved.credential, RESOURCE)

    async def test_refresh_sends_grant_only_to_pinned_issuer_and_never_expands_scopes(self):
        request = mock.AsyncMock(return_value=json_response(TOKEN_URL, {"token_type": "Bearer", "access_token": "renewed"}))
        result = await mcp_authorizations.refresh(self.approved, settings(), self.grant, request=request)
        self.assertIsNone(result.refresh_token)
        self.assertEqual(result.scopes, SCOPES)
        request.assert_awaited_once()
        self.assertEqual(request.await_args.args, ("POST", TOKEN_URL))
        self.assertEqual(urllib.parse.parse_qs(request.await_args.kwargs["body"].decode()), {
            "grant_type": ["refresh_token"], "refresh_token": ["refresh-one"], "client_id": [CLIENT_ID], "resource": [RESOURCE],
        })
        self.assertEqual(request.await_args.kwargs["retry_max_attempts"], 1)
        request.return_value = json_response(TOKEN_URL, {"token_type": "Bearer", "access_token": "renewed", "scope": "docs.write"})
        with self.assertRaises(authentications.RefreshIndeterminateError):
            await mcp_authorizations.refresh(self.approved, settings(), self.grant, request=request)

    async def test_expired_access_token_refreshes_without_a_rejection(self):
        await self.storage.remove_mcp_login("docs")
        active = await self.storage.store_mcp_login(self.initial, TOKEN_URL, tokens(expiry=20))
        refresh = mock.AsyncMock(return_value=tokens("next-access"))
        renewed = await self.storage.mcp_oauth_for_lease(self.approved, active.grant_id, None, refresh=refresh, clock=lambda: 30)
        self.assertEqual(renewed.tokens.access_token, "next-access")
        refresh.assert_awaited_once()


class OAuthToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_rejection_refreshes_but_never_replays_a_tool_or_widens_scope(self):
        approved = profile(auth="oauth")
        authority = mock.AsyncMock()
        generation = 1
        dialed = []

        async def lease(credential, destination, rejected_generation):
            nonlocal generation
            self.assertEqual(credential, approved.credential)
            self.assertEqual(destination, RESOURCE)
            if rejected_generation is not None:
                self.assertEqual(rejected_generation, 1)
                generation += 1
            return authentications.CredentialLease(credential, f"access-{generation}", generation=generation, refreshable=True)

        authority.lease.side_effect = lease

        def handle(message):
            if message.get("method") == "tools/call":
                dialed.append(message["params"])
                if len(dialed) == 1:
                    return response(status=401)
                if len(dialed) == 2:
                    return response(status=403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="docs.write"'})
            return WirePeer.standard(message)

        peer = WirePeer(handle)
        client = mcp_clients.McpHttpClient(approved, authority)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await client.discover(lambda: False)
            with self.assertRaisesRegex(mcp_clients.McpError, "refreshed for the next request"):
                await client.call_tool("search", {"query": "first"}, lambda: False)
            self.assertEqual(len(dialed), 1)
            with self.assertRaisesRegex(mcp_clients.McpError, "additional scopes") as caught:
                await client.call_tool("search", {"query": "second"}, lambda: False)
            self.assertNotIn("docs.write", str(caught.exception))
            self.assertEqual(len(dialed), 2)
            await client.call_tool("search", {"query": "third"}, lambda: False)
        self.assertEqual(len(dialed), 3)
        reports = [call.kwargs["rejected_generation"] for call in authority.lease.await_args_list if call.kwargs["rejected_generation"] is not None]
        self.assertEqual(reports, [1])
        requests = [request for request in peer.requests if request["message"].get("method") == "tools/call"]
        self.assertEqual([request["headers"]["authorization"] for request in requests], ["Bearer access-1", "Bearer access-2", "Bearer access-2"])

    async def test_buffered_oauth_reader_bounds_declared_chunk_before_allocating(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b"1000000\r\nabc")
        reader.feed_eof()
        body, truncated = await http_client._read_chunked_body(reader, 3)
        self.assertEqual(body, b"abc")
        self.assertTrue(truncated)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_approval_login_scope_review_and_local_logout(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.closing(credential_storages.JsonCredentialStorage(directory)) as storage:
            out = io.StringIO()
            authorization = mcp_authorizations.McpAuthorization(AUTHORIZE_URL, TOKEN_URL, True, SCOPES, frozenset())
            login = mock.Mock(authorization_url=AUTHORIZE_URL, complete=mock.AsyncMock(return_value=tokens()), aclose=mock.AsyncMock())
            with contextlib.redirect_stdout(out), \
                    mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                    mock.patch("builtins.input", side_effect=["yes", "no", "yes"]), \
                    mock.patch.object(authentication_commands.getpass, "getpass", side_effect=AssertionError("public client takes no secret")), \
                    mock.patch.object(mcp_authorizations, "discover", new=mock.AsyncMock(return_value=authorization)), \
                    mock.patch.object(mcp_authorizations, "start_login", new=mock.AsyncMock(return_value=login)) as start:
                self.assertEqual(await authentication_commands.run([
                    "mcp", "add", "docs", "--url", RESOURCE, "--tool", "search", "--auth", "oauth",
                    "--issuer", ISSUER, "--client-id", CLIENT_ID, "--callback-port", "41937",
                ], storage=storage), 0)
                # Declined scopes never start the browser or install a grant.
                args = ["mcp", "login", "docs", "--no-browser", "--scope", "docs.extra"]
                self.assertEqual(await authentication_commands.run(args, storage=storage), 1)
                start.assert_not_awaited()
                self.assertIsNone(storage.load_mcp_profile("docs").grant)
                self.assertEqual(await authentication_commands.run(args, storage=storage), 0)
                self.assertEqual(start.await_args.args[3], {"docs.read", "docs.extra"})
                self.assertEqual(await authentication_commands.run(["mcp", "list"], storage=storage), 0)
                self.assertEqual(await authentication_commands.run(["mcp", "logout", "docs"], storage=storage), 0)
            self.assertIn("Requested scopes: docs.extra, docs.read", out.getvalue())
            self.assertIn("OAuth; signed in", out.getvalue())
            self.assertNotIn("refresh-one", out.getvalue())
            self.assertNotIn("access-one", out.getvalue())
            self.assertIsNone(storage.load_mcp_profile("docs").grant)
            self.assertEqual(storage.load_mcp_profile("docs").oauth, settings())
