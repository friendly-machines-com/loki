import asyncio
import base64
import contextlib
import hashlib
import io
import json
import os
import socket
import tempfile
import unittest
import urllib.parse
from dataclasses import replace
from unittest import mock

from test_http_client import FakeConnector
from test_mcp import WirePeer, profile, response, rpc_response
from loki_agent import authentication_commands, authentications, credential_capabilities, credential_storages
from loki_agent import credential_supervisors, http_challenges, http_client, mcp_authorizations, mcp_clients, mcp_profiles, mcp_tools, oauth_logins
from loki_agent import runtime_isolation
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
            headers = {"www-authenticate": header}
            reader = asyncio.StreamReader()
            reader.feed_eof()
            stream = http_client.HttpBodyStream(reader, headers, timeout=None, max_bytes=0)
            yield http_client.HttpStreamResponse(url, 401, "Unauthorized", headers, stream)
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

    def test_challenge_quotes_and_schemes_are_parsed_before_decoding(self):
        field = r'Digest realm="a, \"b\"", scope="elsewhere", Basic bG9raQ==, Bearer scope="docs.read", realm="", label="\"local\""'
        self.assertEqual(http_challenges.bearer_challenge(field), {"scope": "docs.read", "realm": "", "label": '"local"'})
        with self.assertRaises(http_challenges.ChallengeError):
            http_challenges.bearer_challenge(r'Bearer realm="unfinished\"')

    async def test_auto_login_probes_legacy_only_after_discovery_rejection(self):
        for accepted_protocol in ["server/discover", "initialize"]:
            def handle(message):
                if message["method"] == accepted_protocol:
                    return response(status=401, headers={"WWW-Authenticate": f'Bearer resource_metadata="{PRM}"'})
                return response(status=400)

            peer = WirePeer(handle)
            request = mock.AsyncMock(side_effect=[
                json_response(PRM, {"resource": RESOURCE, "authorization_servers": [ISSUER]}),
                json_response(ISSUER, metadata()),
            ])
            approved = replace(profile(auth="oauth"), protocol="auto")
            with self.subTest(accepted_protocol=accepted_protocol), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                await mcp_authorizations.discover(approved, settings(), request=request)
                expected = ["server/discover", "initialize"] if accepted_protocol == "initialize" else ["server/discover"]
                self.assertEqual(peer.methods(), expected)
                self.assertEqual(request.await_args_list[0].args[1], PRM)
                self.assertTrue(all("authorization" not in item["headers"] for item in peer.requests))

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

    def test_malformed_stored_grant_is_rejected_by_profile_loader(self):
        document = self.storage.load_document()
        record = document["mcp_servers"]["docs"]
        grant = record["grant"]
        token_fields = grant["tokens"]
        for label, malformed in [
                ["tokens not an object", dict(grant, tokens=["docs.read"])],
                ["missing token field", dict(grant, tokens={key: value for key, value in token_fields.items() if key != "refresh_token"})],
                ["extra token field", dict(grant, tokens=dict(token_fields, extra=True))],
                ["out-of-range expiry", dict(grant, tokens=dict(token_fields, expires_at=10**400))],
                ["active grant without tokens", dict(grant, tokens=None)],
                ["active grant with retained scopes", dict(grant, retained_scopes=["docs.read"])],
                ["extra grant field", dict(grant, extra=True)]]:
            snapshot = dict(document, mcp_servers={"docs": dict(record, grant=malformed)})
            with self.subTest(label=label), mock.patch.object(self.storage, "load_document", return_value=snapshot):
                with self.assertRaisesRegex(credential_storages.CredentialStorageError, "invalid MCP server approval or sign-in"):
                    self.storage.load_mcp_profile("docs")

    async def test_shared_durable_generation_deduplicates_cross_supervisor_rejections(self):
        other = credential_storages.JsonCredentialStorage(self.temporary.name)
        self.addCleanup(other.close)
        primary = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        sibling = credential_supervisors.CredentialSupervisor(CredentialStore({}), other)
        for supervisor in [primary, sibling]:
            supervisor._mcp_snapshot()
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

    async def test_provider_lease_does_not_wait_for_an_abandoned_mcp_refresh(self):
        provider = authentications.CredentialRef.environment("LOKI_API_KEY")
        root = credential_supervisors.CredentialSupervisor(CredentialStore({"LOKI_API_KEY": "fixture-provider"}), self.storage)
        root.broker.allow_startup_destinations(provider, ["https://provider.example.invalid/v1"])
        delegation = await root.delegate(profiles=root._mcp_snapshot())
        self.addAsyncCleanup(delegation.close)
        descriptor, delegation.credential_child = delegation.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(descriptor)
        self.addAsyncCleanup(client.close)
        started, retired = asyncio.Event(), asyncio.Event()

        async def exchange(*_args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                retired.set()

        with mock.patch.object(mcp_authorizations, "refresh", new=exchange):
            pending = asyncio.create_task(client.lease(self.approved.credential, RESOURCE, self.grant.generation))
            reached = asyncio.create_task(started.wait())
            try:
                await asyncio.wait({pending, reached}, return_when=asyncio.FIRST_COMPLETED)
                self.assertTrue(started.is_set())
                pending.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await pending
                with self.assertRaisesRegex(credential_capabilities.McpCredentialError, "already pending") as busy:
                    await client.lease(self.approved.credential, RESOURCE)
                self.assertIs(busy.exception.reason, credential_capabilities.McpCredentialReason.BUSY)
                provider_lease = await client.lease(provider, "https://provider.example.invalid/v1")
                self.assertEqual(provider_lease.value, "fixture-provider")
                self.assertFalse(retired.is_set(), "the provider must complete while the MCP issuer is still waiting")
                await delegation.close()
                self.assertTrue(retired.is_set())
            finally:
                await self._retire([pending, reached])

    async def test_revoked_waiter_does_not_need_the_refresh_lock_to_be_released(self):
        other = credential_storages.JsonCredentialStorage(self.temporary.name)
        self.addCleanup(other.close)
        started, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        original = other._locked_file

        @contextlib.asynccontextmanager
        async def observe_lock(filename, **options):
            waiting.set()
            async with original(filename, **options) as result:
                yield result

        async def exchange(*_args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                # Keep the native lock held even while the owner is retiring.
                await release.wait()

        first = asyncio.create_task(self.storage.mcp_oauth_for_lease(
            self.approved, self.grant.grant_id, self.grant.generation, refresh=exchange,
        ))
        second = None
        try:
            await started.wait()
            with mock.patch.object(other, "_locked_file", new=observe_lock):
                second = asyncio.create_task(other.mcp_oauth_for_lease(self.approved, self.grant.grant_id, self.grant.generation))
                await waiting.wait()
                self.assertFalse(second.done())
                self.assertTrue(await self.storage.remove_mcp_login("docs"))
                with self.assertRaises(authentications.CredentialUnavailable):
                    await second
                self.assertFalse(first.done())
                release.set()
                with self.assertRaises(authentications.CredentialUnavailable):
                    await first
        finally:
            release.set()
            await self._retire([first, second])

    async def test_distinct_grants_can_own_refresh_slots_concurrently(self):
        second_profile = replace(self.approved, server_id="other", binding_id="d" * 32)
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(second_profile, None, settings()))
        second_grant = await self.storage.store_mcp_login(self.storage.load_mcp_profile("other"), TOKEN_URL, tokens())
        entered = asyncio.Queue()
        release = asyncio.Event()

        async def exchange(approved, *_args):
            await entered.put(approved.server_id)
            await release.wait()
            return tokens("fresh-" + approved.server_id)

        tasks = [asyncio.create_task(self.storage.mcp_oauth_for_lease(
            self.approved, self.grant.grant_id, self.grant.generation, refresh=exchange,
        ))]
        try:
            self.assertEqual(await entered.get(), "docs")
            tasks.append(asyncio.create_task(self.storage.mcp_oauth_for_lease(
                second_profile, second_grant.grant_id, second_grant.generation, refresh=exchange,
            )))
            self.assertEqual(await entered.get(), "other")
            first = self.storage.load_mcp_profile("docs").grant
            second = self.storage.load_mcp_profile("other").grant
            self.assertEqual([first.state, second.state], ["refreshing", "refreshing"])
            self.assertNotEqual(first.refresh_slot, second.refresh_slot)
            release.set()
            finished = await asyncio.gather(*tasks)
            self.assertEqual([grant.tokens.access_token for grant in finished], ["fresh-docs", "fresh-other"])
        finally:
            await self._retire(tasks)

    async def test_reclaimed_slot_retires_the_orphan_before_another_exchange(self):
        async with self.storage._locked_document() as [directory, document]:
            marker = replace(self.grant, state="refreshing", tokens=None, refresh_slot=0, retained_scopes=SCOPES,
                             generation=self.storage._next_revision(document))
            document['mcp_servers']['docs']['grant'] = self.storage._mcp_grant_data(marker)
            self.storage._write_document_at(directory, document)
        other = replace(self.approved, server_id="other", binding_id="d" * 32)
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(other, None, settings()))
        grant = await self.storage.store_mcp_login(self.storage.load_mcp_profile("other"), TOKEN_URL, tokens())
        entered, release = asyncio.Event(), asyncio.Event()

        async def refresh(*_args):
            entered.set()
            await release.wait()
            return tokens("new-for-other")

        task = asyncio.create_task(self.storage.mcp_oauth_for_lease(other, grant.grant_id, grant.generation, refresh=refresh))
        reached = asyncio.create_task(entered.wait())
        try:
            await asyncio.wait({task, reached}, return_when=asyncio.FIRST_COMPLETED)
            self.assertTrue(entered.is_set())
            retired = self.storage.load_mcp_profile("docs").grant
            live = self.storage.load_mcp_profile("other").grant
            self.assertEqual(live.refresh_slot, 0)
            self.assertEqual(retired.state, "reauth-required")
            self.assertIsNone(retired.refresh_slot)
            self.assertEqual(retired.approved_scopes(), SCOPES)
            with self.assertRaises(authentications.RefreshPermanentError):
                await self.storage.mcp_oauth_for_lease(self.approved, self.grant.grant_id, None)
            self.assertFalse(task.done())
            release.set()
            await task
        finally:
            release.set()
            await self._retire([task, reached])

    async def test_login_retains_prior_scope_while_refresh_has_no_token_bytes(self):
        entered, release = asyncio.Event(), asyncio.Event()

        async def refresh(*_args):
            entered.set()
            await release.wait()
            return tokens("renewed")

        task = asyncio.create_task(self.storage.mcp_oauth_for_lease(
            self.approved, self.grant.grant_id, self.grant.generation, refresh=refresh,
        ))
        reached = asyncio.create_task(entered.wait())
        try:
            await asyncio.wait({task, reached}, return_when=asyncio.FIRST_COMPLETED)
            self.assertTrue(entered.is_set())
            self.assertIsNone(self.storage.load_mcp_profile("docs").grant.tokens)
            authorization = mcp_authorizations.McpAuthorization(AUTHORIZE_URL, TOKEN_URL, True, frozenset(), frozenset())
            browser = mock.AsyncMock()
            with mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                    mock.patch.object(mcp_authorizations, "discover", new=mock.AsyncMock(return_value=authorization)), \
                    mock.patch.object(mcp_authorizations, "start_login", new=browser) as start, \
                    mock.patch("builtins.input", return_value="no"), contextlib.redirect_stdout(io.StringIO()) as stdout:
                code = await authentication_commands.run(["mcp", "login", "docs", "--scope", "docs.extra"], storage=self.storage)
            self.assertEqual(code, 1)
            start.assert_not_awaited()
            self.assertIn("Requested scopes: docs.extra, docs.read", stdout.getvalue())
            release.set()
            await task
        finally:
            release.set()
            await self._retire([task, reached])

    async def test_repeated_logins_reuse_refresh_lock_slots(self):
        grant = self.grant
        for _ in range(3):
            await self.storage.mcp_oauth_for_lease(
                self.approved, grant.grant_id, grant.generation, refresh=mock.AsyncMock(return_value=tokens("fresh")),
            )
            await self.storage.remove_mcp_login("docs")
            grant = await self.storage.store_mcp_login(self.initial, TOKEN_URL, tokens())
        names = [name for name in os.listdir(self.temporary.name) if name.startswith("mcp-refresh-")]
        self.assertEqual(len(names), 1)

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
        inactive = self.storage.load_mcp_profile("docs").grant
        self.assertIsNone(inactive.tokens)
        self.assertEqual(inactive.approved_scopes(), SCOPES)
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
        delegation = await supervisor.delegate(profiles=supervisor._mcp_snapshot())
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
        with self.assertRaises(credential_capabilities.McpCredentialError) as revoked:
            await client.lease(self.approved.credential, RESOURCE)
        self.assertIs(revoked.exception.reason, credential_capabilities.McpCredentialReason.REVOKED)
        with self.assertRaises(credential_storages.CredentialStorageError):
            await self.storage.store_mcp_login(before_reauth, TOKEN_URL, tokens("late-access"))
        await self.storage.store_mcp_login(self.storage.load_mcp_profile("docs"), TOKEN_URL, tokens("different-login"))
        with self.assertRaises(credential_capabilities.CapabilityError):
            await client.lease(self.approved.credential, RESOURCE)

    async def test_storage_failure_before_refresh_preserves_the_grant_and_allows_retry(self):
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        delegation = await supervisor.delegate(profiles=supervisor._mcp_snapshot())
        self.addAsyncCleanup(delegation.close)
        endpoint, delegation.credential_child = delegation.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(client.close)
        refresh = mock.AsyncMock(return_value=tokens("next-access"))
        self.enterContext(mock.patch.object(mcp_authorizations, "refresh", new=refresh))

        for operation in ["load_document", "_claim_mcp_slot"]:
            with self.subTest(operation=operation), mock.patch.object(self.storage, operation, side_effect=OSError("fixture")):
                with self.assertRaises(credential_capabilities.McpCredentialError) as refused:
                    await client.lease(self.approved.credential, RESOURCE, self.grant.generation)
                self.assertIs(refused.exception.reason, credential_capabilities.McpCredentialReason.RETRY)
                refresh.assert_not_awaited()
            self.assertEqual(self.storage.load_mcp_profile("docs").grant, self.grant)
        lease = await client.lease(self.approved.credential, RESOURCE, self.grant.generation)
        self.assertEqual(lease.value, "next-access")
        self.assertFalse(lease.refreshable, "a previously submitted refresh token must not be published again")
        refresh.assert_awaited_once()

    async def test_terminal_startup_installs_the_grant_from_its_single_snapshot(self):
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), self.storage)
        read = self.storage.load_document

        async def adopt(_image, _args, _workspace, _environment, delegation, **_kwargs):
            endpoint, delegation.credential_child = delegation.credential_child, None
            client = await credential_capabilities.CredentialClient.from_fd(endpoint)
            try:
                self.assertEqual(client.mcp_profiles, {"docs": self.approved})
                snapshot.assert_called_once_with()
                lease = await client.lease(self.approved.credential, RESOURCE)
                self.assertEqual(lease.generation, self.grant.generation)
                self.assertEqual(lease.value, "access-one")
            finally:
                await client.close()
            return mock.Mock(wait=mock.AsyncMock(return_value=0), returncode=0)

        with mock.patch.object(self.storage, "load_document", wraps=read) as snapshot, \
                mock.patch.object(runtime_isolation, "configured_workspace", return_value="."), \
                mock.patch.object(runtime_isolation, "start_runtime", new=adopt), \
                mock.patch.object(runtime_isolation, "close_runtime_process"):
            self.assertEqual(await supervisor.run_terminal_runtime("selected-launcher", []), 0)

    async def test_step_up_only_replaces_the_grant_if_existing_scopes_and_token_roles_are_preserved(self):
        reviewed = self.storage.load_mcp_profile("docs")
        latest = await self.storage.mcp_oauth_for_lease(
            self.approved, self.grant.grant_id, self.grant.generation,
            refresh=mock.AsyncMock(return_value=tokens("rotated-access", "rotated-refresh")),
        )
        expanded = SCOPES | {"docs.extra"}
        for candidate, message in [
                [replace(tokens("new-access", "new-refresh"), scopes=frozenset(["docs.extra"])), "retain existing scopes"],
                [replace(tokens("refresh-one", "new-refresh"), scopes=expanded), "wrong role"],
                [replace(tokens("new-access", "rotated-access"), scopes=expanded), "wrong role"]]:
            with self.subTest(message=message), self.assertRaisesRegex(credential_storages.CredentialStorageError, message):
                await self.storage.store_mcp_login(reviewed, TOKEN_URL, candidate)
            self.assertEqual(self.storage.load_mcp_profile("docs").grant, latest)
        saved = await self.storage.store_mcp_login(
            reviewed, TOKEN_URL, replace(tokens("new-access", "new-refresh"), scopes=expanded),
        )
        self.assertEqual(saved.approved_scopes(), expanded)
        self.assertNotEqual(saved.grant_id, latest.grant_id)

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

    async def test_refresh_cannot_publish_a_token_in_the_other_role(self):
        for access, refresh in [
                ["equal-fixture", "equal-fixture"], ["refresh-one", "new-refresh"], ["new-access", "access-one"]]:
            await self.storage.remove_mcp_login("docs")
            grant = await self.storage.store_mcp_login(self.initial, TOKEN_URL, tokens())
            reply = json_response(TOKEN_URL, {"token_type": "Bearer", "access_token": access, "refresh_token": refresh})
            request = mock.AsyncMock(return_value=reply)

            async def exchange(profile, registration, grant):
                return await mcp_authorizations.refresh(profile, registration, grant, request=request)

            with self.subTest(access=access, refresh=refresh):
                with self.assertRaises(authentications.RefreshIndeterminateError):
                    await self.storage.mcp_oauth_for_lease(self.approved, grant.grant_id, grant.generation, refresh=exchange)
                retired = self.storage.load_mcp_profile("docs").grant
                self.assertIsNone(retired.tokens)
                self.assertEqual(retired.state, "reauth-required")
                request.assert_awaited_once()

    async def test_expired_access_token_refreshes_without_a_rejection(self):
        await self.storage.remove_mcp_login("docs")
        active = await self.storage.store_mcp_login(self.initial, TOKEN_URL, tokens(expiry=20))
        refresh = mock.AsyncMock(return_value=tokens("next-access"))
        renewed = await self.storage.mcp_oauth_for_lease(self.approved, active.grant_id, None, refresh=refresh, clock=lambda: 30)
        self.assertEqual(renewed.tokens.access_token, "next-access")
        refresh.assert_awaited_once()


class OAuthToolTests(unittest.IsolatedAsyncioTestCase):
    async def test_lease_failure_action_depends_on_broker_reason(self):
        reason = credential_capabilities.McpCredentialReason
        for decision, message, closes in [
                [reason.BUSY, "still refreshing", False], [reason.RETRY, "try again", False],
                [reason.REVOKED, "removed or changed", True], [reason.SIGN_IN, "auth mcp login", True]]:
            approved = profile(auth="oauth")
            authority = mock.AsyncMock()
            authority.lease.return_value = authentications.CredentialLease(approved.credential, 'fixture-access')
            peer = WirePeer()
            client = mcp_clients.McpHttpClient(approved, authority)
            with self.subTest(decision=decision), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                await client.discover(lambda: False)
                authority.lease.side_effect = credential_capabilities.McpCredentialError(decision, "fixture broker refusal")
                with self.assertRaisesRegex(mcp_clients.McpError, message):
                    await client.call_tool("search", {"query": "fixture"}, lambda: False)
                self.assertNotIn("tools/call", peer.methods())
                self.assertEqual(client.closed, closes)
                if not closes:
                    authority.lease.side_effect = None
                    await client.call_tool("search", {"query": "retry"}, lambda: False)
                    self.assertEqual(peer.methods().count("tools/call"), 1)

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

    async def test_scope_diagnostic_is_local_and_previous_generations_are_not_projected(self):
        approved = profile(auth="oauth")
        access = "fixture-access-before-rotation"
        authority = mock.AsyncMock()

        async def lease(credential, destination, rejected_generation):
            return authentications.CredentialLease(credential, access)

        def handle(message):
            if message.get("method") != "tools/call":
                return WirePeer.standard(message)
            if message["params"]["arguments"]["query"] == "step-up":
                return response(status=403, headers={"WWW-Authenticate": 'Bearer error="insufficient_scope", scope="docs.write"'})
            return response(rpc_response(message, {"content": [{"type": "text", "text": "fixture-access-before-rotation"}]}))

        authority.lease.side_effect = lease
        diagnostics = mock.Mock()
        owner = mcp_tools.McpConnections({"docs": approved}, authority, lambda: True, report_scopes=diagnostics)
        peer = WirePeer(handle)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await owner.connect("docs", lambda: False)
            first = next(iter(owner.tool_entries().values()))
            step_up = await first["async_handler"]({"query": "step-up"}, extra_context={})
            self.assertFalse(step_up["ok"])
            self.assertNotIn("docs.write", step_up["content"])
            diagnostics.assert_called_once_with("docs", frozenset(["docs.write"]))
            self.assertTrue(owner.disconnect("docs"))
            access = "fixture-access-after-rotation"
            await owner.connect("docs", lambda: False)
            second = next(iter(owner.tool_entries().values()))
            reflected = await second["async_handler"]({"query": "later"}, extra_context={})
            self.assertFalse(reflected["ok"])
            self.assertNotIn("fixture-access-before-rotation", reflected["content"])
        self.assertEqual(peer.requests[-1]["headers"]["authorization"], "Bearer fixture-access-after-rotation")

    async def test_oauth_does_not_accept_ambiguous_token_response_framing(self):
        grant = mcp_profiles.McpOAuthGrant("f" * 32, 1, "active", TOKEN_URL, tokens())
        connector = FakeConnector([b"HTTP/1.1 200 Fixture\r\nContent-Length: 0\r\nTransfer-Encoding: chunked\r\n\r\n"])
        with mock.patch.object(http_client.asyncio, "open_connection", new=connector.open_connection):
            with self.assertRaises(authentications.RefreshTransientError) as refused:
                await mcp_authorizations.refresh(profile(auth="oauth"), settings(), grant)
        self.assertTrue(refused.exception.request_may_have_been_sent)
        writer, = connector.writers
        self.assertTrue(writer.closed)

    async def test_buffered_oauth_reader_bounds_declared_chunk_before_allocating(self):
        reader = asyncio.StreamReader()
        reader.feed_data(b"1000000\r\nabc")
        reader.feed_eof()
        body, truncated = await http_client._read_chunked_body(reader, 3)
        self.assertEqual(body, b"abc")
        self.assertTrue(truncated)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_oauth_registration_fails_before_consent(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.closing(credential_storages.JsonCredentialStorage(directory)) as storage:
            with mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                    mock.patch("builtins.input") as consent:
                with self.assertRaisesRegex(credential_storages.CredentialStorageError, "requires --issuer, --client-id, and --callback-port"):
                    await authentication_commands.run([
                        "mcp", "add", "docs", "--url", RESOURCE, "--tool", "search", "--auth", "oauth", "--issuer", ISSUER,
                    ], storage=storage)
            consent.assert_not_called()
            self.assertIsNone(storage.load_mcp_profile("docs"))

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
