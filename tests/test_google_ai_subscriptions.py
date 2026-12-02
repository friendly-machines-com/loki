import asyncio
import base64
import contextlib
import hashlib
import json
import tempfile
import time
import unittest
import urllib.parse
from unittest import mock

from loki_agent import authentications as auth
from loki_agent import credential_storages, credential_supervisors, es256_signatures, http_client, oauth_logins
from loki_agent import google_subscriptions as ultra
from loki_agent.credentials import CredentialStore
from loki_entrypoints import ROOT, child_environment, entrypoint


CLIENT_ID = "test-client.apps.googleusercontent.com"


def token_reply(data, *, status=200, nonce=None):
    headers = {"dpop-nonce": nonce} if nonce is not None else {}
    return http_client.HttpResponse(ultra.TOKEN_URL, status, "", headers, json.dumps(data).encode(), False)


def tokens():
    now = time.time()
    return auth.GoogleAITokenSet("synthetic-access", "synthetic-refresh", "synthetic-key", CLIENT_ID,
                                 ultra.QUOTA_SCOPE, now + 3600, now)


class GoogleAIAuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_command_wont_start_unapproved_login(self):
        with tempfile.TemporaryDirectory() as directory:
            process = await asyncio.create_subprocess_exec(
                entrypoint("loki"), "auth", "login", "google-ai-ultra", "--no-browser",
                cwd=ROOT, env=child_environment(XDG_CONFIG_HOME=directory, XDG_STATE_HOME=directory),
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await process.communicate()
        self.assertEqual(stdout, b"")
        self.assertIn(b"Google AI Ultra sign-in is not available yet", stderr)
        self.assertEqual(process.returncode, 2)

    async def test_configured_client_still_wont_start_without_a_signer(self):
        with mock.patch.object(ultra, "OAUTH_CLIENT_ID", CLIENT_ID), \
                mock.patch.object(oauth_logins, "_start_browser_login", new_callable=mock.AsyncMock) as listener:
            with self.assertRaisesRegex(oauth_logins.OAuthLoginError, "sign-in is not available"):
                await oauth_logins.start_google_ai_browser_login()
        listener.assert_not_awaited()

    async def test_loopback_code_exchange_binds_the_key_and_checks_pkce(self):
        request = mock.AsyncMock(return_value=token_reply({
            "access_token": "b", "refresh_token": "r", "token_type": "Bearer", "expires_in": 3600,
            "scope": ultra.QUOTA_SCOPE, "unrelated_field": {"new": 1},
        }, nonce="exchange-nonce"))
        with mock.patch.object(ultra, "OAUTH_CLIENT_ID", CLIENT_ID), \
                mock.patch.object(es256_signatures, "create_key", return_value="test-key"), \
                mock.patch.object(es256_signatures, "sign_dpop", return_value="test-proof") as proof:
            login = await oauth_logins.start_google_ai_browser_login(request=request)
            try:
                authorization_url = urllib.parse.urlsplit(login.authorization_url)
                query = urllib.parse.parse_qs(authorization_url.query)
                self.assertEqual(query["scope"], [ultra.QUOTA_SCOPE])
                self.assertEqual(query["access_type"], ["offline"])
                self.assertEqual(query["code_challenge_method"], ["S256"])
                redirect = urllib.parse.urlsplit(query["redirect_uri"][0])
                reader, writer = await asyncio.open_connection(redirect.hostname, redirect.port)
                try:
                    callback = urllib.parse.urlencode({"code": "one-time-code", "state": query["state"][0]})
                    writer.write(f"GET {redirect.path}?{callback} HTTP/1.1\r\nHost: {redirect.netloc}\r\n\r\n".encode())
                    await writer.drain()
                    self.assertIn(b"200 OK", await reader.readline())
                finally:
                    writer.close()
                    await writer.wait_closed()
                grant = await login.complete()
            finally:
                await login.aclose()
        self.assertEqual(grant.signing_key, "test-key")
        self.assertEqual(grant.nonce, "exchange-nonce")
        self.assertEqual(request.await_args.args, ("POST", ultra.TOKEN_URL))
        sent = request.await_args.kwargs
        form = urllib.parse.parse_qs(sent["body"].decode())
        expected = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"][0].encode()).digest()).decode().rstrip("=")
        self.assertEqual(query["code_challenge"], [expected])
        self.assertEqual(form["redirect_uri"], query["redirect_uri"])
        self.assertEqual(sent["headers_in"]["DPoP"], "test-proof")
        self.assertEqual(proof.call_args.args[0], "test-key")
        jti = base64.urlsafe_b64encode(hashlib.sha256(b"one-time-code").digest()).decode().rstrip("=")
        self.assertEqual(proof.call_args.args[1]["jti"], jti)

    async def test_refresh_reuses_bound_key_and_retries_only_the_nonce_rejection(self):
        request = mock.AsyncMock(side_effect=[
            token_reply({"error": "use_dpop_nonce"}, status=400, nonce="new-nonce"),
            token_reply({"access_token": "replacement", "expires_in": 1800, "token_type": "Bearer"}),
        ])
        old = tokens()
        with mock.patch.object(ultra, "OAUTH_CLIENT_ID", CLIENT_ID), \
                mock.patch.object(es256_signatures, "sign_dpop", return_value="test-proof") as sign:
            new = await auth.rotate_google_ai_tokens(old, request=request)
        self.assertEqual(new.refresh_token, old.refresh_token)
        self.assertEqual(new.signing_key, old.signing_key)
        self.assertEqual(new.nonce, "new-nonce")
        first, second = sign.call_args_list
        self.assertEqual(first.args[0], second.args[0])
        self.assertNotEqual(first.args[1]["jti"], second.args[1]["jti"])
        self.assertNotIn("nonce", first.args[1])
        self.assertEqual(second.args[1]["nonce"], "new-nonce")
        self.assertEqual(second.args[1]["htu"], ultra.TOKEN_URL)
        self.assertTrue(all(call.kwargs["retry_max_attempts"] == 1 for call in request.await_args_list))

    async def test_ambiguous_delivery_is_not_replayed(self):
        failure = auth.RefreshTransientError("interrupted", request_may_have_been_sent=True)
        request = mock.AsyncMock(side_effect=failure)
        with mock.patch.object(ultra, "OAUTH_CLIENT_ID", CLIENT_ID), \
                mock.patch.object(es256_signatures, "sign_dpop", return_value="test-proof"):
            with self.assertRaises(auth.RefreshTransientError) as caught:
                await auth.rotate_google_ai_tokens(tokens(), request=request)
        self.assertTrue(caught.exception.request_may_have_been_sent)
        request.assert_awaited_once()

    async def test_durable_refresh_cannot_undo_logout(self):
        entered, release = asyncio.Event(), asyncio.Event()
        with tempfile.TemporaryDirectory() as directory:
            storage = credential_storages.JsonCredentialStorage(directory)
            try:
                grant = (await storage.store_google_ai_login(tokens())).tokens

                async def rotate(current):
                    self.assertEqual(current.signing_key, grant.signing_key)
                    entered.set()
                    await release.wait()
                    return current

                task = asyncio.create_task(storage.rotate_google_ai_subscription(grant, rotate))
                try:
                    await entered.wait()
                    self.assertEqual(storage.load_google_ai_subscription().state, "refreshing")
                    record = storage.load_document()["credentials"][auth.CredentialRef.google_ai_ultra().encode()]
                    self.assertNotIn("signing_key", record)
                    self.assertNotIn("refresh_token", record)
                    self.assertTrue(await storage.remove_google_ai_subscription())
                    release.set()
                    with self.assertRaises(auth.RefreshPermanentError):
                        await task
                    self.assertIsNone(storage.load_google_ai_subscription())
                finally:
                    if not task.done():
                        task.cancel()
                        await asyncio.gather(task, return_exceptions=True)
            finally:
                storage.close()

    async def test_supervisor_only_leases_bearer_to_exact_quota_url(self):
        with tempfile.TemporaryDirectory() as directory, \
                contextlib.closing(credential_storages.JsonCredentialStorage(directory)) as storage:
            with mock.patch.object(ultra, "OAUTH_CLIENT_ID", CLIENT_ID):
                await storage.store_google_ai_login(tokens())
                supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), storage)
                ref = auth.CredentialRef.google_ai_ultra()
                lease = await supervisor.broker.lease(ref, ultra.QUOTA_URL)
                self.assertEqual(lease.value, "synthetic-access")
                self.assertNotIn("synthetic-refresh", json.dumps(lease.to_wire()))
                self.assertNotIn("synthetic-key", json.dumps(lease.to_wire()))
                with self.assertRaises(auth.CredentialUnavailable):
                    await supervisor.broker.approve_destinations(ref, [ultra.TOKEN_URL])
                with self.assertRaises(auth.CredentialUnavailable):
                    await supervisor.broker.lease(ref, ultra.QUOTA_URL + "?alt=sse")
