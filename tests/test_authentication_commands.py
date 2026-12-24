import asyncio
import base64
import hashlib
import http.client
import json
import logging
import threading
import time
import urllib.parse
import contextlib
import io
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from loki_entrypoints import ROOT, child_environment, configure_container, entrypoint
from process_lifecycle_fixtures import ProcessResources, observe_fixture, running_fixture_task

from loki_agent import authentication_commands
from loki_agent import authentications
from loki_agent import credential_storages
from loki_agent import formats, paths, savefiles
from loki_agent import credential_supervisors, http_client, oauth_logins
from loki_agent.credentials import CredentialStore
from test_oauth_logins import jwt, response


@contextlib.contextmanager
def separate_asyncio_diagnostics():
    """Keep reactor diagnostics visible, separate from application stderr."""
    logger = logging.getLogger('asyncio')
    handler = logging.StreamHandler(sys.__stderr__)
    previous = logger.propagate
    logger.addHandler(handler)
    logger.propagate = False
    try:
        yield
    finally:
        logger.propagate = previous
        logger.removeHandler(handler)
        handler.close()


def tokens():
    return authentications.OpenAITokenSet(
        access_token="access-secret",
        refresh_token="refresh-secret",
        id_token="id-secret",
        account_id="account",
        expires_at=10**12,
        last_refresh=100,
    )


class AuthenticationCommandTests(unittest.IsolatedAsyncioTestCase):
    maxDiff = None

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.storage = credential_storages.JsonCredentialStorage(
            os.path.join(self.temporary.name, "credentials"))
        self.addCleanup(self.storage.close)

    async def test_reactor_diagnostics_stay_visible_outside_command_stderr(self):
        runner, command = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, '__stderr__', runner), separate_asyncio_diagnostics(), \
                contextlib.redirect_stderr(command):
            logging.getLogger('asyncio').warning('synthetic reactor diagnostic')
            print('command error', file=sys.stderr)
        self.assertIn('synthetic reactor diagnostic', runner.getvalue())
        self.assertEqual(command.getvalue(), 'command error\n')

    async def test_browser_command_through_durable_subscription_lifecycle(self):
        # The callback is real loopback HTTP; system CA loading is not part of
        # this browser/OAuth journey, even on a host with certificates installed.
        with mock.patch('ssl.SSLContext.load_default_certs', side_effect=AssertionError(
                'loopback callback must not load system certificates')):
            await self._subscription_workflow(device=False)

    async def test_device_command_through_durable_subscription_lifecycle(self):
        await self._subscription_workflow(device=True)

    async def _subscription_workflow(self, *, device):
        output, errors = io.StringIO(), io.StringIO()
        access = jwt({"exp": int(time.time()) + 3600, "nonce": "access-secret"})
        identity = jwt({"https://api.openai.com/auth": {
            "chatgpt_account_id": "account", "chatgpt_account_is_fedramp": True}})
        query = {}
        requests = []
        callback_answers = []
        loop_thread = threading.get_ident()
        poll_times = []
        refresh_started, release_refresh = asyncio.Event(), asyncio.Event()

        def challenge(verifier):
            # Independent oracle: never call the production PKCE helper.
            return base64.urlsafe_b64encode(hashlib.sha256(
                verifier.encode("ascii")).digest()).rstrip(b"=").decode("ascii")

        def browser(url, *, new):
            self.assertNotEqual(threading.get_ident(), loop_thread)
            self.assertEqual(new, 2)
            query.update(urllib.parse.parse_qs(urllib.parse.urlsplit(url).query))
            for key, value in {
                    "response_type": "code", "scope": oauth_logins.OPENAI_OAUTH_SCOPE,
                    "code_challenge_method": "S256",
                    "codex_cli_simplified_flow": "true",
                    "id_token_add_organizations": "true",
                    "originator": authentications.OPENAI_ORIGINATOR}.items():
                self.assertEqual(query[key], [value])
            self.assertIsNone(self.storage.load_openai_subscription())
            redirect = urllib.parse.urlsplit(query["redirect_uri"][0])
            self.assertEqual(redirect.scheme, 'http')
            self.assertIn(redirect.hostname, ['localhost', '127.0.0.1'])
            target = redirect.path + "?" + urllib.parse.urlencode({
                "code": "authorization-secret", "state": query["state"][0]})
            # Keep the real callback exchange without urllib's default opener,
            # which eagerly creates an HTTPS handler even for plain HTTP URLs.
            with contextlib.closing(http.client.HTTPConnection(
                    redirect.hostname, redirect.port)) as connection:
                connection.request('GET', target)
                with connection.getresponse() as answer:
                    callback_answers.append((answer.status, answer.read()))
            return True

        async def request(method, url, **kwargs):
            requests.append(url)
            self.assertEqual(method, "POST")
            self.assertEqual(kwargs["retry_max_attempts"], 1)
            content_type = kwargs["headers_in"]["Content-Type"]
            if content_type == "application/json":
                body = json.loads(kwargs["body"])
            else:
                self.assertEqual(content_type, "application/x-www-form-urlencoded")
                body = {k: v[0] for k, v in urllib.parse.parse_qs(
                    kwargs["body"].decode("ascii")).items()}
            self.assertEqual(body.get("client_id", authentications.OPENAI_OAUTH_CLIENT_ID),
                             authentications.OPENAI_OAUTH_CLIENT_ID)
            if body.get("grant_type") == "refresh_token":
                self.assertEqual(body["refresh_token"], "refresh-secret")
                self.assertEqual(self.storage.load_openai_subscription().state,
                                 "refreshing")
                refresh_started.set()
                await release_refresh.wait()
                return response(url, 200, {"access_token": "access-rotated-secret",
                                           "refresh_token": "refresh-rotated-secret",
                                           "id_token": identity})
            self.assertIsNone(self.storage.load_openai_subscription())
            if url == oauth_logins.OPENAI_DEVICE_USER_CODE_URL:
                return response(url, 200, {"device_auth_id": "device-secret",
                                           "user_code": "ABCD-EFGH", "interval": "1"})
            if url == oauth_logins.OPENAI_DEVICE_POLL_URL:
                self.assertEqual(body, {"device_auth_id": "device-secret",
                                        "user_code": "ABCD-EFGH"})
                self.assertIn("ABCD-EFGH", output.getvalue())
                self.assertIn(oauth_logins.OPENAI_DEVICE_VERIFICATION_URL,
                              output.getvalue())
                poll_times.append(asyncio.get_running_loop().time())
                if len(poll_times) == 1:
                    return response(url, 403, {})
                return response(url, 200, {"authorization_code": "authorization-secret",
                                           "code_verifier": "device-verifier-secret",
                                           "code_challenge": challenge("device-verifier-secret")})
            self.assertEqual(url, oauth_logins.OPENAI_TOKEN_URL)
            self.assertEqual(body["grant_type"], "authorization_code")
            self.assertEqual(body["code"], "authorization-secret")
            if device:
                self.assertEqual(body["redirect_uri"], oauth_logins.OPENAI_DEVICE_REDIRECT_URL)
                self.assertEqual(body["code_verifier"], "device-verifier-secret")
            else:
                self.assertEqual(body["redirect_uri"], query["redirect_uri"][0])
                self.assertEqual(challenge(body["code_verifier"]),
                                 query["code_challenge"][0])
                self.assertGreaterEqual(len(body["code_verifier"]), 43)
            return response(url, 200, {"access_token": access,
                                       "refresh_token": "refresh-secret", "id_token": identity})

        with mock.patch.object(http_client, "async_http_request", new=request), \
                mock.patch.object(authentication_commands.webbrowser, "open",
                                  side_effect=browser) as launcher, \
                separate_asyncio_diagnostics(), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            args = ["login", "openai"] + (["--device-code"] if device else [])
            self.assertEqual(await authentication_commands.run(args, storage=self.storage), 0)
            if device:
                launcher.assert_not_called()
                self.assertEqual(len(poll_times), 2)
                self.assertGreaterEqual(poll_times[1] - poll_times[0], 1)
                self.assertEqual(requests, [
                    oauth_logins.OPENAI_DEVICE_USER_CODE_URL,
                    oauth_logins.OPENAI_DEVICE_POLL_URL,
                    oauth_logins.OPENAI_DEVICE_POLL_URL,
                    oauth_logins.OPENAI_TOKEN_URL])
            else:
                launcher.assert_called_once()
                self.assertEqual(callback_answers[0][0], 200)
                redirect = urllib.parse.urlsplit(query["redirect_uri"][0])
                with self.assertRaises(OSError):
                    await asyncio.open_connection("127.0.0.1", redirect.port)
                self.assertEqual(requests, [oauth_logins.OPENAI_TOKEN_URL])
            stored = self.storage.load_openai_subscription()
            self.assertEqual(stored.state, "active")
            self.assertEqual(stored.tokens.access_token, access)
            self.assertEqual(stored.tokens.refresh_token, "refresh-secret")
            self.assertEqual(stored.tokens.id_token, identity)
            self.assertEqual(stored.tokens.account_id, "account")
            self.assertTrue(stored.tokens.fedramp)
            from loki_agent import private_files
            for path in [self.storage.directory, self.storage.file_path]:
                self.assertFalse(private_files.describe_path(path).group_or_other_access)
            self.assertFalse(any(name.startswith(".tokens.json.")
                                 for name in os.listdir(self.storage.directory)))
            self.assertNotIn(access, repr(stored.tokens))
            reopened = self.enterContext(contextlib.closing(
                credential_storages.JsonCredentialStorage(self.storage.directory)))
            supervisor = credential_supervisors.CredentialSupervisor(CredentialStore({}), reopened)
            ref = authentications.CredentialRef.openai_subscription()
            spec = authentications.AuthSpec(
                ref, scheme="openai-subscription",
                authorized_urls=authentications.OPENAI_CHATGPT_CODEX_URLS)
            url = authentications.OPENAI_CHATGPT_RESPONSES_URL
            headers, lease = await authentications.authorized_request_headers(supervisor.broker, spec, url)
            self.assertEqual(headers["Authorization"], "Bearer " + access)
            with self.assertRaises(authentications.CredentialUnavailable):
                await authentications.authorized_request_headers(supervisor.broker, spec,
                                                                 "https://evil.invalid/")
            async with contextlib.AsyncExitStack() as actors:
                tasks = [await actors.enter_async_context(running_fixture_task(authentications.authorized_request_headers(
                    supervisor.broker, spec, url, rejected_generation=lease.generation)))]
                try:
                    await observe_fixture(refresh_started.wait(), tasks[0])
                    tasks.append(await actors.enter_async_context(running_fixture_task(authentications.authorized_request_headers(
                        supervisor.broker, spec, url, rejected_generation=lease.generation))))
                    try:
                        # Start actor two only after real refresh readiness, then
                        # observe both owners while the refresh remains held.
                        await observe_fixture(refresh_started.wait(), *tasks)
                    finally:
                        release_refresh.set()
                    rotated = await asyncio.gather(*tasks)
                    self.assertEqual([h["Authorization"] for h, _ in rotated],
                                     ["Bearer access-rotated-secret"] * 2)
                    self.assertEqual(requests.count(authentications.OPENAI_REFRESH_URL), 2)
                    durable = self.enterContext(contextlib.closing(
                        credential_storages.JsonCredentialStorage(self.storage.directory)))
                    self.assertEqual(durable.load_openai_subscription().tokens.refresh_token,
                                     "refresh-rotated-secret")
                    restarted = credential_supervisors.CredentialSupervisor(CredentialStore({}), durable)
                    self.assertEqual((await restarted.broker.lease(ref, destination=url)).value, "access-rotated-secret")
                    revision = durable.load_document()["revision"]
                    self.assertEqual(await authentication_commands.run(["status", "openai"], storage=durable), 0)
                    self.assertEqual(await authentication_commands.run(["logout", "openai"], storage=durable), 0)
                    self.assertEqual(await authentication_commands.run(["logout", "openai"], storage=durable), 0)
                    self.assertEqual(await authentication_commands.run(["status", "openai"], storage=durable), 1)
                    self.assertGreater(durable.load_document()["revision"], revision)
                    self.assertEqual(durable.load_document()["credentials"], {})
                    logged_out = credential_supervisors.CredentialSupervisor(
                        CredentialStore({}), self.enterContext(contextlib.closing(
                            credential_storages.JsonCredentialStorage(self.storage.directory))))
                    self.assertFalse(logged_out.inventory.has_ref(ref))
                    with self.assertRaises(authentications.CredentialUnavailable):
                        await logged_out.broker.lease(ref, destination=url)
                finally:
                    release_refresh.set()
        self.assertEqual(errors.getvalue(), "Waiting for OpenAI authorization...\n")
        self.assertNotIn("Waiting for", output.getvalue())
        self.assertIn("Logged in: OpenAI ChatGPT subscription", output.getvalue())
        for secret in [access, identity, "refresh-secret", "access-rotated-secret",
                       "refresh-rotated-secret", "device-secret", "authorization-secret"]:
            self.assertNotIn(secret, output.getvalue())

    async def test_failed_login_preserves_previous_credential(self):
        await self._interrupted_browser(cancel=False)

    async def test_cancelled_login_preserves_previous_credential(self):
        await self._interrupted_browser(cancel=True)

    async def test_browser_readiness_observes_login_startup_failure(self):
        failure = mock.AsyncMock(side_effect=RuntimeError('login failed before URL publication'))
        with mock.patch.object(authentication_commands, 'run', new=failure):
            with self.assertRaisesRegex(RuntimeError, 'login failed before URL publication'):
                await self._interrupted_browser(cancel=True)

    async def _interrupted_browser(self, *, cancel):
        previous = tokens()
        await self.storage.store_openai_login(previous)
        ready = asyncio.Event()

        class Output(io.StringIO):
            def write(inner_self, text):
                result = super().write(text)
                if text.startswith(oauth_logins.OPENAI_AUTHORIZE_URL):
                    ready.set()
                return result

        output = Output()
        with contextlib.redirect_stdout(output):
            task = asyncio.create_task(authentication_commands.run(
                ["login", "openai", "--no-browser"], storage=self.storage))
            try:
                await observe_fixture(ready.wait(), task)
                url = next(line for line in output.getvalue().splitlines()
                           if line.startswith(oauth_logins.OPENAI_AUTHORIZE_URL))
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
                redirect = urllib.parse.urlsplit(query["redirect_uri"][0])
                if cancel:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    reader, writer = await asyncio.open_connection("127.0.0.1", redirect.port)
                    target = "/auth/callback?" + urllib.parse.urlencode({
                        "state": query["state"][0], "error": "access_denied"})
                    try:
                        writer.write(f"GET {target} HTTP/1.1\r\n\r\n".encode("ascii"))
                        await writer.drain()
                        self.assertIn(b"400 Bad Request", await reader.read())
                    finally:
                        writer.close()
                        await writer.wait_closed()
                    with self.assertRaisesRegex(oauth_logins.OAuthLoginError, "declined"):
                        await task
                with self.assertRaises(OSError):
                    await asyncio.open_connection("127.0.0.1", redirect.port)
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
        self.assertEqual(self.storage.load_openai_subscription().tokens,
                         previous.normalized())

    async def test_status_reports_interrupted_refresh(self):
        await self.storage.store_openai_login(tokens())

        async def refresh(_value):
            raise authentications.RefreshTransientError(
                "ambiguous", request_may_have_been_sent=True)

        with self.assertRaises(
                authentications.RefreshTransientError):
            await self.storage.rotate_openai_subscription(
                tokens().normalized(), refresh=refresh)

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status = await authentication_commands.run(
                ["status"], storage=self.storage)

        self.assertEqual(status, 1)
        self.assertIn("login required", output.getvalue())


class AuthenticationEntrypointTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux mount isolation')
    def test_missing_credential_directory_descriptor_refuses_real_runtime_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            owner_read, owner_write = os.pipe()
            capability_parent, capability_child = socket.socketpair()
            # EOF makes a regression fail rather than hang in the later
            # capability handshake. Correct startup refuses before reaching it.
            capability_parent.close()
            try:
                process = subprocess.run(
                    [entrypoint('loki'), '--runtime',
                     '--session-owner-fd', str(owner_read),
                     '--credential-capability-fd', str(capability_child.fileno()),
                     '--', '--headless'],
                    pass_fds=[owner_read, capability_child.fileno()],
                    cwd=directory,
                    env=child_environment(
                        PATH=os.environ.get('PATH', ''), HOME=directory,
                        XDG_CONFIG_HOME=os.path.join(directory, 'config'),
                        XDG_STATE_HOME=os.path.join(directory, 'state')),
                    capture_output=True, text=True,
                )
            finally:
                os.close(owner_read)
                os.close(owner_write)
                capability_child.close()
            self.assertEqual(process.returncode, 2, process.stderr)
            self.assertEqual(process.stdout, '')
            self.assertIn(
                'Security initialization error: credential protection is unavailable',
                process.stderr)
            self.assertFalse(os.path.exists(os.path.join(directory, '.loki')))

    @unittest.skipUnless(os.name == 'posix', 'POSIX home-based locations')
    def test_missing_or_empty_home_accepts_explicit_locations(self):
        for home in [None, '']:
            for frontend in ['loki', 'loki-acp']:
                with self.subTest(home=home, frontend=frontend), \
                        tempfile.TemporaryDirectory() as directory:
                    environment = child_environment(
                        PATH=os.environ.get('PATH', ''),
                        XDG_CONFIG_HOME=os.path.join(directory, 'config'),
                        XDG_STATE_HOME=os.path.join(directory, 'state'),
                        LOKI_PROVIDER='dummy', LOKI_API_BASE='http://dummy.invalid/v1',
                        LOKI_MODEL='dummy')
                    if home is not None:
                        environment['HOME'] = home
                    command = [entrypoint(frontend)]
                    if frontend == 'loki':
                        command.extend(['--headless', '--prompt', 'home check'])
                    process = subprocess.run(
                        command, cwd=directory, env=environment,
                        input='', capture_output=True, text=True)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    if frontend == 'loki-acp':
                        self.assertEqual(process.stdout, '')
                    self.assertNotIn('Traceback', process.stderr)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux mount isolation')
    def test_invalid_startup_authority_refuses_both_real_entrypoints(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as regular:
            owner_read, owner_write = os.pipe()
            parent, child = socket.socketpair()
            parent.close()
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                for frontend in ['loki', 'loki-acp']:
                    for problem in ['missing', 'closed', 'reserved', 'malformed', 'regular', 'duplicate']:
                        with self.subTest(frontend=frontend, problem=problem):
                            command = [entrypoint(frontend),
                                       '--runtime' if frontend == 'loki' else '--worker',
                                       '--session-owner-fd', str(owner_read),
                                       '--credential-capability-fd', str(child.fileno())]
                            inherited = [owner_read, child.fileno()]
                            expected = 'credential protection is unavailable'
                            if problem != 'missing':
                                value = {'closed': str(2**31 - 1), 'reserved': '1',
                                         'malformed': 'not-a-reference',
                                         'regular': str(regular.fileno()),
                                         'duplicate': str(directory_fd)}[problem]
                                command.extend(['--credential-directory-fd', value])
                                if problem == 'closed':
                                    expected = 'credential location is unavailable'
                                elif problem == 'regular':
                                    inherited.append(regular.fileno())
                                    expected = 'credential location is not a directory'
                                elif problem == 'duplicate':
                                    inherited.append(directory_fd)
                                    command.extend(['--credential-directory-fd', value])
                            if frontend == 'loki':
                                command.extend(['--', '--headless'])
                            process = subprocess.run(
                                command, pass_fds=inherited, cwd=directory,
                                env=child_environment(PATH=os.environ.get('PATH', ''),
                                                      HOME=directory, XDG_CONFIG_HOME=directory,
                                                      XDG_STATE_HOME=directory),
                                capture_output=True, text=True)
                            self.assertEqual(process.returncode, 2, process.stderr)
                            self.assertEqual(process.stdout, '')
                            self.assertIn(expected, process.stderr)
                            self.assertNotIn('descriptor', process.stderr)
                            self.assertEqual(os.listdir(directory), [])
                            os.fstat(directory_fd)
            finally:
                os.close(directory_fd)
                os.close(owner_read)
                os.close(owner_write)
                child.close()

    @unittest.skipUnless(os.name == 'posix', 'POSIX standard-stream inheritance')
    def test_headless_startup_preserves_closed_output_streams(self):
        wrapper = r'''
import json,os,sys
for fd in json.loads(sys.argv[2]):
    os.close(fd)
os.execve(sys.argv[1], [sys.argv[1], '--headless', '--prompt', 'startup check'], os.environ)
'''
        for closed in [[], [1], [2], [1, 2]]:
            with self.subTest(closed=closed), \
                    tempfile.TemporaryDirectory() as home, \
                    tempfile.TemporaryDirectory() as state, \
                    tempfile.TemporaryDirectory() as workspace:
                environment = child_environment(
                    PATH=os.environ.get('PATH', ''), HOME=home,
                    XDG_CONFIG_HOME=home, XDG_STATE_HOME=state,
                    LOKI_PROVIDER='dummy', LOKI_API_BASE='http://dummy.invalid/v1',
                    LOKI_MODEL='dummy', LOKI_DUMMY_REPLY='closed-stream startup completed')
                storage = credential_storages.JsonCredentialStorage(
                    paths.credential_directory(environment))
                try:
                    original = tokens()
                    asyncio.run(storage.store_openai_login(original))
                    process = subprocess.run(
                        [sys.executable, '-c', wrapper, entrypoint('loki'), json.dumps(closed)],
                        stdin=subprocess.DEVNULL, capture_output=True,
                        cwd=workspace, env=environment, text=True)
                    self.assertEqual(process.returncode, 0, process.stderr)
                    if 1 not in closed:
                        self.assertIn('closed-stream startup completed', process.stdout)
                    self.assertEqual(storage.load_openai_subscription().tokens,
                                     original.normalized())
                finally:
                    storage.close()

    @unittest.skipUnless(os.name == 'posix', 'POSIX standard-stream inheritance')
    def test_runtime_does_not_inherit_resources_reusing_absent_output_streams(self):
        # A trusted import can open an inheritable resource in a closed stdio
        # slot. Simulate that independently of interpreter-specific importers,
        # then use the real supervisor and sanctioned runtime executable.
        probe = r'''
import asyncio, json, os, sys
from loki_agent.credential_storages import JsonCredentialStorage
from loki_agent.credential_supervisors import CredentialSupervisor
from loki_agent.credentials import CredentialStore
launcher, workspace, resource_path, report_path = sys.argv[1:5]
closed = json.loads(sys.argv[5])
resource = os.open(resource_path, os.O_RDONLY)
original = os.fstat(resource)
for fd in closed:
    setattr(sys, {1: 'stdout', 2: 'stderr'}[fd], None)
    os.dup2(resource, fd, inheritable=True)
os.chdir(workspace)
storage = JsonCredentialStorage()
try:
    supervisor = CredentialSupervisor(CredentialStore(dict(os.environ)), storage)
    status = asyncio.run(supervisor.run_terminal_runtime(
        launcher, ['--headless', '--prompt', 'startup check']))
    retained = []
    for fd in closed:
        current = os.fstat(fd)
        retained.append(current.st_dev == original.st_dev
                        and current.st_ino == original.st_ino)
    with open(report_path, 'w', encoding='utf-8') as stream:
        json.dump({'retained': retained}, stream)
finally:
    storage.close()
    os.close(resource)
raise SystemExit(status)
'''
        for closed in [[], [1], [2], [1, 2]]:
            with self.subTest(closed=closed), tempfile.TemporaryDirectory() as directory:
                workspace = directory + '/workspace'
                os.mkdir(workspace)
                resource = directory + '/import-resource'
                report = directory + '/report.json'
                with open(resource, 'w', encoding='utf-8') as stream:
                    stream.write('not a child output stream')
                process = subprocess.run(
                    [sys.executable, '-c', probe, entrypoint('loki'), workspace,
                     resource, report, json.dumps(closed)],
                    cwd=ROOT,
                    env=child_environment(
                        PATH=os.environ.get('PATH', ''), HOME=directory,
                        XDG_CONFIG_HOME=directory + '/config',
                        XDG_STATE_HOME=directory + '/state',
                        LOKI_PROVIDER='dummy', LOKI_API_BASE='http://dummy.invalid/v1',
                        LOKI_MODEL='dummy', LOKI_DUMMY_REPLY='reused-stream startup completed'),
                    stdin=subprocess.DEVNULL, capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stderr)
                if 1 not in closed:
                    self.assertIn('reused-stream startup completed', process.stdout)
                with open(report, encoding='utf-8') as stream:
                    self.assertEqual(json.load(stream)['retained'], [True for _ in closed])
                with open(resource, encoding='utf-8') as stream:
                    self.assertEqual(stream.read(), 'not a child output stream')

    @unittest.skipUnless(sys.platform.startswith('linux'), 'requires Linux mount isolation')
    def test_late_login_stays_hidden_from_live_runtime_and_tool(self):
        async def exercise(directory):
            workspace = os.path.join(directory, 'workspace')
            os.mkdir(workspace)
            credential_directory = os.path.join(directory, 'config', 'loki', 'credentials')
            token_path = os.path.join(credential_directory, paths.CREDENTIAL_FILE_NAME)
            self.assertFalse(os.path.exists(credential_directory))
            storage = None
            connected = asyncio.get_running_loop().create_future()

            def accept(reader, writer):
                connected.set_result((reader, writer))

            address = os.path.join(workspace, 'control.sock')
            # The Bash child cannot proceed until the outside process has
            # published credentials, so denial cannot pass merely because the
            # token file did not exist when the tool tried to read it.
            probe = r'''
import socket, sys
connection = socket.socket(socket.AF_UNIX)
connection.connect(sys.argv[1])
connection.sendall(b'ready\n')
assert connection.recv(1) == b'g'
try:
    with open(sys.argv[2], 'rb') as stream:
        stream.read()
except (FileNotFoundError, PermissionError):
    connection.sendall(b'hidden\n')
else:
    connection.sendall(b'EXPOSED\n')
connection.close()
'''
            command = shlex.join([
                sys.executable, '-c', 'exec(' + repr(probe) + ')',
                address, token_path])
            environment = child_environment(
                PATH=os.environ.get('PATH', ''), HOME=directory,
                XDG_CONFIG_HOME=os.path.join(directory, 'config'),
                XDG_STATE_HOME=os.path.join(directory, 'state'),
                LOKI_PROVIDER='dummy', LOKI_API_BASE='http://dummy.invalid/v1',
                LOKI_MODEL='dummy', LOKI_DUMMY_TOOL_CALL=json.dumps({
                    'name': 'Read', 'arguments': {'file_path': token_path}}))
            process = None
            resources = None
            status_resources = None
            output = None
            writer = None
            server = await asyncio.start_unix_server(accept, path=address)
            try:
                process = await asyncio.create_subprocess_exec(
                    entrypoint('loki'), '--dangerously-skip-permissions',
                    stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, cwd=workspace, env=environment)
                resources = ProcessResources(process)
                output = asyncio.create_task(process.communicate(
                    f'!{command}\n/quit\n'.encode()))
                done, _pending = await asyncio.wait(
                    [connected, output], return_when=asyncio.FIRST_COMPLETED)
                if connected not in done:
                    stdout, stderr = await output
                    self.fail(f'Runtime exited before readiness: {stdout!r} {stderr!r}')
                reader, writer = await connected
                self.assertEqual(await reader.readline(), b'ready\n')
                self.assertTrue(os.path.isdir(credential_directory))
                self.assertFalse(os.path.exists(token_path))
                storage = credential_storages.JsonCredentialStorage(credential_directory)
                late_tokens = authentications.OpenAITokenSet(
                    access_token='late-access-secret', refresh_token='late-refresh-secret',
                    id_token='late-id-secret', account_id='account',
                    expires_at=10**12, last_refresh=100)
                # This is the durable publication used by auth login, executed
                # outside the still-running runtime's mount namespace.
                await storage.store_openai_login(late_tokens)
                self.assertEqual(storage.load_openai_subscription().tokens, late_tokens)
                status = await asyncio.create_subprocess_exec(
                    entrypoint('loki'), 'auth', 'status', 'openai',
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    cwd=workspace, env=environment)
                status_resources = ProcessResources(status)
                status_out, status_err = await status.communicate()
                # communicate() may observe returncode before the queued
                # process-exited/connection-lost transport callbacks run.
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(status.returncode, 0, status_err)
                status_resources.assert_released(self)
                self.assertIn(b'logged in', status_out)
                writer.write(b'g')
                await writer.drain()
                self.assertEqual(await reader.readline(), b'hidden\n')
                stdout, stderr = await output
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                self.assertEqual(process.returncode, 0, stderr)
                resources.assert_released(self)
                for secret in [late_tokens.access_token, late_tokens.refresh_token, late_tokens.id_token]:
                    self.assertNotIn(secret.encode(), stdout + stderr)
                logs = savefiles.chat_log_entries(os.path.join(workspace, '.loki', 'chats'))
                self.assertEqual(len(logs), 1)
                with open(logs[0].path, encoding='utf-8') as stream:
                    transcript, _todos, _state, _toolsets = savefiles.read_chat_log(stream)
                results = [item for item in transcript if item.get('type') == 'tool_result']
                self.assertEqual(len(results), 1)
                self.assertEqual(results[0]['call_id'], 'dummy-tool-call')
                self.assertRegex(formats.item_text(results[0]), r'Permission denied|not found')
                self.assertNotIn(late_tokens.access_token, json.dumps(transcript))
            finally:
                async def peer_closed():
                    with contextlib.suppress(ConnectionError):
                        await writer.wait_closed()

                # Revoke admission/peer input, retire both real producers, then
                # join output and streams. One failed release cannot skip any
                # other owner; storage outlives every asynchronous backstop.
                async with contextlib.AsyncExitStack() as cleanup:
                    if storage is not None:
                        cleanup.callback(storage.close)
                    cleanup.push_async_callback(server.wait_closed)
                    if writer is not None:
                        cleanup.push_async_callback(peer_closed)
                    if output is not None:
                        cleanup.push_async_callback(lambda: output)
                    if resources is not None:
                        cleanup.push_async_callback(resources.cleanup)
                    if status_resources is not None:
                        cleanup.push_async_callback(status_resources.cleanup)
                    if writer is not None:
                        cleanup.callback(writer.close)
                    cleanup.callback(server.close)

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(directory))

    def test_dummy_frontend_startup_compatibility_not_subscription_consumption(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_home = os.path.join(temporary, "config")
            with contextlib.closing(credential_storages.JsonCredentialStorage(
                os.path.join(
                    config_home, "loki", "credentials"))) as storage:
                asyncio.run(storage.store_openai_login(tokens()))
                environment = dict(os.environ)
                environment.update({
                    "HOME": temporary,
                    "XDG_CONFIG_HOME": config_home,
                    "XDG_STATE_HOME": os.path.join(temporary, "state"),
                    "LOKI_API_BASE": "http://dummy.invalid/v1",
                    "LOKI_PROVIDER": "dummy",
                    "LOKI_MODEL": "dummy-model",
                })

                workspace = os.path.join(temporary, "workspace")
                os.makedirs(workspace)
                configure_container(environment, workspace)
                terminal = subprocess.run(
                    [
                        entrypoint("loki"),
                        "--headless",
                    ],
                    input="",
                    env=environment,
                    cwd=workspace,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                acp = subprocess.run(
                    [entrypoint("loki-acp")],
                    input="",
                    env=environment,
                    cwd=workspace,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )

        self.assertEqual(terminal.returncode, 0, terminal.stderr)
        self.assertEqual(acp.returncode, 0, acp.stderr)

    def test_acp_can_initialize_and_exit_while_anthropic_refresh_is_pending(self):
        async def exercise(directory):
            environment = child_environment(
                PATH=os.environ.get("PATH", ""), HOME=directory,
                XDG_CONFIG_HOME=directory, XDG_STATE_HOME=directory)
            with contextlib.closing(credential_storages.JsonCredentialStorage(
                    paths.credential_directory(environment))) as storage:
                stored = await storage.store_anthropic_login(authentications.AnthropicTokenSet(
                    "fixture-access", "fixture-refresh", "fixture-client", authentications.ANTHROPIC_OAUTH_SCOPES))
                refreshing, release = asyncio.Event(), asyncio.Event()

                async def refresh(_current):
                    refreshing.set()
                    await release.wait()
                    return authentications.AnthropicRefreshResult("new-access", "new-refresh")

                async with running_fixture_task(storage.rotate_anthropic_subscription(stored.tokens, refresh)) as rotation:
                    await observe_fixture(refreshing.wait(), rotation)
                    process = await asyncio.create_subprocess_exec(
                        entrypoint("loki-acp"), cwd=directory, env=environment,
                        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    resources = ProcessResources(process)
                    try:
                        initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}
                        process.stdin.write(json.dumps(initialize).encode("utf-8") + b"\n")
                        await process.stdin.drain()
                        reply = json.loads(await process.stdout.readline())
                        self.assertEqual(reply["result"]["protocolVersion"], 1)
                        _stdout, stderr = await process.communicate(input=b"")
                        self.assertEqual(process.returncode, 0, stderr.decode("utf-8"))
                        self.assertFalse(rotation.done())
                        self.assertEqual(storage.load_anthropic_subscription().state, "refreshing")
                    finally:
                        await resources.cleanup()
                    release.set()
                    self.assertEqual((await rotation).access_token, "new-access")

        with tempfile.TemporaryDirectory() as directory:
            asyncio.run(exercise(directory))

    def test_real_loki_status_and_logout_use_xdg_store(self):
        with tempfile.TemporaryDirectory() as temporary:
            config_home = os.path.join(temporary, "config")
            with contextlib.closing(credential_storages.JsonCredentialStorage(
                    os.path.join(config_home, "loki", "credentials"))) as storage:
                asyncio.run(
                    storage.store_openai_login(tokens()))
                environment = dict(os.environ)
                environment.update({
                    "HOME": temporary,
                    "XDG_CONFIG_HOME": config_home,
                })
                command = [
                    entrypoint("loki"),
                    "auth",
                ]

                status = subprocess.run(
                    command + ["status", "openai"],
                    env=environment,
                    cwd=temporary,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                document = storage.load_document()
                document["credentials"][credential_storages.ANTHROPIC_CREDENTIAL_KEY] = {"type": "invalid"}
                with open(storage.file_path, "w", encoding="utf-8") as stream:
                    json.dump(document, stream)
                combined = subprocess.run(
                    command + ["status"], env=environment, cwd=temporary,
                    text=True, capture_output=True, check=False,
                )
                logout = subprocess.run(
                    command + ["logout", "openai"],
                    env=environment,
                    cwd=temporary,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )

        self.assertEqual(status.returncode, 0, status.stderr)
        self.assertEqual(combined.returncode, 0, combined.stderr)
        self.assertIn("OpenAI ChatGPT subscription: logged in", combined.stdout)
        self.assertIn("anthropic: saved login is invalid", combined.stderr)
        self.assertEqual(logout.returncode, 0, logout.stderr)
        self.assertIn(
            "OpenAI ChatGPT subscription: logged in",
            status.stdout,
        )
        self.assertNotIn("access-secret", status.stdout)
        self.assertNotIn("refresh-secret", status.stdout)
