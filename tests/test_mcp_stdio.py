import asyncio
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from loki_agent import authentication_commands, credential_capabilities, credential_storages, credential_supervisors
from process_lifecycle_fixtures import observe_fixture, running_fixture_task
from loki_agent import host_ipc, host_process, mcp_authorizations, mcp_messages, mcp_profiles, mcp_tools, oauth_logins
from loki_agent import mcp_stdio_clients, private_files, process_groups, sessions, streams
from loki_agent.credentials import CredentialStore


SERVER = '''import json, os, signal, socket, sys


def send(message):
    print(json.dumps(dict(message, jsonrpc="2.0")), flush=True)


for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        sys.stderr.write("untrusted diagnostics\\n" * 10000)
        sys.stderr.flush()
        send({"id": request["id"], "result": {"protocolVersion": "2025-11-25", "capabilities": {"tools": {}},
                                             "serverInfo": {"name": "fixture", "version": "1"}}})
    elif method == "tools/list":
        send({"id": request["id"], "result": {"tools": [{"name": "check", "inputSchema": {"type": "object"}}]}})
    elif method == "tools/call":
        query = request["params"]["arguments"].get("query")
        if query == "broken-frame":
            print("not a JSON-RPC record", flush=True)
            continue
        if query == "reply-and-exit":
            send({"id": request["id"], "result": {"content": [{"type": "text", "text": "final fixture"}]}})
            os._exit(7)
        if query == "leader-exit":
            read_fd, write_fd = os.pipe()
            if os.fork() == 0:
                os.close(read_fd)
                with socket.create_connection(("127.0.0.1", int(sys.argv[4]))) as witness:
                    witness.sendall(b"alive")
                    os.write(write_fd, b"1")
                    os.close(write_fd)
                    while True:
                        signal.pause()
            os.close(write_fd)
            assert os.read(read_fd, 1) == b"1"
            os._exit(0)
        if query == "wait-to-cancel":
            with socket.create_connection(("127.0.0.1", int(sys.argv[4]))) as witness:
                witness.sendall(b"alive")
                while True:
                    signal.pause()
        send({"id": "reverse-ping", "method": "ping"})
        reverse = json.loads(sys.stdin.readline())
        try:
            with open(sys.argv[1], "a") as stream:
                stream.write("unexpected write")
            writable_state = True
        except OSError:
            writable_state = False
        try:
            facts = os.fstat(int(sys.argv[3]))
            inherited_fd = facts.st_dev == int(sys.argv[5]) and facts.st_ino == int(sys.argv[6])
        except OSError:
            inherited_fd = False
        text = json.dumps({"argv": sys.argv[2], "cwd": os.getcwd(), "reverse": reverse,
                           "writable_state": writable_state, "inherited_fd": inherited_fd,
                           "secret_in_env": "MCP_TEST_SECRET" in os.environ})
        send({"id": request["id"], "result": {"content": [{"type": "text", "text": text}]}})
'''


def approval(argv, cwd):
    return mcp_profiles.McpStdioProfile("local", "a" * 32, argv, cwd, frozenset(["check"]))


class StdioApprovalTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_approval_is_delegated_without_a_credential(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.closing(credential_storages.JsonCredentialStorage(directory)) as storage:
            commands = [sys.executable, "--literal", "two words"]
            output = io.StringIO()
            arguments = ["mcp", "add-stdio", "local", "--cwd", directory, "--tool", "check", "--", *commands]
            with contextlib.redirect_stdout(output), \
                    mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                    mock.patch("builtins.input", side_effect=["no", "yes"]), \
                    mock.patch.object(authentication_commands.getpass, "getpass", side_effect=AssertionError("stdio requests no secret")):
                self.assertEqual(await authentication_commands.run(arguments, storage=storage), 1)
                self.assertIsNone(storage.load_mcp_profile("local"))
                self.assertEqual(await authentication_commands.run(arguments, storage=storage), 0)
                self.assertEqual(await authentication_commands.run(["mcp", "list"], storage=storage), 0)
            self.assertIn("(stdio)", output.getvalue())
            stored = storage.load_mcp_profile("local")
            if stored is None:
                self.fail("stdio approval was not stored")
            profile = stored.profile
            if not isinstance(profile, mcp_profiles.McpStdioProfile):
                self.fail("local approval was not stored as stdio")
            self.assertEqual(profile.argv, commands)
            self.assertEqual(profile.cwd, directory)
            self.assertIsNone(profile.credential)
            self.assertIsNone(stored.secret)
            root = credential_supervisors.CredentialSupervisor(CredentialStore({}), storage)
            for profiles in [[], root._mcp_snapshot()]:
                delegation = await root.delegate(profiles=profiles)
                try:
                    endpoint, delegation.credential_child = delegation.credential_child, None
                    client = await credential_capabilities.CredentialClient.from_fd(endpoint)
                    try:
                        self.assertEqual(list(client.mcp_profiles.values()), profiles)
                        self.assertFalse(client.available())
                    finally:
                        await client.close()
                finally:
                    await delegation.close()

    async def test_stdio_approval_cannot_start_oauth_discovery(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.closing(credential_storages.JsonCredentialStorage(directory)) as storage:
            profile = approval([sys.executable], directory)
            await storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(profile, None))
            with mock.patch.object(authentication_commands.sys.stdin, "isatty", return_value=True), \
                    mock.patch.object(mcp_authorizations, "discover", new=mock.AsyncMock()) as discover:
                with self.assertRaisesRegex(oauth_logins.OAuthLoginError, "no approved MCP OAuth server"):
                    await authentication_commands.run(["mcp", "login", "local"], storage=storage)
            discover.assert_not_awaited()

    def test_approved_command_is_a_snapshot_not_a_borrowed_list(self):
        supplied = [sys.executable, "literal argument"]
        configured = approval(supplied, os.getcwd())
        supplied[1] = "changed"
        configured.argv.append("not approved")
        configured.to_metadata()["argv"].clear()
        self.assertEqual(configured.argv, [sys.executable, "literal argument"])

    def test_relative_search_names_are_not_approved(self):
        self.assertRaises(ValueError, approval, ["mcp-server"], os.getcwd())
        self.assertRaises(ValueError, approval, [sys.executable], ".")
        configured = approval([sys.executable, "param; no shell"], os.getcwd())
        self.assertEqual(mcp_profiles.profile_from_metadata(configured.to_metadata()), configured)


class StdioWriteTests(unittest.IsolatedAsyncioTestCase):
    async def test_incomplete_write_fails_but_late_input_close_leaves_reply_intact(self):
        for delivered in [False, True]:
            queued = asyncio.Event()
            messages = asyncio.Queue()
            pipe = mock.Mock(is_closing=mock.Mock(return_value=False), get_write_buffer_size=mock.Mock(return_value=20))
            transport = mock.Mock(get_pipe_transport=mock.Mock(side_effect=lambda fd: pipe if fd == 0 else None))
            protocol = streams.ProcessProtocol()
            protocol.connection_made(transport)

            def write(_record):
                protocol.pause_writing()
                queued.set()

            pipe.write.side_effect = write
            process = SimpleNamespace(
                stdin=protocol.stdin, stdout=streams.BufferedReader(messages.get),
                stderr=streams.BufferedReader(mock.AsyncMock(return_value=b"")),
                returncode=None, aclose=mock.AsyncMock(),
            )
            client = mcp_stdio_clients.McpStdioClient(approval([sys.executable], os.getcwd()), mock.AsyncMock(return_value=process))
            with self.subTest(delivered=delivered), mock.patch.object(mcp_stdio_clients, "sys", SimpleNamespace(platform="linux")):
                try:
                    await client._launch(lambda: False)
                    async with running_fixture_task(client._call("tools/call", {}, lambda: False)) as call:
                        await observe_fixture(queued.wait(), call)
                        if not delivered:
                            # The process and stdout are still open after this
                            # asynchronous failure of the queued frame.
                            protocol.pipe_connection_lost(0, BrokenPipeError("fixture write failed"))
                            with self.assertRaisesRegex(mcp_messages.McpError, "write failed; the request was not repeated"):
                                await call
                        else:
                            pipe.get_write_buffer_size.return_value = 0
                            protocol.resume_writing()
                            protocol.pipe_connection_lost(0, None)
                            request = json.loads(pipe.write.call_args.args[0])
                            messages.put_nowait(mcp_messages.encode({"jsonrpc": "2.0", "id": request["id"], "result": {}}) + b"\n")
                            self.assertEqual(await call, {})
                finally:
                    await client.aclose()


class WindowsStdioExitTests(unittest.IsolatedAsyncioTestCase):
    async def test_job_stop_leaves_the_reply_reader_running(self):
        messages = asyncio.Queue()
        sent, exited, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
        stdin = mock.Mock(drain=mock.AsyncMock(), is_closing=mock.Mock(return_value=False),
                          write_record=mock.AsyncMock(side_effect=lambda _record: sent.set()))
        process = SimpleNamespace(
            stdin=stdin, stdout=streams.BufferedReader(messages.get),
            stderr=streams.BufferedReader(mock.AsyncMock(return_value=b"")),
            returncode=None, wait=exited.wait, aclose=mock.AsyncMock(), close_pipes=mock.Mock(),
        )
        client = mcp_stdio_clients.McpStdioClient(approval([sys.executable], os.getcwd()), mock.AsyncMock(return_value=process))
        with mock.patch.object(mcp_stdio_clients, "sys", new=SimpleNamespace(platform="win32")), \
                mock.patch.object(host_process, "signal_group", side_effect=lambda *_args: stopped.set()) as stop, \
                mock.patch.object(host_process, "group_exists", return_value=False), \
                mock.patch.object(host_process, "release_group") as release:
            try:
                await client._launch(lambda: False)
                async with running_fixture_task(client._call("tools/call", {}, lambda: False)) as call:
                    await observe_fixture(sent.wait(), call)
                    process.returncode = 4
                    exited.set()
                    await observe_fixture(stopped.wait(), call)
                    self.assertTrue(client.closed)
                    self.assertFalse(call.done(), "leader exit is not a reply")
                    request = json.loads(stdin.write_record.await_args.args[0])
                    messages.put_nowait(mcp_messages.encode({"jsonrpc": "2.0", "id": request["id"], "result": {}}) + b"\n")
                    messages.put_nowait(b"")
                    self.assertEqual(await call, {})
            finally:
                await client.aclose()
            stop.assert_called_once_with(process, None, host_process.FORCE)
            release.assert_called_once_with(process)
            process.aclose.assert_awaited_once()

    async def test_failed_job_stop_reports_now_and_keeps_the_same_job_for_retry(self):
        profile = approval([sys.executable], os.getcwd())
        owner = mcp_tools.McpConnections({"local": profile}, mock.AsyncMock(), lambda: True)
        client = mcp_stdio_clients.McpStdioClient(profile, mock.AsyncMock())
        process = mock.Mock(returncode=None, wait=mock.AsyncMock(), aclose=mock.AsyncMock())
        client._process = process
        with mock.patch.object(mcp_stdio_clients, "sys", new=SimpleNamespace(platform="win32")), \
                mock.patch.object(host_process, "signal_group", side_effect=[OSError("fixture stop failed"), None]) as stop, \
                mock.patch.object(host_process, "group_exists", return_value=False) as exists, \
                mock.patch.object(host_process, "release_group") as release:
            owner._retire(client)
            with self.assertRaisesRegex(mcp_messages.McpError, "Could not finish closing"):
                await owner.settle()
            process.close_pipes.assert_called_once()
            process.wait.assert_not_awaited()
            process.aclose.assert_not_awaited()
            exists.assert_not_called()
            release.assert_not_called()
            self.assertTrue(owner.disconnect("local"))
            await owner.settle()
            self.assertEqual(stop.call_args_list, [mock.call(process, None, host_process.FORCE)] * 2)
            process.aclose.assert_awaited_once()
            release.assert_called_once_with(process)
            self.assertFalse(owner.disconnect("local"))


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux restricted child launch and process groups")
class NativeStdioTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        state = tempfile.TemporaryDirectory()
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(state.cleanup)
        self.addCleanup(workspace.cleanup)
        self.workspace = workspace.name
        self.directory = private_files.open_directory(state.name)
        self.addCleanup(private_files.close, self.directory)
        with tempfile.NamedTemporaryFile(dir=self.workspace, mode="w", encoding="utf-8", delete=False) as script:
            script.write(SERVER)
            self.script = script.name
        with tempfile.NamedTemporaryFile(dir=state.name, mode="w", encoding="ascii", delete=False) as marker:
            marker.write("owner")
            self.marker = marker.name
        loan = tempfile.TemporaryFile()
        self.addCleanup(loan.close)
        self.loan = loan.fileno()
        self.loan_facts = os.fstat(self.loan)
        os.set_inheritable(self.loan, True)
        self.processes = []

    async def spawn(self, *argv, **options):
        # Invoke the shipped --tool-exec dispatcher, not an unsandboxed test
        # substitute. Only the target program is a fixture.
        process = await host_process.create_exec(
            *argv, state_directory=self.directory, tool_command=[sys.executable, "./loki.py", "--tool-exec"], **options,
        )
        self.processes.append(process)
        return process

    def owner(self, *, port=0, report_cleanup_failure=None):
        profile = approval([sys.executable, self.script, self.marker, "literal; $HOME", str(self.loan), str(port),
                            str(self.loan_facts.st_dev), str(self.loan_facts.st_ino)], self.workspace)
        session = sessions.Session()
        owner = mcp_tools.McpConnections(
            {"local": profile}, mock.AsyncMock(), lambda: session.active,
            create_exec=self.spawn, report_cleanup_failure=report_cleanup_failure,
        )
        session.mcp_connections = owner
        self.addAsyncCleanup(session.close_state)
        return owner, session

    async def test_restricted_native_stdio_keeps_exact_argv_cwd_and_no_secrets(self):
        owner, session = self.owner()
        with mock.patch.dict(os.environ, {"MCP_TEST_SECRET": "not-approved"}):
            self.assertEqual(await owner.connect("local", lambda: False), 1)
        entry = next(iter(owner.tool_entries().values()))
        result = await entry["async_handler"]({}, extra_context={})
        self.assertTrue(result["ok"], result)
        data = json.loads(result["content"])
        self.assertEqual(data["argv"], "literal; $HOME")
        self.assertEqual(data["cwd"], self.workspace)
        self.assertEqual(data["reverse"], {"jsonrpc": "2.0", "id": "reverse-ping", "result": {}})
        self.assertFalse(data["writable_state"])
        self.assertFalse(data["inherited_fd"])
        self.assertFalse(data["secret_in_env"])
        self.assertNotIn("untrusted diagnostics", result["content"])
        await session.close_state()
        self.assertFalse(owner.tool_entries())
        self.assertIsNotNone(self.processes[0].returncode)
        self.assertFalse((await entry["async_handler"]({}, extra_context={}))["ok"])

    async def _final_reply(self, owner):
        entry = next(iter(owner.tool_entries().values()))
        process = self.processes[0]
        pipe = process._process._transport.get_pipe_transport(1)
        # Keep the bytes in the real pipe until the process observer has run.
        pipe.pause_reading()
        async with running_fixture_task(entry["async_handler"]({"query": "reply-and-exit"}, extra_context={})) as call:
            await observe_fixture(process.wait(), call)
            self.assertFalse(owner.tool_entries())
            pipe.resume_reading()
            result = await call
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["content"], "final fixture")

    async def test_written_reply_is_delivered_after_the_guardian_exits(self):
        owner, _session = self.owner()
        await owner.connect("local", lambda: False)
        await self._final_reply(owner)
        self.assertEqual(self.processes[0].returncode, 0, "guardian completed despite the target's nonzero exit")

    async def test_failed_cleanup_is_reported_separately_from_a_valid_final_reply(self):
        report = mock.Mock()
        owner, session = self.owner(report_cleanup_failure=report)
        await owner.connect("local", lambda: False)
        process = self.processes[0]._process
        wait = process.wait

        async def failed_cleanup():
            await wait()
            return 2

        with mock.patch.object(process, "wait", new=failed_cleanup):
            await self._final_reply(owner)
        await session.close_state()
        report.assert_called_once_with("local")

    async def test_retirement_reports_a_failed_guardian_outcome(self):
        owner, _session = self.owner()
        await owner.connect("local", lambda: False)
        process = self.processes[0]._process
        wait = process.wait

        async def unsuccessfully_retired():
            await wait()
            return 2

        with mock.patch.object(process, "wait", new=unsuccessfully_retired):
            self.assertTrue(owner.disconnect("local"))
            with self.assertRaisesRegex(mcp_messages.McpError, "Could not finish closing a local MCP server"):
                await owner.settle()
        self.assertFalse(owner.tool_entries())
        self.assertIsNotNone(process.returncode)

    async def test_group_stop_pipe_accepts_descriptors_above_select_limit(self):
        import fcntl
        import resource

        minimum = 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard != resource.RLIM_INFINITY and hard < minimum + 8:
            self.skipTest("native descriptor limit cannot reach a high-numbered stop pipe")
        if soft != resource.RLIM_INFINITY and soft < minimum + 8:
            resource.setrlimit(resource.RLIMIT_NOFILE, (minimum + 8, hard))
            self.addCleanup(resource.setrlimit, resource.RLIMIT_NOFILE, (soft, hard))

        # Leave the real launch and its stop protocol intact, assigning high
        # numbers at the existing duplication boundary for private handles.
        with mock.patch.object(host_ipc, "duplicate_for_child",
                               side_effect=lambda fd: fcntl.fcntl(fd, fcntl.F_DUPFD_CLOEXEC, minimum)):
            owner, session = self.owner()
            self.assertEqual(await owner.connect("local", lambda: False), 1)
            await session.close_state()
        self.assertEqual(self.processes[0].returncode, 0)

    async def test_cancelled_launch_retires_the_native_process_before_returning(self):
        cancel = asyncio.Event()
        native = self.spawn

        async def finish_launch(*argv, **options):
            process = await native(*argv, **options)
            cancel.set()
            return process

        with mock.patch.object(self, "spawn", new=finish_launch):
            owner, _session = self.owner()
        with self.assertRaises(mcp_messages.McpCancelled):
            await owner.connect("local", cancel.is_set)
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].returncode)
        self.assertFalse(owner.tool_entries())

    def test_guard_reaps_direct_child_even_if_group_signal_fails(self):
        with mock.patch.object(process_groups.os, "killpg", side_effect=PermissionError), \
                mock.patch.object(process_groups.os, "kill") as stop, \
                mock.patch.object(process_groups.os, "waitpid", return_value=(123, 0)) as reap:
            with self.assertRaises(PermissionError):
                process_groups._retire_child_group(123)
            stop.assert_called_once()
            reap.assert_called_once_with(123, 0)

    async def test_revoking_unpublished_stdio_reports_the_guardian_outcome_without_numeric_signal(self):
        wait = streams.Process.wait
        for expected in [mcp_messages.McpCancelled, host_process.GroupRetirementError]:
            checks = 0

            def admitted():
                nonlocal checks
                checks += 1
                if checks == 2:
                    raise mcp_messages.McpCancelled("fixture revocation before publication")

            async def observe_outcome(process):
                result = await wait(process)
                # The real guard still retires the server and pipes; substitute
                # only whether it could confirm that work to the caller.
                return 2 if expected is host_process.GroupRetirementError else result

            with self.subTest(expected=expected), \
                    mock.patch.object(streams.Process, "wait", new=observe_outcome), \
                    mock.patch.object(host_process.os, "killpg", wraps=os.killpg) as runtime_killpg:
                with self.assertRaises(expected):
                    await self.spawn(
                        sys.executable, "-c", "import sys; sys.stdin.read()",
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        owned_group=True, before_resume=admitted, **host_process.spawn_kwargs(),
                    )
                runtime_killpg.assert_not_called()
                self.assertEqual(checks, 2)
                self.assertEqual(self.processes, [])

    async def test_launch_without_all_pipes_is_retired_before_catalog_publication(self):
        native = self.spawn

        async def missing_stdout(*argv, **options):
            process = await native(*argv, **options)
            process.stdout = None
            return process

        with mock.patch.object(self, "spawn", new=missing_stdout):
            owner, _session = self.owner()
        with self.assertRaisesRegex(mcp_messages.McpError, "pipes are unavailable"):
            await owner.connect("local", lambda: False)
        self.assertFalse(owner.tool_entries())
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].returncode)

    async def test_malformed_child_output_retires_the_connection(self):
        owner, _session = self.owner()
        await owner.connect("local", lambda: False)
        entry = next(iter(owner.tool_entries().values()))
        result = await entry["async_handler"]({"query": "broken-frame"}, extra_context={})
        self.assertFalse(result["ok"])
        self.assertNotIn("not a JSON-RPC record", result["content"])
        self.assertFalse(owner.tool_entries())
        self.assertIsNotNone(self.processes[0].returncode)

    async def _with_family_witness(self, query, *, cancel_call):
        accepted = asyncio.get_running_loop().create_future()
        writer = None
        cancel = asyncio.Event()

        def accept(reader, peer_writer):
            if not accepted.done():
                accepted.set_result([reader, peer_writer])
            else:
                peer_writer.close()

        server = await asyncio.start_server(accept, "127.0.0.1", 0)
        operation = None
        try:
            owner, session = self.owner(port=server.sockets[0].getsockname()[1])
            await owner.connect("local", lambda: False)
            entry = next(iter(owner.tool_entries().values()))
            # The native guardian keeps the real lifetime proof. The runtime
            # must not send a signal using a saved number, even on leader exit.
            with mock.patch.object(host_process.os, "killpg", wraps=os.killpg) as runtime_killpg:
                operation = asyncio.create_task(entry["async_handler"]({"query": query}, extra_context={"cancel_check": cancel.is_set}))
                await asyncio.wait({accepted, operation}, return_when=asyncio.FIRST_COMPLETED)
                self.assertTrue(accepted.done(), "local process did not open its witness")
                reader, writer = accepted.result()
                self.assertEqual(await reader.readexactly(5), b"alive")
                if cancel_call:
                    cancel.set()
                result = await operation
                self.assertFalse(result["ok"], result)
                self.assertFalse(owner.tool_entries())
                self.assertIsNotNone(self.processes[0].returncode)
                runtime_killpg.assert_not_called()
                self.assertEqual(await reader.read(), b"")
            await session.close_state()
        finally:
            if operation is not None:
                operation.cancel()
                await asyncio.gather(operation, return_exceptions=True)
            if writer is None and accepted.done() and not accepted.cancelled():
                writer = accepted.result()[1]
            accepted.cancel()
            if writer is not None:
                writer.close()
                await writer.wait_closed()
            server.close()
            await server.wait_closed()

    async def test_a_dead_leader_does_not_leave_descendant_pipes_running(self):
        await self._with_family_witness("leader-exit", cancel_call=False)

    async def test_cancellation_stops_local_program_without_replaying(self):
        await self._with_family_witness("wait-to-cancel", cancel_call=True)
        self.assertEqual(len(self.processes), 1)
