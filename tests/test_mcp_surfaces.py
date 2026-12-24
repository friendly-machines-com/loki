"""Verify that native non-interactive children never receive MCP authority."""

import contextlib
import os
import shlex
import sys
import tempfile
import unittest
from unittest import mock

from test_mcp import TOKEN, URL, profile
from loki_agent import acp, acps, connections, credential_capabilities, credential_storages, credential_supervisors
from loki_agent import loki, mcp_profiles, sessions
from loki_agent.credentials import CredentialStore


@unittest.skipUnless(sys.platform.startswith("linux"), "native Linux supervisor and tool-child handoff")
class McpSurfaceAuthorityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        storage_root = self.enterContext(tempfile.TemporaryDirectory())
        config_root = self.enterContext(tempfile.TemporaryDirectory())
        state_root = self.enterContext(tempfile.TemporaryDirectory())
        self.workspace = self.enterContext(tempfile.TemporaryDirectory())
        self.storage = self.enterContext(contextlib.closing(credential_storages.JsonCredentialStorage(storage_root)))
        self.environment = {
            "HOME": config_root, "XDG_CONFIG_HOME": config_root, "XDG_STATE_HOME": state_root,
            "PATH": os.defpath, "TERM": "dumb", "LOKI_PROVIDER": "dummy",
            "LOKI_API_BASE": "http://dummy.invalid/v1", "LOKI_MODEL": "dummy-model",
            "LOKI_DUMMY_REPLY": "fixture inference complete",
        }
        # The supervisor reads settings in this process before it delegates.
        # CredentialStore alone gives only the children this fixture's config;
        # personal routes can otherwise stop startup before the authority check.
        self.enterContext(mock.patch.dict(os.environ, self.environment, clear=True))
        self.approved = profile()
        await self.storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(self.approved, TOKEN))

    def observe_handoffs(self):
        descriptions = []
        dispatch = credential_capabilities.CredentialCapabilityServer._dispatch

        async def record(server, method, params):
            reply = await dispatch(server, method, params)
            if method == "describe":
                descriptions.append(reply)
                # Exercise the same relay dispatch that handles a child's
                # lease request, even though the child isn't told this ref.
                with self.assertRaises(credential_capabilities.CapabilityError):
                    await dispatch(server, "lease", {"credential": self.approved.credential.encode(), "destination": URL})
            return reply

        return descriptions, mock.patch.object(credential_capabilities.CredentialCapabilityServer, "_dispatch", new=record)

    async def test_shipped_headless_runtime_receives_no_mcp_authority(self):
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore(self.environment), self.storage)
        supervisor._mcp_snapshot()
        descriptions, observe = self.observe_handoffs()
        with observe, mock.patch.object(sys, "argv", ["./loki.py"]):
            status = await supervisor.run_terminal_runtime("./loki.py", ["--headless", "--shell-cwd", self.workspace, "--prompt", "Inspect the fixture"])
        self.assertEqual(status, 0)
        self.assertEqual(descriptions, [{"refs": [], "mcp_profiles": []}])

    async def test_shipped_acp_worker_receives_no_mcp_authority(self):
        output = []
        front = acp.Front(None, output.append, CredentialStore(self.environment), self.storage)
        front.credential_broker.install_mcp_http(self.approved, grant_id=None)
        descriptions, observe = self.observe_handoffs()
        configs = [{"name": "docs", "type": "http", "url": URL}]
        try:
            with observe, mock.patch.object(sys, "argv", ["./loki-acp"]):
                for version in [1, 2]:
                    front.protocol_version = version
                    with self.assertRaisesRegex(acps.TransportError, "does not support MCP servers"):
                        await front.new_session({"cwd": self.workspace, "mcpServers": configs})
                    with self.assertRaisesRegex(acps.TransportError, "does not support MCP servers"):
                        await front.restore_session("session/resume", {"cwd": self.workspace, "mcpServers": configs})
                self.assertFalse(descriptions)
                result = await front.new_session({"cwd": self.workspace})
                self.assertIn(result["sessionId"], front.workers)
        finally:
            await front.shutdown()
        self.assertEqual(descriptions, [{"refs": [], "mcp_profiles": []}])

    async def test_subagent_and_ordinary_tool_get_no_mcp_authority_from_approved_parent(self):
        supervisor = credential_supervisors.CredentialSupervisor(CredentialStore(self.environment), self.storage)
        delegation = await supervisor.delegate(profiles=supervisor._mcp_snapshot())
        self.addAsyncCleanup(delegation.close)
        endpoint, delegation.credential_child = delegation.credential_child, None
        client = await credential_capabilities.CredentialClient.from_fd(endpoint)
        self.addAsyncCleanup(client.close)
        self.assertEqual(client.mcp_profiles["docs"], self.approved)
        self.assertEqual((await client.lease(self.approved.credential, URL)).value, TOKEN)
        descriptions, observe = self.observe_handoffs()
        session = sessions.Session(shell_cwd=self.workspace, credential_authority=client)
        self.addAsyncCleanup(session.close_state)
        with observe, mock.patch.object(loki, "_DEFAULT_SESSION", session), mock.patch.object(sys, "argv", ["./loki.py"]):
            loki.apply_runtime_config(connections.build_config_from_env())
            result = await loki.run_agent_async("scope witness", "Inspect the fixture")
            self.assertIn("fixture inference complete", result)
            self.assertEqual(descriptions, [{"refs": [], "mcp_profiles": []}])

            # A numeric FD can be reused by the child. Compare the actual
            # open object, not just the number, to distinguish inheritance.
            endpoint_socket = client._writer.transport.get_extra_info("socket")
            descriptor = endpoint_socket.fileno()
            owner = os.fstat(descriptor)
            program = '''import os, sys
fd, device, inode = map(int, sys.argv[1:])
try:
    info = os.fstat(fd)
except OSError:
    pass
else:
    assert info.st_dev != device or info.st_ino != inode, "inherited the terminal broker socket"
print("ordinary tool has no broker socket")
'''
            command = shlex.join([sys.executable, "-c", program, str(descriptor), str(owner.st_dev), str(owner.st_ino)])
            self.assertIn("ordinary tool has no broker socket", await loki.run_bash_async(command, timeout=None))
            self.assertEqual(descriptions, [{"refs": [], "mcp_profiles": []}])
            self.assertEqual((await client.lease(self.approved.credential, URL)).value, TOKEN)
