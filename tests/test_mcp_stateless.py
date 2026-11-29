import base64
import json
import unittest
from dataclasses import replace
from unittest import mock

from test_mcp import SESSION_ID, TOKEN, URL, WirePeer, definition, profile, response, rpc_response
from loki_agent import authentications, http_client, mcp_authorizations, mcp_clients, mcp_messages, mcp_profiles, mcp_tools


VERSION = mcp_messages.STATELESS_VERSION
META = "io.modelcontextprotocol/"


def complete(message, result, **kwargs):
    return response(rpc_response(message, dict(result, resultType="complete")), **kwargs)


def catalog(message, tool=None):
    if message["method"] == "server/discover":
        return complete(message, {"supportedVersions": [VERSION], "capabilities": {"tools": {}},
                                  "ttlMs": 10000, "cacheScope": "private"})
    if message["method"] == "tools/list":
        return complete(message, {"tools": [tool if tool is not None else definition()]})
    raise AssertionError("unexpected fixture request")


class StatelessMcpTests(unittest.IsolatedAsyncioTestCase):
    async def test_stateless_post_sse_and_mirrors_do_not_leak_into_tool_schema(self):
        approved = replace(profile(), protocol=VERSION)
        tool = definition()
        tool["inputSchema"] = {"type": "object", "properties": {
            "option": {"type": "object", "properties": {
                "text": {"type": "string", "x-mcp-header": "Text"},
                "empty": {"type": "string", "x-mcp-header": "Empty"},
                "null-value": {"type": "string", "x-mcp-header": "Omit"},
                "integer": {"type": "integer", "x-mcp-header": "Count"},
                "boolean": {"type": "boolean", "x-mcp-header": "Flag"},
                "sentinel": {"type": "string", "x-mcp-header": "Authorization"},
            }},
        }}
        authority = mock.AsyncMock()
        authority.lease.return_value = authentications.CredentialLease(approved.credential, TOKEN)

        def handle(message):
            if message["method"] == "tools/call":
                result = rpc_response(message, {"resultType": "complete", "content": [{"type": "text", "text": "found"}]})
                notify = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}}
                data = ": ready\n\n" + "".join(f"data: {json.dumps(item)}\n\n" for item in [notify, result])
                return response(data.encode(), media="text/event-stream", headers={"Mcp-Session-Id": SESSION_ID})
            return catalog(message, tool)

        peer = WirePeer(handle)
        owner = mcp_tools.McpConnections({"docs": approved}, authority, lambda: True)
        value = " padded\r\nβ "
        sentinel = "=?base64?bm90LXJhdyE=?="
        arguments = {"option": {
            "text": value, "integer": 0, "boolean": False,
            "sentinel": sentinel, "empty": "", "null-value": None,
        }}
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            self.assertEqual(await owner.connect("docs", lambda: False), 1)
            entry = next(iter(owner.tool_entries().values()))
            self.assertNotIn("x-mcp-header", json.dumps(entry["definition"]))
            self.assertEqual(await entry["async_handler"](arguments, extra_context={}), {"ok": True, "content": "found"})
        self.assertEqual(peer.methods(), ["server/discover", "tools/list", "tools/call"])
        for request in peer.requests:
            headers = request["headers"]
            meta = request["message"]["params"]["_meta"]
            self.assertEqual(headers["mcp-method"], request["message"]["method"])
            self.assertEqual(headers["mcp-protocol-version"], VERSION)
            self.assertEqual(meta[META + "protocolVersion"], VERSION)
            self.assertEqual(meta[META + "clientCapabilities"], {})
            self.assertEqual(meta[META + "clientInfo"]["name"], "loki")
            self.assertEqual(headers["authorization"], f"Bearer {TOKEN}")
            self.assertNotIn("mcp-session-id", headers)
        call = peer.requests[-1]
        mirrors = call["headers"]
        self.assertEqual(call["message"]["params"]["arguments"], arguments)
        self.assertEqual(mirrors["mcp-name"], "search")
        self.assertEqual(mirrors["mcp-param-flag"], "false")
        self.assertEqual(mirrors["mcp-param-count"], "0")
        self.assertEqual(mirrors["mcp-param-empty"], "")
        self.assertNotIn("mcp-param-omit", mirrors)
        for field, plain in [["text", value], ["authorization", sentinel]]:
            encoded = base64.b64encode(plain.encode()).decode()
            self.assertEqual(mirrors[f"mcp-param-{field}"], f"=?base64?{encoded}?=")
        self.assertEqual(authority.lease.await_count, 3)
        self.assertEqual(peer.closed, 3)

    async def test_invalid_header_annotations_do_not_publish_a_tool(self):
        approved = replace(profile(auth="none"), protocol=VERSION)
        for properties in [
                {"a": {"type": "string", "x-mcp-header": "Same"}, "b": {"type": "boolean", "x-mcp-header": "sAME"}},
                {"a": {"type": "number", "x-mcp-header": "Value"}},
                {"a": {"type": "string", "x-mcp-header": "Bad\r\nHeader"}},
                {"a": {"type": "array", "items": {"type": "object", "properties": {"b": {"type": "integer", "x-mcp-header": "Hidden"}}}}}]:
            tool = definition()
            tool["inputSchema"] = {"type": "object", "properties": properties}
            peer = WirePeer(lambda message: catalog(message, tool))
            owner = mcp_tools.McpConnections({"docs": approved}, mock.AsyncMock(), lambda: True)
            with self.subTest(properties=properties), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                with self.assertRaisesRegex(mcp_messages.McpError, "no approved tools"):
                    await owner.connect("docs", lambda: False)
                self.assertFalse(owner.tool_entries())
                self.assertEqual(peer.methods(), ["server/discover", "tools/list"])

    async def test_unsafe_integer_is_rejected_without_a_request_or_lease(self):
        approved = replace(profile(), protocol=VERSION)
        tool = definition()
        tool["inputSchema"]["properties"]["count"] = {"type": "integer", "x-mcp-header": "Count"}
        peer = WirePeer(lambda message: catalog(message, tool))
        authority = mock.AsyncMock()
        authority.lease.return_value = authentications.CredentialLease(approved.credential, TOKEN)
        owner = mcp_tools.McpConnections({"docs": approved}, authority, lambda: True)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await owner.connect("docs", lambda: False)
            entry = next(iter(owner.tool_entries().values()))
            result = await entry["async_handler"]({"query": "docs", "count": 2**53}, extra_context={})
            self.assertFalse(result["ok"])
        self.assertEqual(peer.methods(), ["server/discover", "tools/list"])
        self.assertEqual(authority.lease.await_count, 2)

    async def test_auto_downgrades_only_during_an_unrecognized_discovery_400(self):
        approved = replace(profile(auth="none"), protocol="auto")
        peer = WirePeer(lambda message: response(status=400) if message.get("method") == "server/discover" else WirePeer.standard(message))
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            client = mcp_clients.McpHttpClient(approved, None)
            await client.discover(lambda: False)
            await client.call_tool("search", {"query": "example"}, lambda: False)
        self.assertEqual(peer.methods(), ["server/discover", "initialize", "notifications/initialized", "tools/list", "tools/call"])
        self.assertNotIn("mcp-method", peer.requests[-1]["headers"])
        self.assertEqual(peer.requests[-1]["headers"]["mcp-session-id"], SESSION_ID)
        self.assertEqual(peer.requests[-1]["headers"]["mcp-protocol-version"], mcp_messages.LEGACY_VERSION)

    async def test_no_downgrade_for_auth_errors_modern_rejections_or_explicit_mode(self):
        for protocol, packet in [
                ["auto", response(status=401)], ["auto", response(status=403)],
                ["auto", response(status=400, headers={"WWW-Authenticate": "Bearer"})],
                ["auto", response(status=400, length=1)],  # Missing bytes are not a clean empty 400.
                ["auto", response(status=302, headers={"Location": URL})],
                ["auto", response({"jsonrpc": "2.0", "id": 1, "error": {"code": -32022, "data": {"supported": ["2025-11-25"]}}}, status=400)],
                ["auto", response(b'{"jsonrpc":"2.0","id":1,"error":{"code":-32022,"code":-32600}}', status=400)],
                [VERSION, response(status=400)]]:
            peer = WirePeer(lambda _message: packet)
            client = mcp_clients.McpHttpClient(replace(profile(auth="none"), protocol=protocol), None)
            with self.subTest(protocol=protocol, packet=packet), mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
                with self.assertRaises(mcp_messages.McpError):
                    await client.discover(lambda: False)
            self.assertEqual(peer.methods(), ["server/discover"])

    async def test_input_required_does_not_run_a_reverse_request_or_repeat_the_call(self):
        def handle(message):
            if message["method"] == "tools/call":
                return response(rpc_response(message, {"resultType": "input_required", "requestState": "opaque"}))
            return catalog(message)
        peer = WirePeer(handle)
        client = mcp_clients.McpHttpClient(replace(profile(auth="none"), protocol=VERSION), None)
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            await client.discover(lambda: False)
            with self.assertRaisesRegex(mcp_messages.McpError, "unsupported client input"):
                await client.call_tool("search", {"query": "docs"}, lambda: False)
        self.assertEqual(peer.methods(), ["server/discover", "tools/list", "tools/call"])

    async def test_oauth_discovery_uses_anonymous_stateless_probe(self):
        profile_ = replace(profile(auth="oauth"), protocol=VERSION)
        header = 'Bearer resource_metadata="https://docs.example.invalid/.well-known/oauth-protected-resource"'
        peer = WirePeer(lambda _message: response(status=401, headers={"WWW-Authenticate": header}))
        with mock.patch.object(http_client.asyncio, "open_connection", new=peer.connect):
            challenge = await mcp_authorizations._challenge(profile_, http_client.async_http_stream)
        self.assertEqual(challenge["resource_metadata"], "https://docs.example.invalid/.well-known/oauth-protected-resource")
        self.assertEqual(peer.methods(), ["server/discover"])
        self.assertEqual(peer.requests[0]["headers"]["mcp-protocol-version"], VERSION)
        self.assertNotIn("authorization", peer.requests[0]["headers"])

    def test_old_approval_keeps_legacy_protocol(self):
        old = profile()
        self.assertNotIn("protocol", old.to_metadata())
        self.assertEqual(mcp_profiles.profile_from_metadata(old.to_metadata()).protocol, mcp_messages.LEGACY_VERSION)
        selected = replace(old, protocol=VERSION)
        self.assertEqual(mcp_profiles.profile_from_metadata(selected.to_metadata()), selected)
