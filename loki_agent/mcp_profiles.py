"""Approved MCP routes shared by storage, delegation, and the HTTP client.

A provider connection descriptor is not sufficient: it can be restored from a
chat and does not authorize remote tools. The supervisor reads these profiles
from protected storage and delegates only their non-secret fields. A binding
identifies one approval, not the display name that a later approval may reuse.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import urllib.parse
from dataclasses import InitVar, dataclass, field

from .authentications import AuthSpec, CredentialRef, CredentialUnavailable, _visible_ascii, authorization_origin
from .mcp_messages import INITIALIZED_HTTP_VERSIONS, LEGACY_VERSION, STATELESS_VERSION


HTTP_PROTOCOLS = ["auto", *INITIALIZED_HTTP_VERSIONS, STATELESS_VERSION]
MAX_PROFILES = 8
MAX_PROFILE_TOOLS = 16
MAX_URL_BYTES = 2048
MAX_SECRET_BYTES = 4096
_MAX_SCOPES = 64
_BEARER = re.compile(r"[A-Za-z0-9._~+/\-]+=*")

_SERVER_ID = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_BINDING_ID = re.compile(r"[0-9a-f]{32}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_HEADER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
_URL_PATH = re.compile(r"(?:[A-Za-z0-9._~!$&'()*+,;=:@/\-]|%[A-Fa-f0-9]{2})*")
_TRANSPORT_HEADERS = {
    "accept", "accept-encoding", "authorization", "connection", "content-encoding",
    "content-length", "content-type", "cookie", "expect", "host", "last-event-id",
    "origin", "proxy-authorization", "proxy-connection", "referer", "te", "trailer",
    "transfer-encoding", "upgrade", "user-agent",
}
_METADATA_FIELDS = {"server_id", "binding_id", "url", "auth_mode", "header_name", "tools"}


def valid_tool_name(value):
    return isinstance(value, str) and _TOOL_NAME.fullmatch(value) is not None


def validate_server_id(value):
    if not isinstance(value, str) or not _SERVER_ID.fullmatch(value):
        raise ValueError("MCP server ID must start with a lowercase letter and use at most 32 letters, digits, '-' or '_'")


def _validate_approval(server_id, binding_id, tools):
    validate_server_id(server_id)
    if not isinstance(binding_id, str) or not _BINDING_ID.fullmatch(binding_id):
        raise ValueError("invalid MCP server binding")
    if (not isinstance(tools, frozenset) or not 1 <= len(tools) <= MAX_PROFILE_TOOLS
            or not all(valid_tool_name(name) for name in tools)):
        raise ValueError(f"approve between 1 and {MAX_PROFILE_TOOLS} exact MCP tool names")


def _parse_tools(tools):
    if (not isinstance(tools, list) or not 1 <= len(tools) <= MAX_PROFILE_TOOLS
            or not all(valid_tool_name(name) for name in tools) or len(set(tools)) != len(tools)):
        raise ValueError("invalid MCP tool allowlist")
    return frozenset(tools)


def validate_https_url(url):
    # The HTTP client sends the supplied path. Keep the original key and reject
    # URL forms the first transport cannot send unambiguously (including IPv6
    # Host headers), or which could carry credentials outside a broker lease.
    if (not isinstance(url, str) or len(url) > MAX_URL_BYTES
            or not url.startswith("https://") or any(ord(ch) < 33 or ord(ch) > 126 for ch in url)
            or any(marker in url for marker in ["?", "#", "\\"])):
        raise ValueError("MCP endpoint must be an HTTPS URL without a query or fragment")
    try:
        parsed = urllib.parse.urlsplit(url)
        port = parsed.port
    except ValueError:
        raise ValueError("MCP endpoint has an invalid host or port") from None
    if port == 0 or not re.fullmatch(r"[a-zA-Z0-9.-]+(?::[0-9]+)?", parsed.netloc):
        raise ValueError("MCP endpoint needs a DNS name or IPv4 address and must not contain user information")
    if not _URL_PATH.fullmatch(parsed.path):
        raise ValueError("MCP endpoint has an invalid URL path")


@dataclass(frozen=True)
class McpProfile:
    server_id: str
    binding_id: str
    url: str
    auth_mode: str
    header_name: str | None
    tools: frozenset[str]
    # Previously approved HTTP profiles have no protocol field. Don't change
    # those connections' handshake or request framing without new approval.
    protocol: str = LEGACY_VERSION

    def __post_init__(self):
        _validate_approval(self.server_id, self.binding_id, self.tools)
        validate_https_url(self.url)
        if self.protocol not in HTTP_PROTOCOLS:
            raise ValueError("invalid MCP HTTP protocol selection")
        if self.auth_mode not in ["none", "bearer", "header", "oauth"]:
            raise ValueError("invalid MCP authentication mode")
        if self.auth_mode == "header":
            header = self.header_name
            if (not isinstance(header, str) or not _HEADER_NAME.fullmatch(header)
                    or header.lower() in _TRANSPORT_HEADERS or header.lower().startswith("mcp-")):
                raise ValueError("MCP API key needs a non-reserved HTTP header name")
        elif self.header_name is not None:
            raise ValueError("an MCP header name requires header authentication")

    @classmethod
    def from_metadata(cls, value):
        if not isinstance(value, dict) or value.keys() - {"protocol"} != _METADATA_FIELDS:
            raise ValueError("invalid MCP server profile")
        return cls(value["server_id"], value["binding_id"], value["url"],
                   value["auth_mode"], value["header_name"], _parse_tools(value["tools"]), value.get("protocol", LEGACY_VERSION))

    def to_metadata(self):
        data = {
            "server_id": self.server_id,
            "binding_id": self.binding_id,
            "url": self.url,
            "auth_mode": self.auth_mode,
            "header_name": self.header_name,
            "tools": sorted(self.tools),
        }
        if self.protocol != LEGACY_VERSION:
            data["protocol"] = self.protocol
        return data

    @property
    def credential(self) -> CredentialRef | None:
        return None if self.auth_mode == "none" else CredentialRef.mcp_http(self.binding_id)

    def auth_spec(self) -> AuthSpec | None:
        credential = self.credential
        if credential is None:
            return None
        return AuthSpec(credential, "custom" if self.header_name else "bearer",
                        self.header_name, frozenset([self.url]))


@dataclass(frozen=True)
class McpStdioProfile:
    """A protected approval for exact argv and cwd, never an HTTP grant."""

    server_id: str
    binding_id: str
    command: InitVar[list[str]]
    cwd: str
    tools: frozenset[str]
    _argv: list[str] = field(init=False, repr=False)

    credential = None

    def __post_init__(self, command):
        _validate_approval(self.server_id, self.binding_id, self.tools)
        if not isinstance(command, list) or not 1 <= len(command) <= 32:
            raise ValueError("approve a local MCP command with an explicit argument list")
        argv = list(command)
        if not all(isinstance(value, str) and len(value) <= 4096 and all(char.isprintable() for char in value)
                   for value in [*argv, self.cwd]):
            raise ValueError("invalid MCP command arguments or working directory")
        # Reject search names and drive-relative input, without interpreting or
        # rewriting the path. The OS receives the exact approved lookup keys;
        # their spelling doesn't attest to the identity of a file.
        for value in [argv[0], self.cwd]:
            qualified = re.match(r"[A-Za-z]:[\\/]", value) if sys.platform == "win32" else value.startswith("/")
            if not qualified:
                raise ValueError("local MCP needs fully qualified executable and working directory names")
        if len(json.dumps({"argv": argv, "cwd": self.cwd}, ensure_ascii=False).encode("utf-8")) > 4096:
            raise ValueError("local MCP command and directory are too large")
        object.__setattr__(self, "_argv", argv)

    @property
    def argv(self) -> list[str]:
        # A launcher or metadata consumer gets its own ordered list, never a
        # writable reference to the snapshot that was approved and compared.
        return self._argv.copy()

    def to_metadata(self):
        return {"transport": "stdio", "server_id": self.server_id, "binding_id": self.binding_id,
                "argv": self.argv, "cwd": self.cwd, "tools": sorted(self.tools)}


McpServerProfile = McpProfile | McpStdioProfile


def profile_from_metadata(value):
    if isinstance(value, dict) and value.get("transport") == "stdio":
        if value.keys() != {"transport", "server_id", "binding_id", "argv", "cwd", "tools"}:
            raise ValueError("invalid local MCP server profile")
        return McpStdioProfile(value["server_id"], value["binding_id"], value["argv"], value["cwd"], _parse_tools(value["tools"]))
    return McpProfile.from_metadata(value)


def oauth_scopes(values: object) -> frozenset[str]:
    # OAuth scope-token grammar, including case-sensitive opaque names. Both
    # login and durable refresh verify this before displaying/storing scopes.
    if (not isinstance(values, list) or len(values) > _MAX_SCOPES
            or not all(_visible_ascii(scope, max_size=256) and '"' not in scope and "\\" not in scope for scope in values)):
        raise ValueError("invalid MCP OAuth scopes")
    return frozenset(values)


def oauth_callback_path(issuer):
    validate_https_url(issuer)
    # RFC 9700 mix-up fallback for issuers omitting `iss`: each issuer has a
    # distinct registered loopback path, even after all its grants are removed.
    return "/mcp/callback/" + hashlib.sha256(issuer.encode("ascii")).hexdigest()[:32]


def oauth_redirect_uri(issuer, port):
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("MCP OAuth requires a registered loopback callback port (1–65535)")
    return f"http://127.0.0.1:{port}{oauth_callback_path(issuer)}"


@dataclass(frozen=True)
class McpOAuthSettings:
    """Pinned registration, kept in the supervisor, not capability metadata."""

    issuer: str
    client_id: str
    callback_port: int

    def __post_init__(self):
        oauth_redirect_uri(self.issuer, self.callback_port)
        if not _visible_ascii(self.client_id, max_size=512):
            raise ValueError("MCP OAuth requires a pre-registered public client ID")


@dataclass(frozen=True)
class McpOAuthTokens:
    access_token: str = field(repr=False)
    refresh_token: str | None = field(repr=False)
    expires_at: float | None
    scopes: frozenset[str]

    def __post_init__(self):
        if (not _visible_ascii(self.access_token, max_size=MAX_SECRET_BYTES)
                or not _BEARER.fullmatch(self.access_token)
                or (self.refresh_token is not None and (
                    self.refresh_token == self.access_token or not _visible_ascii(self.refresh_token, max_size=MAX_SECRET_BYTES)))):
            raise ValueError("invalid MCP OAuth tokens")
        if self.expires_at is not None and (type(self.expires_at) not in [int, float]
                                            or not 0 <= self.expires_at <= 1e15 or not math.isfinite(self.expires_at)):
            raise ValueError("invalid MCP OAuth expiration time")
        if not isinstance(self.scopes, frozenset):
            raise ValueError("invalid MCP OAuth scopes")
        oauth_scopes(list(self.scopes))


@dataclass(frozen=True)
class McpOAuthGrant:
    """Durable version of one user's grant. Pending refreshes carry no tokens."""

    grant_id: str
    generation: int
    state: str
    token_endpoint: str
    tokens: McpOAuthTokens | None
    # Only a durable in-flight marker refers to a live, bounded lock slot.
    refresh_slot: int | None = None
    # Token-free markers keep consent, not credential bytes. Active grants
    # already have this fact in their token response; don't store it twice.
    retained_scopes: frozenset[str] | None = None

    def __post_init__(self):
        if (not isinstance(self.grant_id, str) or not _BINDING_ID.fullmatch(self.grant_id)
                or type(self.generation) is not int or self.generation < 1
                or self.state not in ["active", "refreshing", "reauth-required"]
                or (not isinstance(self.tokens, McpOAuthTokens) if self.state == "active" else self.tokens is not None)
                or (self.refresh_slot is not None and (
                    self.state != "refreshing" or type(self.refresh_slot) is not int
                    or not 0 <= self.refresh_slot < MAX_PROFILES))):
            raise ValueError("invalid MCP OAuth grant")
        validate_https_url(self.token_endpoint)
        if self.retained_scopes is not None:
            if self.state == "active" or not isinstance(self.retained_scopes, frozenset):
                raise ValueError("invalid retained MCP grant scopes")
            oauth_scopes(list(self.retained_scopes))

    def approved_scopes(self) -> frozenset[str] | None:
        # A marker written before consent retention has no recoverable scope
        # information. Unknown is not the same as an explicitly empty grant.
        return self.tokens.scopes if self.tokens is not None else self.retained_scopes

    def active_tokens(self) -> McpOAuthTokens:
        # Markers and retired grants have no leaseable bytes by construction.
        tokens = self.tokens
        if tokens is None:
            raise CredentialUnavailable("MCP sign-in is not active")
        return tokens


@dataclass(frozen=True)
class StoredMcpProfile:
    """Owner-only approval and credential state. Only McpProfile is delegated."""

    profile: McpServerProfile
    secret: str | None = field(repr=False)
    oauth: McpOAuthSettings | None = None
    grant: McpOAuthGrant | None = None

    def __post_init__(self):
        if isinstance(self.profile, McpStdioProfile):
            if self.secret is not None or self.oauth is not None or self.grant is not None:
                raise ValueError("local MCP profiles cannot contain a credential")
            return
        if self.profile.auth_mode == "oauth":
            if self.secret is not None or not isinstance(self.oauth, McpOAuthSettings):
                raise ValueError("MCP OAuth requires a pinned public registration, not a static credential")
            if self.grant is not None:
                if (not isinstance(self.grant, McpOAuthGrant)
                        or authorization_origin(self.grant.token_endpoint) != authorization_origin(self.oauth.issuer)):
                    raise ValueError("MCP token endpoint must be on the approved issuer's origin")
            return
        if self.oauth is not None or self.grant is not None:
            raise ValueError("MCP OAuth details require an OAuth profile")
        if self.profile.credential is None:
            if self.secret is not None:
                raise ValueError("anonymous MCP profiles cannot contain a credential")
            return
        value = self.secret
        if (not isinstance(value, str) or not 1 <= len(value) <= MAX_SECRET_BYTES
                or any(ord(ch) < 32 or ord(ch) > 126 for ch in value)
                or value != value.strip() or (self.profile.auth_mode == "bearer" and " " in value)):
            raise ValueError("invalid MCP credential value")
