"""Approved MCP routes shared by storage, delegation, and the HTTP client.

A provider connection descriptor is not sufficient: it can be restored from a
chat and does not authorize remote tools. The supervisor reads these profiles
from protected storage and delegates only their non-secret fields. A binding
identifies one approval, not the display name that a later approval may reuse.
"""

from __future__ import annotations

import re
import urllib.parse
from dataclasses import dataclass, field

from .authentications import AuthSpec, CredentialRef


MAX_PROFILES = 8
MAX_PROFILE_TOOLS = 16
MAX_URL_BYTES = 2048
MAX_SECRET_BYTES = 4096

_SERVER_ID = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_BINDING_ID = re.compile(r"[0-9a-f]{32}")
_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_HEADER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}")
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


def _validate_url(url):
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


@dataclass(frozen=True)
class McpProfile:
    server_id: str
    binding_id: str
    url: str
    auth_mode: str
    header_name: str | None
    tools: frozenset[str]

    def __post_init__(self):
        validate_server_id(self.server_id)
        if not isinstance(self.binding_id, str) or not _BINDING_ID.fullmatch(self.binding_id):
            raise ValueError("invalid MCP server binding")
        _validate_url(self.url)
        if self.auth_mode not in ["none", "bearer", "header"]:
            raise ValueError("invalid MCP authentication mode")
        if self.auth_mode == "header":
            header = self.header_name
            if (not isinstance(header, str) or not _HEADER_NAME.fullmatch(header)
                    or header.lower() in _TRANSPORT_HEADERS or header.lower().startswith("mcp-")):
                raise ValueError("MCP API key needs a non-reserved HTTP header name")
        elif self.header_name is not None:
            raise ValueError("an MCP header name requires header authentication")
        if (not isinstance(self.tools, frozenset) or not 1 <= len(self.tools) <= MAX_PROFILE_TOOLS
                or not all(valid_tool_name(name) for name in self.tools)):
            raise ValueError(f"approve between 1 and {MAX_PROFILE_TOOLS} exact MCP tool names")

    @classmethod
    def from_metadata(cls, value):
        if not isinstance(value, dict) or value.keys() != _METADATA_FIELDS:
            raise ValueError("invalid MCP server profile")
        tools = value["tools"]
        if (not isinstance(tools, list) or not 1 <= len(tools) <= MAX_PROFILE_TOOLS
                or not all(valid_tool_name(name) for name in tools) or len(set(tools)) != len(tools)):
            raise ValueError("invalid MCP tool allowlist")
        return cls(value["server_id"], value["binding_id"], value["url"],
                   value["auth_mode"], value["header_name"], frozenset(tools))

    def to_metadata(self):
        return {
            "server_id": self.server_id,
            "binding_id": self.binding_id,
            "url": self.url,
            "auth_mode": self.auth_mode,
            "header_name": self.header_name,
            "tools": sorted(self.tools),
        }

    @property
    def credential(self):
        return None if self.auth_mode == "none" else CredentialRef.mcp_http(self.binding_id)

    def auth_spec(self):
        if self.credential is None:
            return None
        return AuthSpec(self.credential, "custom" if self.header_name else "bearer",
                        self.header_name, frozenset([self.url]))


@dataclass(frozen=True)
class StoredMcpProfile:
    """Owner-only pair. Only the credential store and broker consume the secret."""

    profile: McpProfile
    secret: str | None = field(repr=False)

    def __post_init__(self):
        if self.profile.credential is None:
            if self.secret is not None:
                raise ValueError("anonymous MCP profiles cannot contain a credential")
            return
        value = self.secret
        if (not isinstance(value, str) or not 1 <= len(value) <= MAX_SECRET_BYTES
                or any(ord(ch) < 32 or ord(ch) > 126 for ch in value)
                or value != value.strip() or (self.profile.auth_mode == "bearer" and " " in value)):
            raise ValueError("invalid MCP credential value")
