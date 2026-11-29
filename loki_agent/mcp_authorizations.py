"""User-delegated MCP OAuth for pre-registered public clients.

Provider OAuth has fixed endpoints. An MCP peer can advertise endpoints, but
it can't grant authority to dial another origin or receive a token. Before
consent the owner pins the resource and issuer, then discovers only on those
origins. Later refresh uses the exact approved token endpoint recorded at
exchange time, not discovery from a running tool call.
"""

from __future__ import annotations

import asyncio
import time
import urllib.parse
from dataclasses import dataclass, replace

from . import authentications, http_challenges, http_client, mcp_clients, mcp_headers, mcp_messages, mcp_profiles, oauth_logins
from .oauth_logins import OAuthLoginError


_MAX_BYTES = 256 * 1024


def _on_origin(url, approved, purpose):
    try:
        mcp_profiles.validate_https_url(url)
        if authentications.authorization_origin(url) != authentications.authorization_origin(approved):
            raise ValueError("unexpected origin")
    except (ValueError, authentications.CredentialError):
        raise OAuthLoginError(f"MCP {purpose} must be an HTTPS URL on the approved origin") from None
    return url


def _json(response, purpose):
    if response.truncated or response.header("content-type").split(";", 1)[0].strip().lower() != "application/json":
        raise OAuthLoginError(f"Invalid MCP {purpose} response")

    try:
        http_client.require_plain_response(response.status, response.headers)
        value = mcp_messages.decode_json(response.body)
    except (OSError, mcp_messages.McpError):
        raise OAuthLoginError(f"Invalid MCP {purpose} response") from None
    if not isinstance(value, dict):
        raise OAuthLoginError(f"Invalid MCP {purpose} response")
    return value


def _well_known(url, suffix):
    parsed = urllib.parse.urlsplit(url)
    return f"https://{parsed.netloc}{suffix}{parsed.path.removesuffix('/')}"


async def _metadata(candidates, purpose, request):
    for url in candidates:
        try:
            response = await request(
                "GET", url, headers_in={"Accept": "application/json"}, max_bytes=_MAX_BYTES, retry_max_attempts=1,
                on_response_headers=http_client.require_plain_response,
            )
        except Exception:
            raise OAuthLoginError(f"Could not read MCP {purpose}") from None
        if response.status == 404:
            continue
        if response.status != 200:
            raise OAuthLoginError(f"MCP {purpose} returned HTTP {response.status}")
        return _json(response, purpose)
    raise OAuthLoginError(f"MCP {purpose} was not found")


async def _challenge(profile: mcp_profiles.McpProfile, stream) -> dict[str, str]:
    # Probe without a credential or tool call. In auto mode the same rejected
    # discovery response that permits a connection to use initialize permits
    # OAuth to seek the legacy server's challenge there, on the same endpoint.
    try:
        for request_id, protocol in enumerate(mcp_clients.discovery_protocols(profile.protocol), 1):
            message = mcp_messages.discovery_request(protocol, request_id)
            headers = mcp_headers.request_headers(protocol, message)
            async with stream("POST", profile.url, body=mcp_messages.encode(message), max_bytes=_MAX_BYTES, headers_in=headers) as response:
                mcp_clients.check_framing(response)
                if 300 <= response.status < 400:
                    raise OAuthLoginError("MCP OAuth discovery will not follow a redirect")
                if response.status == 401:
                    return http_challenges.bearer_challenge(response.header("www-authenticate"))
                if (profile.protocol == "auto" and protocol == mcp_messages.STATELESS_VERSION
                        and await mcp_clients.rejects_stateless_discovery(response)):
                    continue
                return {}
    except http_challenges.ChallengeError:
        raise OAuthLoginError("Invalid MCP authentication challenge") from None
    except OAuthLoginError:
        raise
    except Exception:
        raise OAuthLoginError("Could not contact the approved MCP server for authorization") from None
    raise OAuthLoginError("MCP server did not select a supported protocol")


@dataclass(frozen=True)
class McpAuthorization:
    authorization_endpoint: str
    token_endpoint: str
    require_issuer: bool
    challenged_scopes: frozenset[str]
    supported_scopes: frozenset[str]


def _scope_string(value: object) -> frozenset[str]:
    if not isinstance(value, str):
        raise ValueError("invalid scope string")
    return mcp_profiles.oauth_scopes(value.split(" "))


async def discover(profile: mcp_profiles.McpProfile, settings: mcp_profiles.McpOAuthSettings, *, request=None, stream=None) -> McpAuthorization:
    request = request or http_client.async_http_request
    challenge = await _challenge(profile, stream or http_client.async_http_stream)
    if "resource_metadata" in challenge:
        resource_urls = [_on_origin(challenge["resource_metadata"], profile.url, "protected resource metadata")]
    else:
        parsed = urllib.parse.urlsplit(profile.url)
        suffix = "/.well-known/oauth-protected-resource"
        resource_urls = list(dict.fromkeys([_well_known(profile.url, suffix), f"https://{parsed.netloc}{suffix}"]))
    resource = await _metadata(resource_urls, "protected resource metadata", request)
    if resource.get("resource") != profile.url:
        raise OAuthLoginError("MCP protected resource metadata does not match the approved endpoint")
    issuers = resource.get("authorization_servers")
    if not isinstance(issuers, list) or settings.issuer not in issuers:
        raise OAuthLoginError("MCP server did not advertise the approved OAuth issuer")
    try:
        challenged = _scope_string(challenge["scope"]) if "scope" in challenge else frozenset()
        supported = mcp_profiles.oauth_scopes(resource.get("scopes_supported", [])) if not challenged else frozenset()
    except ValueError:
        raise OAuthLoginError("MCP server reported invalid OAuth scopes") from None

    # RFC 8414 and OIDC use different well-known locations for path issuers.
    oidc = "/.well-known/openid-configuration"
    endpoints = list(dict.fromkeys([
        _well_known(settings.issuer, "/.well-known/oauth-authorization-server"),
        _well_known(settings.issuer, oidc),
        settings.issuer.removesuffix("/") + oidc,
    ]))
    metadata = await _metadata(endpoints, "authorization server metadata", request)
    if metadata.get("issuer") != settings.issuer:
        raise OAuthLoginError("MCP authorization server metadata does not match the approved issuer")
    pkce = metadata.get("code_challenge_methods_supported")
    if not isinstance(pkce, list) or "S256" not in pkce:
        raise OAuthLoginError("MCP authorization server must advertise S256 PKCE")
    methods = metadata.get("token_endpoint_auth_methods_supported")
    if not isinstance(methods, list) or "none" not in methods:
        raise OAuthLoginError("MCP authorization server must advertise public clients without a client secret")
    grants = metadata.get("grant_types_supported", ["authorization_code"])
    if not isinstance(grants, list) or "authorization_code" not in grants:
        raise OAuthLoginError("MCP authorization server must support authorization code grants")
    require_issuer = metadata.get("authorization_response_iss_parameter_supported", False)
    if type(require_issuer) is not bool:
        raise OAuthLoginError("Invalid MCP issuer response policy")
    return McpAuthorization(
        _on_origin(metadata.get("authorization_endpoint"), settings.issuer, "authorization endpoint"),
        _on_origin(metadata.get("token_endpoint"), settings.issuer, "token endpoint"),
        require_issuer, challenged, supported,
    )


async def _post_token(endpoint, parameters, request):
    return await (request or http_client.async_http_request)(
        "POST", endpoint, body=urllib.parse.urlencode(parameters).encode("ascii"),
        headers_in={"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"},
        max_bytes=_MAX_BYTES, retry_max_attempts=1, on_response_headers=http_client.require_plain_response,
    )


def _tokens(response, scopes, *, allow_default_scopes=False, now=None):
    data = _json(response, "token")
    if not isinstance(data.get("token_type"), str) or data["token_type"].lower() != "bearer":
        raise OAuthLoginError("MCP authorization server did not issue a Bearer token")
    seconds = data.get("expires_in")
    if seconds is not None and (type(seconds) is not int or not 0 < seconds <= 2**31 - 1):
        raise OAuthLoginError("MCP authorization server returned an invalid token lifetime")
    expires = (time.time() if now is None else now) + seconds if seconds is not None else None
    try:
        granted = _scope_string(data["scope"]) if "scope" in data else scopes
        if not allow_default_scopes and not granted.issubset(scopes):
            raise ValueError("unexpected scopes")
        return mcp_profiles.McpOAuthTokens(data.get("access_token"), data.get("refresh_token"), expires, granted)
    except ValueError:
        raise OAuthLoginError("MCP authorization server returned invalid tokens or unexpected scopes") from None


async def start_login(
        profile: mcp_profiles.McpProfile, settings: mcp_profiles.McpOAuthSettings,
        authorization: McpAuthorization, scopes: frozenset[str], *, request=None,
):
    endpoint = _on_origin(authorization.token_endpoint, settings.issuer, "token endpoint")
    authorization_url = _on_origin(authorization.authorization_endpoint, settings.issuer, "authorization endpoint")

    def authorize(redirect, pkce, state):
        parameters = {
            "client_id": settings.client_id, "resource": profile.url, "redirect_uri": redirect,
            "response_type": "code", "state": state,
            "code_challenge": pkce.challenge, "code_challenge_method": "S256",
        }
        if scopes:
            parameters["scope"] = " ".join(sorted(scopes))
        return f"{authorization_url}?{urllib.parse.urlencode(parameters)}"

    async def exchange(code, redirect, pkce, _state):
        try:
            response = await _post_token(endpoint, {
                "grant_type": "authorization_code", "code": code, "redirect_uri": redirect,
                "client_id": settings.client_id, "code_verifier": pkce.verifier, "resource": profile.url,
            }, request)
        except Exception:
            raise OAuthLoginError("MCP token exchange failed") from None
        if response.status != 200:
            raise OAuthLoginError(f"MCP token exchange returned HTTP {response.status}")
        return _tokens(response, scopes, allow_default_scopes=not scopes)

    return await oauth_logins._start_browser_login(
        "MCP", mcp_profiles.oauth_callback_path(settings.issuer), [settings.callback_port], "127.0.0.1",
        authorize, exchange, issuer=settings.issuer, require_issuer=authorization.require_issuer,
    )


async def refresh(
        profile: mcp_profiles.McpProfile, settings: mcp_profiles.McpOAuthSettings,
        grant: mcp_profiles.McpOAuthGrant, *, request=None, now=None,
) -> mcp_profiles.McpOAuthTokens:
    try:
        endpoint = _on_origin(grant.token_endpoint, settings.issuer, "token endpoint")
    except OAuthLoginError:
        raise authentications.RefreshPermanentError("MCP token endpoint no longer matches the approved issuer") from None
    previous = grant.active_tokens()
    refresh_token = previous.refresh_token
    if refresh_token is None:
        raise authentications.RefreshPermanentError("MCP sign-in has no refresh token")
    try:
        response = await _post_token(endpoint, {
            "grant_type": "refresh_token", "refresh_token": refresh_token,
            "client_id": settings.client_id, "resource": profile.url,
        }, request)
    except asyncio.CancelledError:
        raise
    except http_client.HttpRequestDeliveryError as error:
        raise authentications.RefreshTransientError(
            "MCP token refresh could not be delivered", request_may_have_been_sent=error.request_may_have_been_sent,
        ) from None
    except Exception:
        raise authentications.RefreshIndeterminateError("MCP token refresh did not complete") from None
    if response.status in [400, 401, 403]:
        raise authentications.RefreshPermanentError("MCP token refresh was rejected; sign in again")
    if response.status != 200:
        raise authentications.RefreshIndeterminateError("MCP token refresh did not complete")
    try:
        tokens = _tokens(response, previous.scopes, now=now)
    except OAuthLoginError:
        raise authentications.RefreshIndeterminateError("MCP token refresh returned invalid credentials") from None
    if tokens.access_token == refresh_token or tokens.refresh_token == previous.access_token:
        # Preserve the boundary across generations too: resource servers see
        # access tokens, while refresh tokens belong only to the issuer exchange.
        raise authentications.RefreshIndeterminateError("MCP issuer reused a token in the wrong role")
    # Public-client MCP refresh tokens rotate. A missing or repeated token
    # doesn't prove that the consumed token is safe to use a second time.
    if tokens.refresh_token == refresh_token:
        tokens = replace(tokens, refresh_token=None)
    return tokens
