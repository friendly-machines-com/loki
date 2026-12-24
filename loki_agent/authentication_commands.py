"""User-facing persistent authentication commands.

Authentication is deliberately a supervisor command, not a terminal session
operation and not an ACP method.  Both frontends consume the same resulting
credential store on their next startup.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import getpass
import json
import secrets
import sys
import warnings
import webbrowser

from . import authentications, credential_storages, diagnostics, google_subscriptions, mcp_authorizations, mcp_profiles, oauth_logins


def _parser(program):
    parser = argparse.ArgumentParser(prog=f"{program} auth")
    commands = parser.add_subparsers(dest="command", required=True)
    providers = authentications.LOGIN_PROVIDERS.values()

    login = commands.add_parser(
        "login", help="sign in to a provider")
    login.add_argument("provider", choices=providers)
    login.add_argument(
        "--client-id",
        help="override the bundled Anthropic OAuth client ID (Anthropic only)",
    )
    method = login.add_mutually_exclusive_group()
    method.add_argument(
        "--device-code",
        action="store_true",
        help="use the headless/device-code flow",
    )
    method.add_argument(
        "--no-browser",
        action="store_true",
        help="print the browser URL without trying to open it",
    )

    status = commands.add_parser(
        "status", help="show persistent login status")
    status.add_argument(
        "provider", nargs="?", choices=providers)

    logout = commands.add_parser(
        "logout", help="remove a persistent login")
    logout.add_argument("provider", choices=providers)

    mcp = commands.add_parser("mcp", help="manage approved MCP servers")
    mcp_commands = mcp.add_subparsers(dest="mcp_command", required=True)
    add = mcp_commands.add_parser("add", help="approve an HTTPS server and specific tools")
    add.add_argument("server_id")
    add.add_argument("--url", required=True)
    add.add_argument("--auth", choices=["none", "bearer", "header", "oauth"], required=True)
    add.add_argument("--protocol", choices=mcp_profiles.HTTP_PROTOCOLS, default="auto",
                     help="HTTP protocol revision (default: probe with server/discover)")
    add.add_argument("--header-name", help="API key header for --auth header")
    add.add_argument("--tool", action="append", required=True, help="exact server tool name; repeat to approve more")
    add.add_argument("--issuer", help="pinned HTTPS issuer for --auth oauth")
    add.add_argument("--client-id", help="pre-registered public client ID for --auth oauth")
    add.add_argument("--callback-port", type=int, help="registered loopback port for --auth oauth")
    local = mcp_commands.add_parser("add-stdio", help="approve a local stdio program and specific tools")
    local.add_argument("server_id")
    local.add_argument("--cwd", required=True, help="explicit working directory for the server")
    local.add_argument("--tool", action="append", required=True, help="exact server tool name; repeat to approve more")
    local.add_argument("argv", nargs="+", metavar="COMMAND", help="fully qualified executable and arguments after --")
    mcp_commands.add_parser("list", help="list approvals without connecting")
    remove = mcp_commands.add_parser("remove", help="remove a server approval")
    remove.add_argument("server_id")
    redirect = mcp_commands.add_parser("redirect-uri", help="print the loopback URI to register with an OAuth issuer")
    redirect.add_argument("--issuer", required=True)
    redirect.add_argument("--callback-port", type=int, required=True)
    mcp_login = mcp_commands.add_parser("login", help="sign in to an approved OAuth server")
    mcp_login.add_argument("server_id")
    mcp_login.add_argument("--scope", action="append", help="request an explicit OAuth scope; repeat for more")
    mcp_login.add_argument("--no-browser", action="store_true", help="print the authorization URL without opening it")
    mcp_logout = mcp_commands.add_parser("logout", help="remove a local MCP sign-in without removing server approval")
    mcp_logout.add_argument("server_id")
    return parser


def _confirm_mcp_approval(
        profile: mcp_profiles.McpServerProfile, storage: credential_storages.JsonCredentialStorage,
        details: list[str],
) -> bool:
    # Only the out-of-session command can approve these bindings. Share the
    # consent step, not transport selection or secret collection.
    if not sys.stdin.isatty():
        raise ValueError("MCP server approval requires an interactive terminal")
    if storage.load_mcp_profile(profile.server_id) is not None:
        raise ValueError("MCP server already exists; remove it before adding it again")
    for line in details:
        print(line)
    print(f"Allow these tools to receive data and act: {', '.join(sorted(profile.tools))}")
    if input("Approve this server? [y/N] ").strip().lower() in {"y", "yes"}:
        return True
    diagnostics.report("MCP server not approved.")
    return False


async def _approve_mcp_http(arguments, storage: credential_storages.JsonCredentialStorage, binding: str, tools: frozenset[str]) -> int:
    profile = mcp_profiles.McpProfile(arguments.server_id, binding, arguments.url,
                                      arguments.auth, arguments.header_name, tools, arguments.protocol)
    issuer = arguments.issuer
    client_id = arguments.client_id
    callback_port = arguments.callback_port
    registration = None
    if profile.auth_mode == "oauth":
        if not isinstance(issuer, str) or not isinstance(client_id, str) or type(callback_port) is not int:
            raise ValueError("MCP OAuth requires --issuer, --client-id, and --callback-port")
        registration = mcp_profiles.McpOAuthSettings(issuer, client_id, callback_port)
    elif any(item is not None for item in [issuer, client_id, callback_port]):
        raise ValueError("MCP OAuth registration options require --auth oauth")

    auth = profile.header_name or profile.auth_mode
    details = [f"MCP endpoint: {profile.url}", f"Authentication: {auth}"]
    if registration is not None:
        details.append(f"OAuth issuer: {registration.issuer}")
        redirect = mcp_profiles.oauth_redirect_uri(registration.issuer, registration.callback_port)
        details.append(f"Registered redirect URI: {redirect}")
    if not _confirm_mcp_approval(profile, storage, details):
        return 1

    secret = None
    if profile.auth_mode in ["bearer", "header"]:
        # getpass otherwise falls back to visible input on some terminals.
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            secret = getpass.getpass("MCP credential: ")
    await storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(profile, secret, registration))
    if registration is not None:
        print(f"MCP server approved. Use auth mcp login {profile.server_id} before starting Loki.")
    else:
        print(f"MCP server approved. In a new Loki runtime, use /mcp connect {profile.server_id}.")
    return 0


async def _approve_mcp_stdio(arguments, storage: credential_storages.JsonCredentialStorage, binding: str, tools: frozenset[str]) -> int:
    profile = mcp_profiles.McpStdioProfile(arguments.server_id, binding, arguments.argv, arguments.cwd, tools)
    details = [f"MCP stdio command: {json.dumps(profile.argv)}", f"Working directory: {json.dumps(profile.cwd)}"]
    if not _confirm_mcp_approval(profile, storage, details):
        return 1
    await storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(profile, None))
    print(f"MCP server approved. In a new Loki runtime, use /mcp connect {profile.server_id}.")
    return 0


async def _manage_mcp(arguments, storage: credential_storages.JsonCredentialStorage) -> int:
    if arguments.mcp_command == "list":
        approvals = storage.load_mcp_profiles()
        if not approvals:
            print("No approved MCP servers.")
        for stored in sorted(approvals, key=lambda entry: entry.profile.server_id):
            profile = stored.profile
            if isinstance(profile, mcp_profiles.McpStdioProfile):
                print(f"{profile.server_id}: {json.dumps(profile.argv)} (stdio) — {', '.join(sorted(profile.tools))}")
                continue
            status = profile.auth_mode
            if status == "oauth":
                grant = stored.grant
                state = None if grant is None else grant.state
                status = {"active": "OAuth; signed in", "refreshing": "OAuth; refresh pending"}.get(state, "OAuth; sign-in required")
            print(f"{profile.server_id}: {profile.url} ({status}) — {', '.join(sorted(profile.tools))}")
        return 0
    try:
        mcp_profiles.validate_server_id(arguments.server_id)
        if arguments.mcp_command == "login":
            return await _login_mcp(arguments, storage)
        if arguments.mcp_command == "logout":
            removed = await storage.remove_mcp_login(arguments.server_id)
            print("MCP sign-in removed locally." if removed else "MCP server is not signed in.")
            return 0
        if arguments.mcp_command == "remove":
            removed = await storage.remove_mcp_profile(arguments.server_id)
            if not removed:
                diagnostics.report("No such MCP server.")
                return 1
            print("Removed MCP server. Disconnect it in any open chats.")
            return 0
        if arguments.mcp_command not in ["add", "add-stdio"]:
            raise ValueError("unknown MCP management command")
        tools: frozenset[str] = frozenset(arguments.tool)
        if len(tools) != len(arguments.tool):
            raise ValueError("approve each MCP tool only once")
        binding = secrets.token_hex(16)
        if arguments.mcp_command == "add-stdio":
            return await _approve_mcp_stdio(arguments, storage, binding, tools)
        return await _approve_mcp_http(arguments, storage, binding, tools)
    except getpass.GetPassWarning:
        raise credential_storages.CredentialStorageError("masked input is unavailable") from None
    except EOFError:
        diagnostics.report("MCP sign-in cancelled." if arguments.mcp_command == "login" else "MCP server not approved.")
        return 1
    except ValueError as error:
        raise credential_storages.CredentialStorageError(str(error)) from None


def _time_text(value):
    if value is None:
        return "unknown"
    try:
        return datetime.datetime.fromtimestamp(
            value, tz=datetime.timezone.utc
        ).isoformat()
    except (OverflowError, OSError, ValueError):
        return f"timestamp {value:g}"


async def _complete_browser_login(login, *, no_browser, provider):
    try:
        print("Open this URL in a browser:")
        print(login.authorization_url)
        if not no_browser:
            try:
                # The standard library's system-browser launcher is synchronous.
                # A text-mode browser must not block the loop that serves its callback.
                opened = await asyncio.to_thread(webbrowser.open, login.authorization_url, new=2)
            except (OSError, webbrowser.Error):
                opened = False
            if not opened:
                diagnostics.report("The browser could not be opened automatically; use the URL above.")
        diagnostics.report(f"Waiting for {provider} authorization...", severity="info")
        return await login.complete()
    finally:
        # Cancellation can arrive during browser launch, before complete().
        await login.aclose()


async def _login_mcp(arguments, storage: credential_storages.JsonCredentialStorage) -> int:
    if not sys.stdin.isatty():
        raise oauth_logins.OAuthLoginError("MCP sign-in requires an interactive terminal")
    not_approved = "no approved MCP OAuth server with that name"
    stored = storage.load_mcp_profile(arguments.server_id)
    if stored is None:
        raise oauth_logins.OAuthLoginError(not_approved)
    profile = stored.profile
    registration = stored.oauth
    if not isinstance(profile, mcp_profiles.McpProfile) or registration is None:
        raise oauth_logins.OAuthLoginError(not_approved)
    requested = mcp_profiles.oauth_scopes(arguments.scope or [])
    authorization = await mcp_authorizations.discover(profile, registration)
    scopes = (requested or authorization.supported_scopes) | authorization.challenged_scopes
    grant = stored.grant
    if grant is not None:
        # Refresh may have removed the token bytes, but not consent. Unknown
        # legacy consent cannot be silently replaced with a smaller grant.
        previous_scopes = grant.approved_scopes()
        if previous_scopes is None:
            raise oauth_logins.OAuthLoginError("Previous MCP scopes are unknown; sign out before starting a new grant")
        scopes = scopes | previous_scopes
    mcp_profiles.oauth_scopes(list(scopes))
    print(f"MCP endpoint: {profile.url}\nOAuth issuer: {registration.issuer}")
    print("Requested scopes: " + (", ".join(sorted(scopes)) if scopes else "authorization server defaults"))
    if input("Continue to browser authorization? [y/N] ").strip().lower() not in {"y", "yes"}:
        diagnostics.report("MCP sign-in cancelled.")
        return 1
    login = await mcp_authorizations.start_login(profile, registration, authorization, scopes)
    tokens = await _complete_browser_login(login, no_browser=arguments.no_browser, provider="MCP")
    await storage.store_mcp_login(stored, authorization.token_endpoint, tokens)
    print(f"MCP sign-in saved for {profile.server_id}. Start a new Loki runtime to use it.")
    return 0


async def _login_openai(arguments, storage):
    if arguments.client_id is not None:
        diagnostics.report("--client-id is only supported for Anthropic login.")
        return 2
    if arguments.device_code:
        authorization = (
            await oauth_logins.request_openai_device_authorization())
        print("Open this URL in a browser:")
        print(authorization.verification_url)
        print("Enter this one-time code:")
        print(authorization.user_code)
        diagnostics.report("Waiting for OpenAI authorization...", severity="info")
        tokens = await oauth_logins.complete_openai_device_login(
            authorization)
    else:
        login = await oauth_logins.start_openai_browser_login()
        tokens = await _complete_browser_login(login, no_browser=arguments.no_browser, provider="OpenAI")

    await storage.store_openai_login(tokens)
    print("Logged in: OpenAI ChatGPT subscription")
    if tokens.account_id:
        print(f"Account: {tokens.account_id!r}")
    print(f"Credentials: {storage.file_path!r}")
    return 0


def _show_openai_status(stored):
    if stored is None:
        print("OpenAI ChatGPT subscription: not logged in")
        return 1
    if stored.state != "active" or stored.tokens is None:
        print(
            "OpenAI ChatGPT subscription: login required "
            f"({stored.state})")
        return 1
    print("OpenAI ChatGPT subscription: logged in")
    if stored.tokens.account_id:
        print(f"Account: {stored.tokens.account_id!r}")
    print(f"Access token expires: {_time_text(stored.tokens.expires_at)}")
    print(f"Last refresh: {_time_text(stored.tokens.last_refresh)}")
    return 0


async def _login_anthropic(arguments, storage):
    if arguments.device_code:
        diagnostics.report("Anthropic does not offer a device-code flow; use the browser "
                           "flow (optionally with --no-browser).")
        return 2
    login = await oauth_logins.start_anthropic_browser_login(client_id=arguments.client_id)
    tokens = await _complete_browser_login(login, no_browser=arguments.no_browser, provider="Anthropic")

    await storage.store_anthropic_login(tokens)
    print("Logged in: Anthropic subscription")
    if tokens.account is not None:
        identity = tokens.account.email_address or tokens.account.uuid
        print(f"Account: {identity!r}")
    print(f"Credentials: {storage.file_path!r}")
    return 0


def _show_anthropic_status(stored):
    if stored is None:
        print("Anthropic subscription: not logged in")
        return 1
    if stored.state != "active" or stored.tokens is None:
        print("Anthropic subscription: no active login")
        return 1
    print("Anthropic subscription: logged in")
    if stored.tokens.account is not None:
        identity = (
            stored.tokens.account.email_address
            or stored.tokens.account.uuid)
        print(f"Account: {identity!r}")
    print(f"Access token expires: {_time_text(stored.tokens.expires_at)}")
    print(f"Last refresh: {_time_text(stored.tokens.last_refresh)}")
    return 0


async def _login_google_ai(arguments, storage):
    if arguments.client_id is not None or arguments.device_code:
        diagnostics.report("Google AI Ultra uses browser sign-in with Loki's own registration.")
        return 2
    login = await oauth_logins.start_google_ai_browser_login()
    tokens = await _complete_browser_login(login, no_browser=arguments.no_browser,
                                           provider=google_subscriptions.PROVIDER_NAME)
    await storage.store_google_ai_login(tokens)
    print("Logged in: Google AI Ultra")
    return 0


def _show_google_ai_status(stored):
    if google_subscriptions.OAUTH_CLIENT_ID is None:
        print("Google AI Ultra: sign-in is not available yet")
        return 1
    if stored is None or stored.state != "active" or stored.tokens is None or (
            stored.tokens.client_id != google_subscriptions.OAUTH_CLIENT_ID
            or stored.tokens.scope != google_subscriptions.QUOTA_SCOPE):
        print("Google AI Ultra: no active login")
        return 1
    print("Google AI Ultra: logged in")
    print(f"Access token expires: {_time_text(stored.tokens.expires_at)}")
    return 0


def _show_combined_status(storage):
    statuses = storage.load_subscription_statuses()
    codes = []
    show_status = {"openai": _show_openai_status, "anthropic": _show_anthropic_status}
    if google_subscriptions.OAUTH_CLIENT_ID is not None:
        show_status[google_subscriptions.PROVIDER_ID] = _show_google_ai_status
    for provider, show in show_status.items():
        stored = statuses[provider]
        if isinstance(stored, credential_storages.CredentialStorageError):
            diagnostics.report(f"{provider}: saved login is invalid; log in again")
            codes.append(2)
        else:
            codes.append(show(stored))
    # A healthy provider is sufficient. Without one, a read error is more
    # informative than the ordinary "not logged in" result.
    return 0 if 0 in codes else max(codes)


async def run(arguments, *, program="loki", storage=None):
    parsed = _parser(program).parse_args(arguments)
    if parsed.command == "mcp" and parsed.mcp_command == "redirect-uri":
        # Registration may precede all Loki setup; no storage or network is
        # needed to compute the exact callback the listener will accept.
        try:
            print(mcp_profiles.oauth_redirect_uri(parsed.issuer, parsed.callback_port))
        except ValueError as error:
            raise oauth_logins.OAuthLoginError(str(error)) from None
        return 0
    credential_storage = (
        storage if storage is not None else credential_storages.JsonCredentialStorage())
    try:
        if parsed.command == "mcp":
            return await _manage_mcp(parsed, credential_storage)
        if parsed.command == "login":
            if parsed.provider == "anthropic":
                return await _login_anthropic(parsed, credential_storage)
            if parsed.provider == google_subscriptions.PROVIDER_ID:
                return await _login_google_ai(parsed, credential_storage)
            return await _login_openai(parsed, credential_storage)
        if parsed.command == "status":
            if parsed.provider == "anthropic":
                return _show_anthropic_status(credential_storage.load_anthropic_subscription())
            if parsed.provider == "openai":
                return _show_openai_status(credential_storage.load_openai_subscription())
            if parsed.provider == google_subscriptions.PROVIDER_ID:
                return _show_google_ai_status(credential_storage.load_google_ai_subscription())
            return _show_combined_status(credential_storage)
        if parsed.command == "logout":
            if parsed.provider == google_subscriptions.PROVIDER_ID:
                removed = await credential_storage.remove_google_ai_subscription()
                print("Logged out: Google AI Ultra" if removed else "Google AI Ultra: not logged in")
                return 0
            if parsed.provider == "anthropic":
                removed = await credential_storage.remove_anthropic_subscription()
                if removed:
                    print("Logged out: Anthropic subscription")
                else:
                    print("Anthropic subscription: not logged in")
                return 0
            removed = await credential_storage.remove_openai_subscription()
            if removed:
                print("Logged out: OpenAI ChatGPT subscription")
            else:
                print("OpenAI ChatGPT subscription: not logged in")
            return 0
        raise AssertionError("unhandled authentication command")
    finally:
        if storage is None:
            credential_storage.close()


def main(arguments, *, program="loki") -> int:
    try:
        return asyncio.run(run(arguments, program=program))
    except KeyboardInterrupt:
        diagnostics.report("Authentication cancelled.")
        return 130
    except (
            credential_storages.CredentialStorageError,
            oauth_logins.OAuthLoginError,
    ) as error:
        diagnostics.report("Authentication error:", error)
        return 2
