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
import secrets
import sys
import warnings
import webbrowser

from . import credential_storages, mcp_profiles, oauth_logins


def _parser(program):
    parser = argparse.ArgumentParser(prog=f"{program} auth")
    commands = parser.add_subparsers(dest="command", required=True)

    login = commands.add_parser(
        "login", help="sign in to a provider")
    login.add_argument("provider", choices=["openai", "anthropic"])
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
        "provider", nargs="?", choices=["openai", "anthropic"])

    logout = commands.add_parser(
        "logout", help="remove a persistent login")
    logout.add_argument("provider", choices=["openai", "anthropic"])

    mcp = commands.add_parser("mcp", help="manage approved MCP servers")
    mcp_commands = mcp.add_subparsers(dest="mcp_command", required=True)
    add = mcp_commands.add_parser("add", help="approve an HTTPS server and specific tools")
    add.add_argument("server_id")
    add.add_argument("--url", required=True)
    add.add_argument("--auth", choices=["none", "bearer", "header"], required=True)
    add.add_argument("--header-name", help="API key header for --auth header")
    add.add_argument("--tool", action="append", required=True, help="exact server tool name; repeat to approve more")
    mcp_commands.add_parser("list", help="list approvals without connecting")
    remove = mcp_commands.add_parser("remove", help="remove a server approval")
    remove.add_argument("server_id")
    return parser


async def _manage_mcp(arguments, storage):
    # Only the out-of-session command can approve these bindings. Model/provider
    # destination prompts can neither create nor widen a remote tool grant.
    if arguments.mcp_command == "list":
        profiles = storage.load_mcp_profiles()
        if not profiles:
            print("No approved MCP servers.")
        for profile in sorted(profiles, key=lambda profile: profile.server_id):
            print(f"{profile.server_id}: {profile.url} ({profile.auth_mode}) — {', '.join(sorted(profile.tools))}")
        return 0
    try:
        mcp_profiles.validate_server_id(arguments.server_id)
        if arguments.mcp_command == "remove":
            removed = await storage.remove_mcp_profile(arguments.server_id)
            print("Removed MCP server. Disconnect it in any open chats." if removed else "No such MCP server.")
            return 0 if removed else 1
        if len(set(arguments.tool)) != len(arguments.tool):
            raise ValueError("approve each MCP tool only once")
        profile = mcp_profiles.McpProfile(
            arguments.server_id, secrets.token_hex(16), arguments.url,
            arguments.auth, arguments.header_name, frozenset(arguments.tool),
        )
        if not sys.stdin.isatty():
            raise ValueError("MCP server approval requires an interactive terminal")
        if storage.load_mcp_profile(profile.server_id) is not None:
            raise ValueError("MCP server already exists; remove it before adding it again")
        auth = profile.header_name if profile.header_name else profile.auth_mode
        print(f"MCP endpoint: {profile.url}\nAuthentication: {auth}")
        print(f"Allow these tools to receive data and act: {', '.join(sorted(profile.tools))}")
        if input("Approve this server? [y/N] ").strip().lower() not in {"y", "yes"}:
            print("MCP server not approved.")
            return 1
        secret = None
        if profile.credential is not None:
            # getpass otherwise falls back to visible input on some terminals.
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                secret = getpass.getpass("MCP credential: ")
        await storage.add_mcp_profile(mcp_profiles.StoredMcpProfile(profile, secret))
        print(f"MCP server approved. In a new Loki runtime, use /mcp connect {profile.server_id}.")
        return 0
    except getpass.GetPassWarning:
        raise credential_storages.CredentialStorageError("masked input is unavailable") from None
    except EOFError:
        print("MCP server not approved.")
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
                print("The browser could not be opened automatically; use the URL above.", file=sys.stderr)
        print(f"Waiting for {provider} authorization...")
        return await login.complete()
    finally:
        # Cancellation can arrive during browser launch, before complete().
        await login.aclose()


async def _login_openai(arguments, storage):
    if arguments.client_id is not None:
        print("--client-id is only supported for Anthropic login.", file=sys.stderr)
        return 2
    if arguments.device_code:
        authorization = (
            await oauth_logins.request_openai_device_authorization())
        print("Open this URL in a browser:")
        print(authorization.verification_url)
        print("Enter this one-time code:")
        print(authorization.user_code)
        print("Waiting for OpenAI authorization...")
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
        print(
            "Anthropic does not offer a device-code flow; use the browser "
            "flow (optionally with --no-browser).",
            file=sys.stderr,
        )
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


def _show_combined_status(storage):
    statuses = storage.load_subscription_statuses()
    codes = []
    for provider, show in {"openai": _show_openai_status, "anthropic": _show_anthropic_status}.items():
        stored = statuses[provider]
        if isinstance(stored, credential_storages.CredentialStorageError):
            print(f"{provider}: saved login is invalid; log in again", file=sys.stderr)
            codes.append(2)
        else:
            codes.append(show(stored))
    # A healthy provider is sufficient. Without one, a read error is more
    # informative than the ordinary "not logged in" result.
    return 0 if 0 in codes else max(codes)


async def run(arguments, *, program="loki", storage=None):
    parsed = _parser(program).parse_args(arguments)
    credential_storage = (
        storage if storage is not None else credential_storages.JsonCredentialStorage())
    try:
        if parsed.command == "mcp":
            return await _manage_mcp(parsed, credential_storage)
        if parsed.command == "login":
            if parsed.provider == "anthropic":
                return await _login_anthropic(parsed, credential_storage)
            return await _login_openai(parsed, credential_storage)
        if parsed.command == "status":
            if parsed.provider == "anthropic":
                return _show_anthropic_status(credential_storage.load_anthropic_subscription())
            if parsed.provider == "openai":
                return _show_openai_status(credential_storage.load_openai_subscription())
            return _show_combined_status(credential_storage)
        if parsed.command == "logout":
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
        print("Authentication cancelled.", file=sys.stderr)
        return 130
    except (
            credential_storages.CredentialStorageError,
            oauth_logins.OAuthLoginError,
    ) as error:
        print(f"Authentication error: {error}", file=sys.stderr)
        return 2
