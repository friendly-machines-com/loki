"""Supervisor-owned persistent credential storage.

Credential-consuming runtimes must never import or construct this layer.
Their filesystem view hides the complete credential directory, and they
receive only short-lived access-token leases through an anonymous capability.

The JSON replacement protocol is also part of OAuth correctness, not merely
file hygiene. OAuth refresh tokens may rotate. Before sending one, Loki
durably removes it from the active JSON record and records a refresh attempt.
If the process crashes or delivery becomes ambiguous, a later process sees
that incomplete attempt and requires login instead of replaying the token.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Awaitable, Callable

from . import authentications, file_locks, google_subscriptions, mcp_profiles, paths, private_files
from .credential_errors import CredentialStorageError
from .lifetimes import wait_with_cancel


FORMAT_VERSION = 1
MAX_CREDENTIAL_FILE_BYTES = 1024 * 1024
LOCK_RETRY_DELAY_S = 0.05
OPENAI_RECORD_TYPE = "openai-chatgpt-oauth"
OPENAI_CREDENTIAL_KEY = (
    authentications.CredentialRef.openai_subscription().encode())
ANTHROPIC_RECORD_TYPE = "anthropic-subscription-oauth"
ANTHROPIC_REFRESH_LOCK = "anthropic-refresh.lock"
ANTHROPIC_CREDENTIAL_KEY = (
    authentications.CredentialRef.anthropic_subscription().encode())


@dataclass(frozen=True)
class StoredOpenAICredential:
    state: str
    revision: int
    tokens: authentications.OpenAITokenSet | None = None


GOOGLE_AI_RECORD_TYPE = "google-ai-ultra-oauth"
GOOGLE_AI_REFRESH_LOCK = "google-ai-ultra-refresh.lock"
GOOGLE_AI_CREDENTIAL_KEY = authentications.CredentialRef.google_ai_ultra().encode()


@dataclass(frozen=True)
class StoredBoundSubscription:
    """Anthropic and Ultra refresh a specific grant without holding the document lock.

    Unlike OpenAI's locked exchange, their refresh finalizer needs a revision
    to prove a later login or logout did not replace its token-free marker.
    """

    state: str
    revision: int
    tokens: authentications.AnthropicTokenSet | authentications.GoogleAITokenSet | None = None


@dataclass(frozen=True)
class _BoundMcpGrant:
    # A read of a bare profile can lack OAuth registration and consent. The
    # exchange and its finalizer instead carry one fully checked snapshot.
    profile: mcp_profiles.McpProfile
    oauth: mcp_profiles.McpOAuthSettings
    grant: mcp_profiles.McpOAuthGrant


def _no_duplicate_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise CredentialStorageError(
                f"credential JSON contains duplicate key {key!r}")
        value[key] = item
    return value


def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise CredentialStorageError(
            f"credential {label} must be a non-negative integer")
    return value


def _optional_number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if (not isinstance(value, (int, float))
            or isinstance(value, bool)):
        raise CredentialStorageError(
            f"credential {label} must be numeric or null")
    return float(value)


def _optional_string(value: object, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise CredentialStorageError(
            f"credential {label} must be a non-empty string or null")
    return value


def _required_string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise CredentialStorageError(
            f"credential {label} must be a non-empty string")
    return value


def _empty_document():
    return {
        "version": FORMAT_VERSION,
        "revision": 0,
        "credentials": {},
    }


def _validate_document(value):
    if not isinstance(value, dict):
        raise CredentialStorageError(
            "credential JSON must contain an object")
    if (not isinstance(value.get("version"), int)
            or isinstance(value.get("version"), bool)
            or value.get("version") != FORMAT_VERSION):
        raise CredentialStorageError(
            "unsupported credential JSON format version")
    _integer(value.get("revision"), "document revision")
    records = value.get("credentials")
    if not isinstance(records, dict):
        raise CredentialStorageError(
            "credential JSON credentials must be an object")
    for key, record in records.items():
        if not isinstance(key, str) or not key:
            raise CredentialStorageError(
                "credential record names must be non-empty strings")
        # Known subscription parsers validate their own records. One bad
        # login must not prevent status (or logout) for the other provider.
        if (key not in {OPENAI_CREDENTIAL_KEY, ANTHROPIC_CREDENTIAL_KEY, GOOGLE_AI_CREDENTIAL_KEY}
                and not isinstance(record, dict)):
            raise CredentialStorageError(
                f"credential record {key!r} must be an object")
    approvals = value.get("endpoint_approvals", {})
    if not isinstance(approvals, dict):
        raise CredentialStorageError("endpoint approvals must be an object")
    for encoded, destinations in approvals.items():
        try:
            authentications.CredentialRef.decode(encoded)
            if not isinstance(destinations, list):
                raise ValueError("destinations must be a list")
            for destination in destinations:
                authentications.validate_destination_url(destination)
            if len(set(destinations)) != len(destinations):
                raise ValueError("duplicate destinations")
        except (ValueError, authentications.CredentialError) as error:
            raise CredentialStorageError("endpoint approvals are invalid") from error
    return value


def _tokens_from_record(record):
    try:
        return authentications.OpenAITokenSet(
            access_token=_required_string(
                record.get("access_token"), "access token"),
            refresh_token=_required_string(
                record.get("refresh_token"), "refresh token"),
            id_token=_optional_string(
                record.get("id_token"), "ID token"),
            account_id=_optional_string(
                record.get("account_id"), "account ID"),
            fedramp=record.get("fedramp", False),
            expires_at=_optional_number(
                record.get("expires_at"), "expiry"),
            last_refresh=_optional_number(
                record.get("last_refresh"), "last refresh"),
        ).normalized()
    except ValueError as error:
        raise CredentialStorageError(str(error)) from error
    except (OverflowError, RecursionError) as error:
        raise CredentialStorageError("OpenAI subscription record has invalid token data") from error


def _provider_record(document, key, label):
    records = document["credentials"]
    if key not in records:
        return None
    record = records[key]
    if not isinstance(record, dict):
        raise CredentialStorageError(f"{label} subscription record must be an object")
    return record


def _openai_record(document):
    record = _provider_record(document, OPENAI_CREDENTIAL_KEY, "OpenAI")
    if record is None:
        return None
    if record.get("type") != OPENAI_RECORD_TYPE:
        raise CredentialStorageError(
            "OpenAI subscription record has an unsupported type")
    state = record.get("state")
    if state not in ["active", "refreshing", "reauth-required"]:
        raise CredentialStorageError(
            "OpenAI subscription record has an invalid state")
    revision = _integer(
        record.get("revision"), "OpenAI record revision")
    tokens = _tokens_from_record(record) if state == "active" else None
    return StoredOpenAICredential(state, revision, tokens)


def _anthropic_tokens_from_record(record):
    try:
        account = None
        uuid = _optional_string(
            record.get("account_uuid"), "Anthropic account UUID")
        if uuid is not None:
            account = authentications.AnthropicAccount(
                uuid=uuid,
                email_address=_optional_string(
                    record.get("account_email"), "Anthropic email address"),
                organization_uuid=_optional_string(
                    record.get("organization_uuid"),
                    "Anthropic organization UUID"),
            )
        scopes = record.get("scopes")
        if not isinstance(scopes, list) or any(not isinstance(scope, str) for scope in scopes):
            raise CredentialStorageError("Anthropic subscription record has invalid scopes")
        last_refresh = record.get("last_refresh")
        if last_refresh is None:
            # Refresh age and token equality must survive reopening the store.
            raise CredentialStorageError("Anthropic subscription record has no refresh timestamp")
        return authentications.AnthropicTokenSet(
            access_token=record.get("access_token"),
            refresh_token=record.get("refresh_token"),
            client_id=record.get("client_id"),
            scopes=frozenset(scopes),
            account=account,
            expires_at=record.get("expires_at"),
            last_refresh=last_refresh,
            grant_id=_required_string(record.get("grant_id"), "Anthropic grant ID"),
        ).normalized()
    except ValueError as error:
        raise CredentialStorageError(str(error)) from error


def _bound_record(document, key, record_type, label, decode):
    record = _provider_record(document, key, label)
    if record is None:
        return None
    if record.get("type") != record_type:
        raise CredentialStorageError(f"{label} subscription record has an unsupported type")
    state = record.get("state")
    if state not in ["active", "refreshing", "reauth-required"]:
        raise CredentialStorageError(f"{label} subscription record has an invalid state")
    revision = _integer(record.get("revision"), f"{label} record revision")
    return StoredBoundSubscription(state, revision, decode(record) if state == "active" else None)


def _anthropic_record(document):
    return _bound_record(document, ANTHROPIC_CREDENTIAL_KEY, ANTHROPIC_RECORD_TYPE,
                         "Anthropic", _anthropic_tokens_from_record)


def _google_ai_tokens_from_record(record):
    try:
        return authentications.GoogleAITokenSet(
            access_token=record.get("access_token"), refresh_token=record.get("refresh_token"),
            signing_key=record.get("signing_key"), client_id=record.get("client_id"),
            scope=record.get("scope"), expires_at=record.get("expires_at"), last_refresh=record.get("last_refresh"),
            nonce=record.get("nonce"), grant_id=_required_string(record.get("grant_id"), "Google AI Ultra grant ID"),
        ).normalized()
    except ValueError as error:
        raise CredentialStorageError(str(error)) from error


def _google_ai_record(document):
    return _bound_record(document, GOOGLE_AI_CREDENTIAL_KEY, GOOGLE_AI_RECORD_TYPE,
                         google_subscriptions.PROVIDER_NAME, _google_ai_tokens_from_record)


def _active_record(tokens, revision):
    tokens = tokens.normalized()
    return {
        "type": OPENAI_RECORD_TYPE,
        "state": "active",
        "revision": revision,
        "access_token": tokens.access_token,
        "refresh_token": tokens.refresh_token,
        "id_token": tokens.id_token,
        "account_id": tokens.account_id,
        "fedramp": tokens.fedramp,
        "expires_at": tokens.expires_at,
        "last_refresh": tokens.last_refresh,
    }


def _inactive_record(state, revision, attempt_id=None):
    record = {
        "type": OPENAI_RECORD_TYPE,
        "state": state,
        "revision": revision,
    }
    if attempt_id is not None:
        record["attempt_id"] = attempt_id
    return record


def _active_anthropic_record(tokens, revision):
    tokens = tokens.normalized()
    return {
        "type": ANTHROPIC_RECORD_TYPE,
        "state": "active",
        "revision": revision,
        "grant_id": tokens.grant_id,
        "access_token": tokens.access_token,
        "refresh_token": tokens.refresh_token,
        "client_id": tokens.client_id,
        "scopes": sorted(tokens.scopes),
        "account_uuid": (
            tokens.account.uuid if tokens.account is not None else None),
        "account_email": (
            tokens.account.email_address
            if tokens.account is not None else None),
        "organization_uuid": (
            tokens.account.organization_uuid
            if tokens.account is not None else None),
        "expires_at": tokens.expires_at,
        "last_refresh": tokens.last_refresh,
    }


def _active_google_ai_record(tokens, revision):
    tokens = tokens.normalized()
    return {
        "type": GOOGLE_AI_RECORD_TYPE, "state": "active", "revision": revision,
        "grant_id": tokens.grant_id, "access_token": tokens.access_token,
        "refresh_token": tokens.refresh_token, "signing_key": tokens.signing_key,
        "client_id": tokens.client_id, "scope": tokens.scope, "nonce": tokens.nonce,
        "expires_at": tokens.expires_at, "last_refresh": tokens.last_refresh,
    }


def _inactive_bound_record(record_type, state, revision):
    return {"type": record_type, "state": state, "revision": revision}


def _mcp_grant_from_record(record: object) -> mcp_profiles.McpOAuthGrant:
    # Keep the persisted object read-only. Token bytes and retained consent
    # have different shapes and lifetimes; decode them into separate values.
    if (not isinstance(record, dict)
            or record.keys() - {"tokens", "refresh_slot", "retained_scopes"} != {"grant_id", "generation", "state", "token_endpoint"}):
        raise ValueError("invalid MCP grant fields")
    token_fields = record.get("tokens")
    tokens = None
    if token_fields is not None:
        if not isinstance(token_fields, dict) or token_fields.keys() != {"access_token", "refresh_token", "expires_at", "scopes"}:
            raise ValueError("invalid MCP token fields")
        tokens = mcp_profiles.McpOAuthTokens(
            access_token=_required_string(token_fields["access_token"], "MCP access token"),
            refresh_token=_optional_string(token_fields["refresh_token"], "MCP refresh token"),
            expires_at=_optional_number(token_fields["expires_at"], "MCP token expiry"),
            scopes=mcp_profiles.oauth_scopes(token_fields["scopes"]),
        )
    slot = record.get("refresh_slot")
    return mcp_profiles.McpOAuthGrant(
        grant_id=_required_string(record["grant_id"], "MCP grant ID"),
        generation=_integer(record["generation"], "MCP grant generation"),
        state=_required_string(record["state"], "MCP grant state"),
        token_endpoint=_required_string(record["token_endpoint"], "MCP token endpoint"),
        tokens=tokens,
        refresh_slot=_integer(slot, "MCP refresh slot") if slot is not None else None,
        retained_scopes=mcp_profiles.oauth_scopes(record["retained_scopes"]) if "retained_scopes" in record else None,
    )


def _check_mcp_token_roles(tokens: mcp_profiles.McpOAuthTokens, previous: mcp_profiles.McpOAuthTokens | None) -> None:
    # Shape validation covers one response. Both login and refresh must also
    # keep already known issuer-only secrets out of resource access (and vice versa).
    if previous is not None and (tokens.access_token == previous.refresh_token or tokens.refresh_token == previous.access_token):
        raise CredentialStorageError("MCP issuer reused a token in the wrong role")


class JsonCredentialStorage:
    """Small, locked, atomically replaced JSON credential database."""

    def __init__(self, directory=None):
        self.directory = (
            paths.credential_directory() if directory is None else directory)
        self._directory_fd = None
        self._directory_fd = self._acquire_directory()

    def close(self):
        if self._directory_fd is not None:
            fd, self._directory_fd = self._directory_fd, None
            private_files.close(fd)

    def __del__(self):
        if getattr(self, '_directory_fd', None) is not None:
            fd, self._directory_fd = self._directory_fd, None
            with contextlib.suppress(OSError):
                private_files.close(fd)

    @property
    def directory_handle(self):
        """Borrow the retained object for trusted runtime startup.

        The store keeps ownership. A spawned process receives its own inherited
        descriptor copy and must close that copy before running model code.
        """
        if self._directory_fd is None:
            raise CredentialStorageError("credential storage is closed")
        return self._directory_fd

    @property
    def file_path(self):
        return os.path.join(
            self.directory, paths.CREDENTIAL_FILE_NAME)

    @property
    def lock_path(self):
        return os.path.join(
            self.directory, paths.CREDENTIAL_LOCK_FILE_NAME)

    def ensure_directory(self):
        """Recheck the held directory's privacy without reopening its name."""
        if self._directory_fd is None:
            raise CredentialStorageError("credential storage is closed")
        self._validate_directory(private_files.describe(self._directory_fd))

    def _validate_directory(self, facts):
        if not facts.directory:
            raise CredentialStorageError(
                f"credential path is not a directory: {self.directory}")
        if facts.reparse_point:
            raise CredentialStorageError(
                f"credential directory is a reparse point: {self.directory}")
        if not facts.owned_by_current_user:
            raise CredentialStorageError(
                f"credential directory is not owned by this user: {self.directory}")
        if facts.group_or_other_access:
            raise CredentialStorageError(
                f"credential directory has group or other permission bits "
                f"set: {self.directory!r}; adjust its permissions before "
                "retrying (Loki will not change them)")

    def _acquire_directory(self):
        # Check the declared private-filesystem support floor before creation.
        # Only construction resolves this configured pathname.
        unsupported = paths.private_directory_support_error()
        if unsupported is not None:
            raise CredentialStorageError(unsupported)
        try:
            try:
                private_files.make_private_directory(self.directory)
            except FileExistsError:
                # The open below must distinguish a non-directory or reparse
                # entry from an existing private directory, on that object.
                pass
            directory_fd = private_files.open_directory(self.directory)
        except NotADirectoryError as error:
            raise CredentialStorageError(
                f"credential path is not a directory: {self.directory}") from error
        except OSError as error:
            raise CredentialStorageError(
                f"could not open credential directory: {error}") from error
        try:
            self._validate_directory(private_files.describe(directory_fd))
        except BaseException:
            private_files.close(directory_fd)
            raise
        return directory_fd

    @staticmethod
    def _validate_secret_file(facts, label):
        if not facts.regular:
            raise CredentialStorageError(
                f"credential {label} is not a regular file")
        if facts.reparse_point:
            raise CredentialStorageError(
                f"credential {label} is a reparse point")
        if not facts.owned_by_current_user:
            raise CredentialStorageError(
                f"credential {label} is not owned by this user")
        if facts.group_or_other_access:
            raise CredentialStorageError(
                f"credential {label} permissions must not grant "
                "group or other access")

    def _read_document_at(self, directory_fd):
        try:
            fd = private_files.open_read_at(
                directory_fd, paths.CREDENTIAL_FILE_NAME)
        except FileNotFoundError:
            return _empty_document()
        except OSError as error:
            raise CredentialStorageError(
                f"could not open credential JSON: {error}") from error
        try:
            facts = private_files.describe(fd)
            self._validate_secret_file(facts, "JSON file")
            if facts.size > MAX_CREDENTIAL_FILE_BYTES:
                raise CredentialStorageError(
                    "credential JSON exceeds its size limit")
            chunks = []
            remaining = MAX_CREDENTIAL_FILE_BYTES + 1
            while remaining:
                chunk = private_files.read(fd, min(65536, remaining))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) > MAX_CREDENTIAL_FILE_BYTES:
                raise CredentialStorageError(
                    "credential JSON exceeds its size limit")
        finally:
            private_files.close(fd)
        try:
            text = data.decode("utf-8")
            value = json.loads(
                text, object_pairs_hook=_no_duplicate_object)
        except (UnicodeDecodeError, ValueError, RecursionError) as error:
            raise CredentialStorageError("credential JSON is invalid") from error
        return _validate_document(value)

    def load_document(self):
        self.ensure_directory()
        return self._read_document_at(self._directory_fd)

    def load_openai_subscription(self):
        return _openai_record(self.load_document())

    def load_subscription_statuses(self):
        """Report login records from one validated snapshot for auth status.

        The individual loaders raise on bad records. Combined status needs to
        report those errors alongside a healthy peer, but must still fail if
        the file or top-level document cannot be trusted.
        """
        document = self.load_document()
        statuses = {}
        for provider, parse in {
            "openai": _openai_record, "anthropic": _anthropic_record,
            google_subscriptions.PROVIDER_ID: _google_ai_record,
        }.items():
            try:
                statuses[provider] = parse(document)
            except CredentialStorageError as error:
                statuses[provider] = error
        return statuses

    def _write_document_at(self, directory_fd, document):
        document = _validate_document(document)
        data = (
            json.dumps(
                document,
                ensure_ascii=True,
                indent=2,
                sort_keys=True,
            ) + "\n"
        ).encode("utf-8")
        if len(data) > MAX_CREDENTIAL_FILE_BYTES:
            raise CredentialStorageError(
                "credential JSON exceeds its size limit")
        candidate = (
            f".{paths.CREDENTIAL_FILE_NAME}."
            f"{os.getpid()}.{secrets.token_hex(12)}")
        temporary_name = None
        fd = None
        try:
            fd = private_files.create_exclusive_at(directory_fd, candidate, 0o600, user_owned=True)
            # A collision is another publication's entry, not our cleanup work.
            temporary_name = candidate
            # Describe the file this call just created, before a byte is
            # written: it takes its access from the directory's DACL, and a
            # directory widened between ensure_directory's check and this create
            # would otherwise hand the file out.
            facts = private_files.describe(fd)
            if not (facts.regular and facts.owned_by_current_user
                    and not facts.reparse_point
                    and not facts.group_or_other_access):
                raise CredentialStorageError(
                    f"new credential file is not private: {temporary_name}")
            private_files.write_all(fd, data)
            private_files.fsync(fd)
            # Close once before Windows replacement; a failed close must not
            # cause cleanup to retry a potentially released/reused descriptor.
            closing, fd = fd, None
            private_files.close(closing)
            private_files.replace_at(
                directory_fd, temporary_name, paths.CREDENTIAL_FILE_NAME)
            temporary_name = None
            private_files.fsync(directory_fd)
        except OSError as error:
            raise CredentialStorageError(
                f"could not persist credential JSON: {error}") from error
        finally:
            try:
                if fd is not None:
                    private_files.close(fd)
            finally:
                if temporary_name is not None:
                    with contextlib.suppress(FileNotFoundError, CredentialStorageError):
                        private_files.unlink_at(directory_fd, temporary_name)

    def _open_lock_at(self, directory_fd, filename=paths.CREDENTIAL_LOCK_FILE_NAME):
        try:
            fd = private_files.open_lock_file_at(
                directory_fd, filename, 0o600, user_owned=True)
        except OSError as error:
            raise CredentialStorageError(
                f"could not open credential lock: {error}") from error
        try:
            self._validate_secret_file(
                private_files.describe(fd), "lock file")
        except BaseException:
            private_files.close(fd)
            raise
        return fd

    @asynccontextmanager
    async def _locked_document(self):
        async with self._locked_file(paths.CREDENTIAL_LOCK_FILE_NAME) as directory_fd:
            yield directory_fd, self._read_document_at(directory_fd)

    @asynccontextmanager
    async def _locked_file(self, filename, *, wait_while=None):
        self.ensure_directory()
        directory_fd = self._directory_fd
        lock_fd = self._open_lock_at(directory_fd, filename)
        try:
            acquired = False
            try:
                while True:
                    try:
                        file_locks.try_lock_exclusive(lock_fd)
                        acquired = True
                        break
                    except BlockingIOError:
                        # Read-only waiters may stop when their durable
                        # marker changes. Slot allocation also uses this seam
                        # to try a lock without waiting under the document lock.
                        if wait_while is not None and not wait_while():
                            break
                        await asyncio.sleep(LOCK_RETRY_DELAY_S)
                    except OSError as error:
                        raise CredentialStorageError(f"could not lock credential file: {error}") from error
                yield directory_fd if acquired else None
            finally:
                if acquired:
                    with contextlib.suppress(OSError):
                        file_locks.unlock(lock_fd)
        finally:
            private_files.close(lock_fd)

    @staticmethod
    def _next_revision(document):
        revision = _integer(
            document["revision"], "document revision") + 1
        document["revision"] = revision
        return revision

    def approved_destinations(self, credential):
        """Fresh permissions only; the protected document is not cached.

        The existing version-1 credential format permits extra top-level
        fields. Documents predating this section mean no approvals. Token
        updates preserve this section, and approval updates preserve tokens.
        """
        document = self.load_document()
        return frozenset(document.get("endpoint_approvals", {}).get(
            credential.encode(), []))

    async def approve_destinations(
            self, credential, destinations, *, before_commit=None):
        for destination in destinations:
            authentications.validate_destination_url(destination)
        async with self._locked_document() as [directory_fd, document]:
            approvals = document.setdefault("endpoint_approvals", {})
            existing = set(approvals.get(credential.encode(), []))
            combined = existing | set(destinations)
            if before_commit is not None:
                before_commit()
            # The final lifetime check and bounded file publication do not
            # yield. Waiting for the shared lock above is async/cancellable.
            if combined != existing:
                approvals[credential.encode()] = sorted(combined)
                self._next_revision(document)
                self._write_document_at(directory_fd, document)

    @staticmethod
    def _mcp_records(document):
        records = document.get("mcp_servers", {})
        if not isinstance(records, dict) or len(records) > mcp_profiles.MAX_PROFILES:
            raise CredentialStorageError("invalid MCP server approvals")
        return records

    @staticmethod
    def _mcp_record(server_id: str, record: object) -> mcp_profiles.StoredMcpProfile:
        # A malformed optional MCP entry must not change how another login
        # loads or refreshes. Only MCP readers decode these records.
        if not isinstance(record, dict) or "secret" not in record or "server_id" in record:
            raise CredentialStorageError("invalid MCP server approval")
        metadata = {key: value for key, value in record.items() if key not in {"secret", "oauth", "grant"}}
        try:
            profile = mcp_profiles.profile_from_metadata(dict(metadata, server_id=server_id))
            settings = None
            if "oauth" in record:
                registration = record["oauth"]
                if not isinstance(registration, dict) or registration.keys() != {"issuer", "client_id", "callback_port"}:
                    raise ValueError("invalid MCP registration fields")
                settings = mcp_profiles.McpOAuthSettings(
                    issuer=_required_string(registration["issuer"], "MCP issuer"),
                    client_id=_required_string(registration["client_id"], "MCP client ID"),
                    callback_port=_integer(registration["callback_port"], "MCP callback port"),
                )
            grant = _mcp_grant_from_record(record["grant"]) if "grant" in record else None
            secret = _optional_string(record["secret"], "MCP static credential")
            return mcp_profiles.StoredMcpProfile(profile, secret, settings, grant)
        except (CredentialStorageError, KeyError, TypeError, ValueError, OverflowError):
            raise CredentialStorageError("invalid MCP server approval or sign-in") from None

    @staticmethod
    def _mcp_grant_data(grant: mcp_profiles.McpOAuthGrant) -> dict[str, object]:
        value: dict[str, object] = {
            "grant_id": grant.grant_id,
            "generation": grant.generation,
            "state": grant.state,
            "token_endpoint": grant.token_endpoint,
        }
        tokens = grant.tokens
        if tokens is not None:
            value["tokens"] = {"access_token": tokens.access_token, "refresh_token": tokens.refresh_token,
                               "expires_at": tokens.expires_at, "scopes": sorted(tokens.scopes)}
        if grant.refresh_slot is not None:
            value["refresh_slot"] = grant.refresh_slot
        retained_scopes = grant.retained_scopes
        if retained_scopes is not None:
            value["retained_scopes"] = sorted(retained_scopes)
        return value

    def load_mcp_profiles(self) -> list[mcp_profiles.StoredMcpProfile]:
        """Read one owner-only snapshot, including the login tied to each approval."""
        records = self._mcp_records(self.load_document())
        profiles = [self._mcp_record(name, record) for name, record in records.items()]
        if len({stored.profile.binding_id for stored in profiles}) != len(profiles):
            raise CredentialStorageError("duplicate MCP server bindings")
        return profiles

    def load_mcp_profile(self, server_id: str) -> mcp_profiles.StoredMcpProfile | None:
        records = self._mcp_records(self.load_document())
        return self._mcp_record(server_id, records[server_id]) if server_id in records else None

    async def add_mcp_profile(self, stored):
        profile = stored.profile
        async with self._locked_document() as [directory_fd, document]:
            records = self._mcp_records(document)
            if profile.server_id in records:
                raise CredentialStorageError("MCP server already exists; remove it before adding it again")
            if len(records) >= mcp_profiles.MAX_PROFILES:
                raise CredentialStorageError(f"approve at most {mcp_profiles.MAX_PROFILES} MCP servers")
            metadata = profile.to_metadata()
            del metadata["server_id"]
            metadata["secret"] = stored.secret
            if stored.oauth is not None:
                settings = stored.oauth
                metadata["oauth"] = {"issuer": settings.issuer, "client_id": settings.client_id,
                                     "callback_port": settings.callback_port}
            if stored.grant is not None:
                raise CredentialStorageError("sign in separately after approving an MCP server")
            document.setdefault("mcp_servers", {})[profile.server_id] = metadata
            self._next_revision(document)
            self._write_document_at(directory_fd, document)

    async def remove_mcp_profile(self, server_id):
        async with self._locked_document() as [directory_fd, document]:
            records = self._mcp_records(document)
            if server_id not in records:
                return False
            del records[server_id]
            self._next_revision(document)
            self._write_document_at(directory_fd, document)
            return True

    async def store_mcp_login(
            self, previous: mcp_profiles.StoredMcpProfile, token_endpoint: str, tokens: mcp_profiles.McpOAuthTokens,
    ) -> mcp_profiles.McpOAuthGrant:
        """Commit new consent, without replacing a different profile or login."""
        name = previous.profile.server_id
        async with self._locked_document() as [directory_fd, document]:
            record = self._mcp_records(document).get(name)
            current = self._mcp_record(name, record) if record is not None else None
            if current is None or current.profile != previous.profile or current.oauth != previous.oauth or current.oauth is None:
                raise CredentialStorageError("MCP approval or sign-in changed; start login again")
            reviewed = previous.grant
            latest = current.grant
            if (reviewed.grant_id if reviewed is not None else None) != (latest.grant_id if latest is not None else None):
                raise CredentialStorageError("MCP approval or sign-in changed; start login again")
            # Requesting the union isn't proof that it was granted. A refresh
            # may finish during browser consent; check both known generations
            # before replacing the durable grant, while still under the lock.
            for prior in [reviewed, latest if latest != reviewed else None]:
                if prior is None:
                    continue
                scopes = prior.approved_scopes()
                if scopes is None or not scopes.issubset(tokens.scopes):
                    raise CredentialStorageError("MCP issuer did not retain existing scopes; previous grant was not replaced")
                _check_mcp_token_roles(tokens, prior.tokens)
            grant = mcp_profiles.McpOAuthGrant(secrets.token_hex(16), self._next_revision(document),
                                               "active", token_endpoint, tokens)
            replace(current, grant=grant)  # Validate issuer binding before publication.
            record["grant"] = self._mcp_grant_data(grant)
            self._write_document_at(directory_fd, document)
            return grant

    async def remove_mcp_login(self, server_id):
        async with self._locked_document() as [directory_fd, document]:
            record = self._mcp_records(document).get(server_id)
            if record is None or self._mcp_record(server_id, record).oauth is None:
                raise CredentialStorageError("no approved MCP OAuth server with that name")
            if "grant" not in record:
                return False
            del record["grant"]
            self._next_revision(document)
            self._write_document_at(directory_fd, document)
            return True

    def _mcp_current_grant(self, document, profile: mcp_profiles.McpProfile, grant_id: str) -> _BoundMcpGrant:
        record = self._mcp_records(document).get(profile.server_id)
        if record is not None:
            current = self._mcp_record(profile.server_id, record)
            registration = current.oauth
            grant = current.grant
            if current.profile == profile and registration is not None and grant is not None and grant.grant_id == grant_id:
                return _BoundMcpGrant(profile, registration, grant)
        raise authentications.CredentialUnavailable("MCP sign-in was removed or changed; restart Loki")

    @staticmethod
    def _mcp_refresh_needed(grant, rejected_generation, clock):
        if grant.state == "reauth-required":
            raise authentications.RefreshPermanentError("MCP sign-in must be renewed")
        if grant.state == "refreshing":
            return True  # Only the grant lock distinguishes a live exchange from a crash marker.
        expiry = grant.active_tokens().expires_at
        return (expiry is not None and expiry <= clock()) or rejected_generation == grant.generation

    @staticmethod
    def _mcp_slot_name(slot):
        return f"mcp-refresh-slot-{slot}.lock"

    async def _claim_mcp_slot(self, owner):
        # The document lock serializes publication of a slot assignment, not
        # the exchange. Unlike the fixed Anthropic lock, these slots let
        # multiple approved issuers refresh concurrently without a lock file
        # per retired grant. A slot is acquired without waiting here.
        for slot in range(mcp_profiles.MAX_PROFILES):
            async with contextlib.AsyncExitStack() as trial:
                lock = self._locked_file(self._mcp_slot_name(slot), wait_while=lambda: False)
                if await trial.enter_async_context(lock) is not None:
                    owner.push_async_callback(trial.pop_all().aclose)
                    return slot
        raise authentications.RefreshTransientError("Too many MCP refreshes in progress", request_may_have_been_sent=False)

    def _retire_mcp_slot_markers(self, document, slot):
        # Only under both the document lock and a newly acquired slot lock.
        # An old marker naming this now-free slot is a crash residue, not an
        # owner. Publish its retirement with the new claim so no waiter can
        # interpret the next grant's native lock as the previous exchange.
        for name, record in self._mcp_records(document).items():
            fields = record.get("grant") if isinstance(record, dict) else None
            if not isinstance(fields, dict) or fields.get("state") != "refreshing" or fields.get("refresh_slot") != slot:
                continue
            try:
                grant = self._mcp_record(name, record).grant
            except CredentialStorageError:
                continue  # An invalid record cannot have a lease waiter.
            if grant is not None:
                retired = replace(grant, generation=self._next_revision(document), state="reauth-required", refresh_slot=None)
                record["grant"] = self._mcp_grant_data(retired)

    async def _wait_mcp_attempt(self, profile, grant):
        if grant.refresh_slot is None:
            raise authentications.RefreshPermanentError("An interrupted MCP refresh requires login")

        def still_refreshing():
            current = self._mcp_current_grant(self.load_document(), profile, grant.grant_id)
            return current.grant == grant

        # An old waiter must not wait for an unrelated grant that later holds
        # this slot, or for a grant the user has revoked. If we take the lock
        # and still see the marker, it has no live owner and cannot be retried.
        async with self._locked_file(self._mcp_slot_name(grant.refresh_slot), wait_while=still_refreshing) as acquired:
            if acquired is not None and still_refreshing():
                raise authentications.RefreshPermanentError("An interrupted MCP refresh requires login")

    async def mcp_oauth_for_lease(self, profile, grant_id, rejected_generation, *, refresh=None, clock=None):
        """Lease a generation of one grant; only its marker's owner can rotate it."""
        from . import mcp_authorizations

        clock = clock or time.time
        refresh = refresh or mcp_authorizations.refresh
        attempt = None
        try:
            while True:
                current = self._mcp_current_grant(self.load_document(), profile, grant_id)
                grant = current.grant
                if not self._mcp_refresh_needed(grant, rejected_generation, clock):
                    return grant
                if grant.state == "refreshing":
                    await self._wait_mcp_attempt(profile, grant)
                    continue
                async with contextlib.AsyncExitStack() as owner:
                    async with self._locked_document() as [directory_fd, document]:
                        current = self._mcp_current_grant(document, profile, grant_id)
                        if current.grant != grant:
                            continue  # Reevaluate the new generation/owner outside the lock.
                        if grant.active_tokens().refresh_token is None:
                            raise authentications.RefreshPermanentError("MCP sign-in must be renewed")
                        slot = await self._claim_mcp_slot(owner)
                        self._retire_mcp_slot_markers(document, slot)
                        attempt = self._next_revision(document)
                        marker = replace(
                            grant, generation=attempt, state="refreshing", tokens=None, refresh_slot=slot,
                            retained_scopes=grant.active_tokens().scopes,
                        )
                        self._mcp_records(document)[profile.server_id]["grant"] = self._mcp_grant_data(marker)
                        self._write_document_at(directory_fd, document)
                    return await self._exchange_mcp_attempt(current, marker, refresh)
        except (CredentialStorageError, OSError):
            if attempt is not None:
                raise authentications.RefreshIndeterminateError("Could not finalize MCP refresh; sign in again") from None
            raise CredentialStorageError("Could not read or lock MCP sign-in") from None

    async def _exchange_mcp_attempt(self, previous: _BoundMcpGrant, marker: mcp_profiles.McpOAuthGrant, refresh):
        def check_owner():
            current = self._mcp_current_grant(self.load_document(), previous.profile, marker.grant_id)
            if current.grant != marker or current.oauth != previous.oauth:
                raise authentications.CredentialUnavailable("MCP sign-in changed; restart Loki")
            return False

        try:
            # Revocation retires even a stalled exchange. It cannot restore
            # the token-free marker, irrespective of delivery or reply timing.
            tokens = await wait_with_cancel(refresh(previous.profile, previous.oauth, previous.grant), None, check_owner)
            if not isinstance(tokens, mcp_profiles.McpOAuthTokens):
                raise authentications.RefreshIndeterminateError("MCP refresh returned invalid credentials")
            prior = previous.grant.active_tokens()
            _check_mcp_token_roles(tokens, prior)
            if tokens.refresh_token == prior.refresh_token:
                # The old refresh token may have been consumed. A repeated
                # value in the reply does not authorize sending it again.
                tokens = replace(tokens, refresh_token=None)
        except asyncio.CancelledError:
            # At an IPC owner shutdown delivery is uncertain. The durable
            # marker, even if a second cancellation interrupts cleanup, never
            # lets a later supervisor submit the old refresh token again.
            with contextlib.suppress(CredentialStorageError, authentications.CredentialError):
                await self._finish_mcp_attempt(previous, marker, None)
            raise
        except authentications.RefreshTransientError as error:
            await self._finish_mcp_attempt(previous, marker, None, restore=not error.request_may_have_been_sent)
            if error.request_may_have_been_sent:
                raise authentications.RefreshIndeterminateError("MCP refresh delivery is uncertain") from None
            raise
        except Exception as error:
            with contextlib.suppress(CredentialStorageError, authentications.CredentialError):
                await self._finish_mcp_attempt(previous, marker, None)
            if isinstance(error, authentications.RefreshPermanentError | authentications.CredentialUnavailable):
                raise
            raise authentications.RefreshIndeterminateError("MCP refresh did not complete") from None
        return await self._finish_mcp_attempt(previous, marker, tokens)

    async def _finish_mcp_attempt(self, previous: _BoundMcpGrant, marker: mcp_profiles.McpOAuthGrant, tokens, *, restore=False):
        async with self._locked_document() as [directory_fd, document]:
            current = self._mcp_current_grant(document, previous.profile, previous.grant.grant_id)
            if current.oauth != previous.oauth or current.grant != marker:
                raise authentications.RefreshPermanentError("MCP sign-in changed; restart Loki")
            revision = self._next_revision(document)
            # Proven-unsent restoration keeps the rejected access generation;
            # incrementing it would let callers mistake an old token for a new one.
            selected = previous.grant if restore else replace(
                marker, generation=revision, state="active" if tokens is not None else "reauth-required",
                tokens=tokens, refresh_slot=None, retained_scopes=marker.retained_scopes if tokens is None else None,
            )
            self._mcp_records(document)[current.profile.server_id]["grant"] = self._mcp_grant_data(selected)
            self._write_document_at(directory_fd, document)
            return selected

    async def store_openai_login(self, tokens):
        normalized = tokens.normalized()
        async with self._locked_document() as (
                directory_fd, document):
            revision = self._next_revision(document)
            document["credentials"][OPENAI_CREDENTIAL_KEY] = (
                _active_record(normalized, revision))
            self._write_document_at(directory_fd, document)
        return StoredOpenAICredential(
            "active", revision, normalized)

    async def remove_openai_subscription(self):
        async with self._locked_document() as (
                directory_fd, document):
            existed = (
                OPENAI_CREDENTIAL_KEY in document["credentials"])
            if existed:
                self._next_revision(document)
                del document["credentials"][OPENAI_CREDENTIAL_KEY]
                self._write_document_at(directory_fd, document)
            return existed

    async def rotate_openai_subscription(
            self,
            current: authentications.OpenAITokenSet,
            refresh: Callable[
                [str],
                Awaitable[authentications.RefreshResult],
            ] = authentications.request_openai_token_refresh,
            clock=None):
        """Refresh once under a cross-process, crash-safe transaction."""
        async with self._locked_document() as (
                directory_fd, document):
            now = (clock or time.time)()
            stored = _openai_record(document)
            if stored is None:
                raise authentications.RefreshPermanentError(
                    "OpenAI subscription was logged out")
            if stored.state != "active" or stored.tokens is None:
                raise authentications.RefreshPermanentError(
                    "an interrupted OpenAI refresh requires login")
            if stored.tokens != current:
                # Another supervisor completed a login or refresh first.
                # Its durable state wins without using our stale token.
                return stored.tokens

            attempt_id = secrets.token_urlsafe(24)
            refreshing_revision = self._next_revision(document)
            document["credentials"][OPENAI_CREDENTIAL_KEY] = (
                _inactive_record(
                    "refreshing",
                    refreshing_revision,
                    attempt_id,
                ))
            self._write_document_at(directory_fd, document)

            try:
                result = await refresh(current.refresh_token)
                refreshed = authentications.refreshed_openai_tokens(
                    current, result, now)
            except asyncio.CancelledError:
                self._record_reauth_required(
                    directory_fd, document)
                raise
            except authentications.RefreshTransientError as error:
                if not error.request_may_have_been_sent:
                    self._restore_after_unsent_failure(
                        directory_fd, document, current)
                else:
                    self._record_reauth_required(
                        directory_fd, document)
                raise
            except authentications.RefreshPermanentError:
                self._record_reauth_required(
                    directory_fd, document)
                raise
            except BaseException as error:
                self._record_reauth_required(
                    directory_fd, document)
                raise authentications.RefreshIndeterminateError(
                    "OpenAI refresh failed after its durable attempt "
                    "record was created") from error

            try:
                revision = self._next_revision(document)
                document["credentials"][OPENAI_CREDENTIAL_KEY] = (
                    _active_record(refreshed, revision))
                self._write_document_at(directory_fd, document)
            except CredentialStorageError as error:
                # The already-durable refreshing record omits the old refresh
                # token. Even if the final write fails, another process will
                # fail closed instead of replaying it.
                raise authentications.RefreshIndeterminateError(
                    "OpenAI returned refreshed tokens but Loki could not "
                    "persist them; login is required") from error
            return refreshed

    def _restore_after_unsent_failure(
            self, directory_fd, document, tokens):
        try:
            revision = self._next_revision(document)
            document["credentials"][OPENAI_CREDENTIAL_KEY] = (
                _active_record(tokens, revision))
            self._write_document_at(directory_fd, document)
        except CredentialStorageError as error:
            raise authentications.RefreshIndeterminateError(
                "OpenAI refresh was not sent, but Loki could not restore "
                "the active credential record") from error

    def _record_reauth_required(self, directory_fd, document):
        try:
            revision = self._next_revision(document)
            document["credentials"][OPENAI_CREDENTIAL_KEY] = (
                _inactive_record("reauth-required", revision))
            self._write_document_at(directory_fd, document)
        except CredentialStorageError:
            # The previously fsynced refreshing record is already fail-closed.
            pass

    def load_anthropic_subscription(self, *, strict=True):
        return self._load_bound_subscription(_anthropic_record, strict)

    def load_google_ai_subscription(self, *, strict=True):
        return self._load_bound_subscription(_google_ai_record, strict)

    def _load_bound_subscription(self, read, strict):
        document = self.load_document()
        try:
            return read(document)
        except CredentialStorageError:
            # A bad provider record need not disable other credentials. File
            # and document integrity checks above still fail closed.
            if strict:
                raise
            return None

    async def wait_for_anthropic_refresh(self):
        return await self._wait_for_bound_refresh(ANTHROPIC_REFRESH_LOCK, self.load_anthropic_subscription)

    async def wait_for_google_ai_refresh(self):
        return await self._wait_for_bound_refresh(GOOGLE_AI_REFRESH_LOCK, self.load_google_ai_subscription)

    async def _wait_for_bound_refresh(self, lock, load):
        """Read a live refresh's result, never recover or replay an orphan."""
        stored = None

        def still_refreshing():
            nonlocal stored
            stored = load(strict=False)
            return stored is not None and stored.state == "refreshing"

        async with self._locked_file(lock, wait_while=still_refreshing) as directory_fd:
            if directory_fd is not None:
                stored = load(strict=False)
        return stored

    async def store_anthropic_login(self, tokens):
        return await self._store_bound_login(tokens, ANTHROPIC_CREDENTIAL_KEY, _active_anthropic_record)

    async def store_google_ai_login(self, tokens):
        return await self._store_bound_login(tokens, GOOGLE_AI_CREDENTIAL_KEY, _active_google_ai_record)

    async def _store_bound_login(self, tokens, key, active):
        normalized = replace(tokens, grant_id=secrets.token_urlsafe(24)).normalized()
        async with self._locked_document() as [directory_fd, document]:
            revision = self._next_revision(document)
            document["credentials"][key] = active(normalized, revision)
            self._write_document_at(directory_fd, document)
        return StoredBoundSubscription("active", revision, normalized)

    async def remove_anthropic_subscription(self):
        return await self._remove_bound_subscription(ANTHROPIC_CREDENTIAL_KEY)

    async def remove_google_ai_subscription(self):
        return await self._remove_bound_subscription(GOOGLE_AI_CREDENTIAL_KEY)

    async def _remove_bound_subscription(self, key):
        async with self._locked_document() as [directory_fd, document]:
            if key not in document["credentials"]:
                return False
            self._next_revision(document)
            del document["credentials"][key]
            self._write_document_at(directory_fd, document)
            return True

    async def rotate_anthropic_subscription(
            self, current: authentications.AnthropicTokenSet,
            refresh: Callable[[authentications.AnthropicTokenSet],
                              Awaitable[authentications.AnthropicRefreshResult]] = (
                                  authentications.request_anthropic_token_refresh),
            clock=None):
        async def rotate(tokens):
            result = await refresh(tokens)
            return authentications.refreshed_anthropic_tokens(tokens, result, (clock or time.time)())

        return await self._rotate_bound_subscription(
            current, rotate, label="Anthropic", lock=ANTHROPIC_REFRESH_LOCK,
            key=ANTHROPIC_CREDENTIAL_KEY, record_type=ANTHROPIC_RECORD_TYPE,
            read=_anthropic_record, finish=self._finish_anthropic_attempt,
        )

    async def rotate_google_ai_subscription(self, current, rotate=authentications.rotate_google_ai_tokens):
        return await self._rotate_bound_subscription(
            current, rotate, label=google_subscriptions.PROVIDER_NAME, lock=GOOGLE_AI_REFRESH_LOCK,
            key=GOOGLE_AI_CREDENTIAL_KEY, record_type=GOOGLE_AI_RECORD_TYPE,
            read=_google_ai_record, finish=self._finish_google_ai_attempt,
        )

    async def _rotate_bound_subscription(self, current, rotate, *, label, lock, key, record_type, read, finish):
        """Rotate the durable grant without holding the document lock over HTTP.

        Google must keep its proof key with the exact refresh grant. The
        Anthropic transaction already protects that lifetime: serialize one
        issuer's refresh, remove all secrets from its marker before delivery,
        and refuse publication if a concurrent login or logout replaced it.
        """
        attempt = None
        try:
            async with self._locked_file(lock):
                async with self._locked_document() as [directory_fd, document]:
                    stored = read(document)
                    if stored is None:
                        raise authentications.RefreshPermanentError(f"{label} subscription was logged out")
                    if stored.state != "active" or stored.tokens is None:
                        raise authentications.RefreshPermanentError(f"An interrupted {label} refresh requires login")
                    if stored.tokens.grant_id != current.grant_id:
                        raise authentications.RefreshPermanentError(f"{label} login changed; restart Loki")
                    if stored.tokens != current:
                        return stored.tokens  # Another supervisor refreshed this grant.
                    attempt = self._next_revision(document)
                    document["credentials"][key] = _inactive_bound_record(record_type, "refreshing", attempt)
                    self._write_document_at(directory_fd, document)

                refreshed = await self._exchange_bound_refresh(attempt, current, rotate, finish, label)
                await finish(attempt, refreshed)
                return refreshed
        except asyncio.CancelledError as error:
            if attempt is None:
                error.request_may_have_been_sent = False
            raise
        except (CredentialStorageError, OSError) as error:
            if attempt is None:
                raise authentications.RefreshTransientError(f"Could not prepare {label} token refresh") from error
            raise authentications.RefreshIndeterminateError(
                f"Could not finalize {label} token refresh; log in again") from error

    async def _exchange_bound_refresh(self, attempt, current, rotate, finish, label):
        async def invalidate():
            with contextlib.suppress(CredentialStorageError, OSError, authentications.RefreshPermanentError):
                # The token-free marker already fails closed if a subsequent
                # write can't settle it or another login owns the record now.
                await finish(attempt, None)

        try:
            return await rotate(current)
        except asyncio.CancelledError as error:
            unsent = not getattr(error, "request_may_have_been_sent", True)
            try:
                await finish(attempt, current if unsent else None)
            except (CredentialStorageError, OSError, authentications.RefreshPermanentError):
                error.request_may_have_been_sent = True
            raise
        except authentications.RefreshTransientError as error:
            if not error.request_may_have_been_sent:
                await finish(attempt, current)
            else:
                await invalidate()
            raise
        except authentications.RefreshPermanentError:
            await invalidate()
            raise
        except Exception as error:
            await invalidate()
            raise authentications.RefreshIndeterminateError(f"{label} refresh did not complete; log in again") from error

    async def _finish_anthropic_attempt(self, attempt, tokens):
        await self._finish_bound_attempt(attempt, tokens, label="Anthropic", key=ANTHROPIC_CREDENTIAL_KEY,
                                         record_type=ANTHROPIC_RECORD_TYPE, read=_anthropic_record,
                                         active=_active_anthropic_record)

    async def _finish_google_ai_attempt(self, attempt, tokens):
        await self._finish_bound_attempt(attempt, tokens, label=google_subscriptions.PROVIDER_NAME,
                                         key=GOOGLE_AI_CREDENTIAL_KEY, record_type=GOOGLE_AI_RECORD_TYPE,
                                         read=_google_ai_record, active=_active_google_ai_record)

    async def _finish_bound_attempt(self, attempt, tokens, *, label, key, record_type, read, active):
        async with self._locked_document() as [directory_fd, document]:
            stored = read(document)
            if stored is None or stored.revision != attempt or stored.state != "refreshing":
                raise authentications.RefreshPermanentError(f"{label} login changed; restart Loki")
            revision = self._next_revision(document)
            document["credentials"][key] = (
                _inactive_bound_record(record_type, "reauth-required", revision)
                if tokens is None else active(tokens, revision)
            )
            self._write_document_at(directory_fd, document)
