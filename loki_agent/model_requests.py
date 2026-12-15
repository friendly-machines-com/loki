"""Model request execution, streaming, retries, and response interpretation.

The runtime captures request inputs before awaiting. This module owns no global
Session, active provider, tool registry, or transcript-persistence policy.
"""

import asyncio
import copy
import hashlib
import json
import logging
import math
import os
import random
import shutil
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from pprint import pformat

from . import authentications, connections, diagnostics, formats, http_client, protocols, recoveries, sse
from . import google_interactions, google_subscriptions
from . import response_headers as header_observations
from .lifetimes import OperationCancelled, wait_with_cancel
from .settings import CompactionSettings


@dataclass(frozen=True)
class RequestContext:
    """Borrowed authority/identity selected before awaiting one operation.

    Buffered and streaming executors read config's selected provider/auth spec;
    credential_authority supplies their request leases and bounded 401 refresh,
    never hook JSON or provider response data. conversation_id partitions cache
    and provider sessions; root_conversation_id supplies delegated-tree identity
    headers. response_headers is the inference process's diagnostic Store: both
    executors observe into it, but neither closes or replaces that shared owner.

    These references are not a turn retry budget or cancellation state. The
    separate TurnRecovery spans multiple sampling contexts and is passed intact
    by its frontend owner; putting its counter here would reset it per request.
    """

    config: connections.RuntimeConfig | None
    credential_authority: authentications.CredentialAuthority | None
    conversation_id: str
    root_conversation_id: str
    response_headers: header_observations.Store
    # Keep the same immutable permission for deciding when the turn may pause
    # and which compaction request it may send. Never part of the wire payload.
    compaction_settings: CompactionSettings = CompactionSettings()


HTTP_RETRY_MAX_ATTEMPTS_LLM = 3     # for chat-completion POSTs (with idempotency key)
# Idempotency-key header injected on every chat-completion POST so the provider
# can dedup a retry. Anthropic honors this server-side; OpenAI-compat servers
# may ignore it and bill for each attempt -- set HTTP_RETRY_MAX_ATTEMPTS_LLM=1
# if your provider does not honor the header.
LLM_IDEMPOTENCY_HEADER_ANTHROPIC = "anthropic-idempotency-key"
LLM_IDEMPOTENCY_HEADER_OPENAI = "Idempotency-Key"
CODEX_TURN_STATE_HEADER = "x-codex-turn-state"
OPENCODE_SESSION_HEADER = "x-opencode-session"


@dataclass(frozen=True)
class TurnThinkingSettings:
    """The thinking settings of one logical turn, captured before any
    inference starts.

    Every request in the turn -- terminal inference, tool continuations,
    tool-less helpers, delegated inference -- uses this same snapshot, so
    changes made mid-turn apply to the next turn, never halfway through
    this one.
    """

    effort: str | None = None
    mode: str | None = None
    budget: int | None = None
    retention: str = "default"
    traces: str = "off"


@dataclass
class CodexTurnState:
    """Opaque sticky-routing state for one logical Codex turn.

    The ChatGPT backend mints this value on the first successful response.
    Every later sampling request in the same user turn must echo that exact
    first value. It is deliberately neither interpreted nor persisted.
    """

    value: str | None = None

    def capture(self, value):
        # Match Codex's OnceLock semantics: absence does nothing and the first
        # actual header value wins, even if a later response supplies another.
        if self.value is None and isinstance(value, str):
            self.value = value


def _http_retry_after(headers):
    """Retain the server's HTTP wait minimum for user-turn recovery.

    Native Responses wait hints do not cover an HTTP 429/503 rejection, and
    ApiError previously discarded these headers. The status display is not an
    alternative: its saved observations may belong to a different response.
    Use only this failure's header; malformed/nonfinite values supply no wait
    rather than authorizing an invalid or infinite sleep.
    """
    value = headers.get("retry-after")
    if not isinstance(value, str):
        return None
    value = value.strip(" \t")
    try:
        if value and value.isascii() and value.isdecimal():
            delay = float(value)
        else:
            if any(ord(character) < 32 or ord(character) == 127 for character in value):
                return None
            deadline = parsedate_to_datetime(value)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            delay = max(0, deadline.timestamp() - time.time())
        return delay if math.isfinite(delay) else None
    except (ValueError, TypeError, OverflowError, OSError):
        return None


class ApiError(Exception):
    """One failed HTTP response, retained for rendering and recovery policy.

    str(error) intentionally stays the short status summary. A hook deciding
    whether to wait needs the native context/quota code and body explanation,
    so retain those parsed facts rather than making policy parse display text.
    The error owns this response's body and wait hints; neither credentials nor
    the unrelated saved response-header store enter the hook payload.
    """

    def __init__(self, request_url: str, status: int, reason: str, body_text: str,
                 *, headers=None):
        self.request_url = request_url
        self.status = status
        self.reason = reason
        self.body_text = body_text
        try:
            self.body = json.loads(body_text) if body_text else None
        except json.JSONDecodeError:
            self.body = None
        details = self.body.get("error", self.body) if isinstance(self.body, dict) else self.body
        self.error_details = details if details is not None else body_text
        fields = protocols.provider_error_fields(details)
        self.code = fields.get("provider_code")
        self.provider_error_type = fields.get("provider_error_type")
        self.category = fields.get("error_category")
        self.error_message = fields.get("error_message") or (
            details if isinstance(details, str) and details else body_text or self.summary())
        headers = headers or {}
        waits = [_http_retry_after(headers),
                 protocols._response_retry_after(self.code, self.error_message)]
        self.retry_after = max((wait for wait in waits
                                if isinstance(wait, int | float)
                                and math.isfinite(wait) and wait >= 0), default=None)
        # Advisory rate-limit facts, not authority to retry or mandatory waits.
        # These come only from this failed response, not the status store.
        self.rate_limit_headers = {
            name: value for name, value in headers.items()
            if isinstance(name, str) and isinstance(value, str)
            and name in {
                "x-codex-primary-used-percent", "x-codex-secondary-used-percent",
                "x-codex-primary-window-minutes", "x-codex-secondary-window-minutes",
                "x-codex-primary-reset-at", "x-codex-secondary-reset-at",
                "x-ratelimit-limit-requests", "x-ratelimit-limit-tokens",
                "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens",
                "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
            }
        }
        super().__init__(self.summary())

    def summary(self) -> str:
        return f"API Error for <{self.request_url}>: HTTP {self.status} {self.reason}"

    def formatted_body(self) -> str:
        if self.body is not None:
            # API error bodies are often JSON dictionaries. Pretty-print them so
            # terminal errors stay readable. Use the real terminal width instead
            # of an arbitrary fixed column so wide terminals are not wrapped early.
            width = shutil.get_terminal_size(fallback=(80, 24)).columns
            return pformat(self.body, width=width)
        return self.body_text

    def formatted(self, *, include_streaming_hint: bool = True) -> str:
        body = self.formatted_body()
        if not body:
            return self.summary()
        return f"{self.summary()}:\n{body}"


class StreamingApiError(ApiError):
    def formatted(self, *, include_streaming_hint: bool = True) -> str:
        # Rationale: retain the conditional opt-out hint on streaming HTTP failures:
        # API compatibility does not establish streaming capability. A backend
        # may reject streaming while remaining usable without it, so the error
        # must expose the operator's non-streaming recovery option.
        #
        # Protocol contracts checked on 2026-11-05:
        # - Anthropic Messages (POST /v1/messages): stream is optional; true
        #   selects SSE. HTTP 400 / invalid_request_error describes invalid
        #   request format/content, not specifically unsupported streaming.
        #   The checked docs specify no dedicated streaming-unsupported code.
        # - OpenAI Chat Completions (POST /v1/chat/completions): stream is
        #   optional, defaults to false, and selects SSE when true. Parameter
        #   support can differ by model. The checked docs specify no particular
        #   status/code combination for unsupported streaming.
        # - OpenAI Responses (POST /v1/responses): stream is optional, defaults
        #   to false, and selects typed SSE events when true. An SSE error event
        #   does not establish unsupported streaming; the checked docs specify
        #   no dedicated streaming-unsupported rejection code.
        #
        # Those official APIs support streaming, but third-party "compatible"
        # implementations need not implement every optional feature or share
        # error codes. HTTP 400 alone is not a capability verdict, and parsing
        # arbitrary provider messages would not supply a reliable contract.
        # Keep the workaround conditional rather than requiring a guessed
        # diagnosis: its presence on a 429/503 does not claim streaming caused
        # that failure, and the hint does not determine retry eligibility.
        #
        # The approved fallback is manual: report the actual error and suggest
        # LOKI_STREAM=0. Do not silently change modes and resend inference;
        # that can duplicate generation/output. If the original response is
        # ordinary JSON rather than SSE, accept it WITHOUT a second request.
        # Any narrowing/removal must preserve the explicit recovery guidance.
        # Regression contract: HTTP 400 with "stream unsupported" includes
        # this hint; an ordinary JSON response causes no resubmission.
        #
        # Sources for the protocol facts (absence here does not mean no
        # implementation can ever emit its own streaming-unsupported code):
        # <https://platform.claude.com/docs/en/api/messages/create>
        # <https://platform.claude.com/docs/en/api/errors>
        # <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create>
        # <https://developers.openai.com/api/reference/resources/responses/methods/create>
        # <https://developers.openai.com/api/docs/guides/streaming-responses>
        # <https://developers.openai.com/api/docs/guides/error-codes>
        detail = super().formatted()
        if include_streaming_hint:
            detail += ("\nStreaming was requested. If this server does not support "
                       "streaming, set LOKI_STREAM=0.")
        return detail


class GoogleAIQuotaError(StreamingApiError):
    # Ultra has no buffered mode to suggest and its quota errors may arrive
    # as JSON, an array of Status objects, or SSE. Only a known per-minute
    # rejection permits another sampling request under existing recovery.
    def __init__(self, request_url, status, reason, body, *, headers):
        code, message, retryable = google_interactions.quota_rejection(status, body)
        super().__init__(request_url, status, reason, json.dumps({"error": {"code": code, "message": message}}),
                         headers=headers)
        self.retry_forbidden = not retryable

    def formatted(self, *, include_streaming_hint=True):
        return super().formatted(include_streaming_hint=False)


def format_error(error: BaseException, *, include_streaming_hint: bool = True) -> str:
    """Render a request failure without changing its type or retry facts.

    Hook fields are for policy, not presentation: their error_message can be
    only the provider's explanation, without status or HTTP body. Ordinary
    inference and always-streamed compaction need the same details; only the
    former can offer the HTTP streaming opt-out. Frontends own the output sink.
    """
    if isinstance(error, ApiError | protocols.ResponseApiError) and error.category == "audio_input":
        message = error.error_message if isinstance(error, ApiError) else str(error)
        return f"{message}\nStart a new chat with fewer, shorter or re-encoded recordings."
    if isinstance(error, ApiError):
        return error.formatted(include_streaming_hint=include_streaming_hint)
    if isinstance(error, protocols.ResponseApiError):
        return error.formatted()
    return diagnostics.exception_text(error)


def failure_event(error) -> dict | None:
    """Preserve one request failure in the existing model/tool event vocabulary.

    Prepared-request replay and the tool loop have explicit exception boundaries.
    This helper translates their already-selected failures to shared event data;
    it does not select arbitrary exceptions intercepted by a catch-all.
    The original exception stays in error for final terminal/ACP formatting;
    only recoveries.failure_fields converts its safe diagnostic facts to JSON.
    A DecodedTurn comes from the tool loop after saving its canonical response;
    its native failure uses the same Responses classifier as streamed failures,
    including retry-delay hints. Unexpected local exceptions are not candidates.
    """
    if isinstance(error, formats.DecodedTurn):
        if error.complete:
            return None
        status = error.metadata.get("status")
        failure = {
            "type": "response_failed" if status == "failed" else "response_incomplete",
            "status": status,
            "stop_reason": error.metadata.get("stop_reason"),
            "protocol_data": copy.deepcopy(error.metadata.get("protocol_data")),
        }
        if error.metadata.get("protocol") == google_subscriptions.PROTOCOL:
            failure["retry_forbidden"] = True
        native = failure["protocol_data"]
        native = native.get(formats.OPENAI_RESPONSES) if isinstance(native, dict) else None
        if status == "failed" and isinstance(native, dict):
            failure["error"] = protocols.response_failed_error({"response": native})
            if failure["error"].category == "audio_input":
                failure["retry_forbidden"] = True
        return failure
    if isinstance(error, ApiError | protocols.ResponseApiError):
        kind = "api_error"
    elif isinstance(error, protocols.StreamProtocolError):
        kind = "stream_error"
    elif isinstance(error, protocols.ProtocolError):
        kind = "provider_error"
    elif isinstance(error, OSError):
        kind = "network_error"
    else:
        return None
    failure = {"type": kind, "error": error}
    # The rejected recording is part of the saved request. Neither backoff
    # nor a fresh idempotency key can change its duration or decoded size.
    if getattr(error, "retry_forbidden", False) or getattr(error, "category", None) == "audio_input":
        failure["retry_forbidden"] = True
    return failure


def _codex_turn_state_for_request(
        config, request_url, supplied_state=None):
    """Return routing state only for the authenticated Codex Responses URL."""
    if (config is None
            or config.chat_provider.kind != protocols.OPENAI_RESPONSES
            or config.auth_spec is None
            or config.auth_spec.scheme != "openai-subscription"
            or request_url != config.chat_provider.chat_url):
        return None
    if supplied_state is not None:
        return supplied_state
    # A direct one-off request still needs stable state across its own
    # transport retries, even though it has no enclosing tool loop.
    return CodexTurnState()


# Subscription inference is refused with 429 when the system prompt lacks the
# billing banner, whatever the account's quota actually is. The banner is the
# first system block. Its trailing group is derived from the first user
# message, so a request that reads a different opening must not reuse another
# request's value; compute it here instead of pinning one.
ANTHROPIC_BILLING_VERSION = "2.1.325"
# The derivation mixes in a constant this package does not have. The endpoint
# accepted an empty one in live testing, so the shape is preserved without
# pretending to reproduce a value we cannot see.
ANTHROPIC_BILLING_SALT = ""


def _first_user_text(payload):
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return ""
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text = block.get("text")
                    if isinstance(text, str):
                        return text
        return ""
    return ""


def anthropic_billing_text(payload):
    """Build the billing banner that must lead the system prompt."""
    text = _first_user_text(payload)
    sample = "".join(
        text[index] if index < len(text) else "0"
        for index in (4, 7, 20))
    suffix = hashlib.sha256(
        f"{ANTHROPIC_BILLING_SALT}{sample}"
        f"{ANTHROPIC_BILLING_VERSION}".encode("utf-8")
    ).hexdigest()[:3]
    return (
        f"x-anthropic-billing-header: cc_version="
        f"{ANTHROPIC_BILLING_VERSION}.{suffix}; "
        "cc_entrypoint=sdk-cli; cch=00000;")


def _prepare_anthropic_billing(payload, config):
    """Prepend the billing system block for subscription inference only."""
    if (config is None or config.auth_spec is None
            or config.auth_spec.scheme != "anthropic-subscription"):
        return payload
    if not isinstance(payload, dict):
        return payload
    system = payload.get("system")
    block = {"type": "text", "text": anthropic_billing_text(payload)}
    if system is None:
        return dict(payload, system=[block])
    if isinstance(system, str):
        # A string system prompt would otherwise skip the banner, and the
        # endpoint refuses the request as if it had none.
        system = [{"type": "text", "text": system}] if system else []
    if isinstance(system, list):
        return dict(payload, system=[block, *system])
    # An unrecognized shape is left alone: the protocol layer rejects it with
    # a message naming the actual field, which is more useful than a 429.
    return payload


def _prepare_anthropic_client_headers(headers, config, context):
    """Send the client identity the OAuth grant was issued to.

    The account attributes subscription quota and billing to the client the
    token was registered for. Only the subscription scheme gets these values;
    API-key traffic keeps Loki's own identity. Returns the User-Agent for the
    transport to send, or None to keep its default.
    """
    if (config is None or config.auth_spec is None
            or config.auth_spec.scheme != "anthropic-subscription"):
        return None
    headers.update(authentications.ANTHROPIC_CLIENT_HEADERS)
    headers["X-Claude-Code-Session-Id"] = context.root_conversation_id
    return authentications.ANTHROPIC_CLIENT_USER_AGENT


def _prepare_codex_session_headers(headers, session):
    # Codex 0.144.1 uses persistent agent-tree identity for session-id, and
    # individual thread identity for both thread-id and x-client-request-id.
    # These are not per-request UUIDs or the ephemeral turn-state token.
    owned = {
        "session-id": session.root_conversation_id,
        "thread-id": session.conversation_id,
        "x-client-request-id": session.conversation_id,
    }
    for name in list(headers):
        if str(name).lower() in owned:
            del headers[name]
    headers.update(owned)


def _prepare_codex_turn_headers(headers, turn_state):
    if turn_state is None:
        return
    # Do not accept a caller-supplied or differently-cased stale value. The
    # only valid token is the first value captured in this logical turn.
    for name in list(headers):
        if str(name).lower() == CODEX_TURN_STATE_HEADER:
            del headers[name]
    if turn_state.value is not None:
        headers[CODEX_TURN_STATE_HEADER] = turn_state.value


def _capture_codex_turn_state(headers, turn_state):
    if turn_state is None or not isinstance(headers, dict):
        return
    for name, value in headers.items():
        if str(name).lower() == CODEX_TURN_STATE_HEADER:
            turn_state.capture(value)
            return


_OPENCODE_GO_INFERENCE_PATHS = frozenset({
    # Legacy Zen Go inference paths; retained so existing configurations
    # keep receiving a conversation identity.
    "/zen/go/v1/chat/completions",
    "/zen/go/v1/messages",
    "/zen/go/v1/responses",
    # Current OpenCode Go inference paths (see opencode.ai/docs/go).
    "/inference/go/openai/v1/chat/completions",
    "/inference/go/anthropic/v1/messages",
    "/inference/go/openai/v1/responses",
})


def _opencode_session_id_for_request(
        config, request_url, supplied_session_id=None):
    """Return conversation state only for canonical OpenCode Go inference."""
    if (config is None
            or request_url != config.chat_provider.chat_url):
        return None
    parsed = urllib.parse.urlparse(request_url)
    try:
        canonical_target = (
            parsed.scheme.lower() == "https"
            and parsed.hostname == "opencode.ai"
            and parsed.port in [None, 443]
            and parsed.username is None
            and parsed.password is None
            and parsed.path.rstrip("/") in _OPENCODE_GO_INFERENCE_PATHS
        )
    except ValueError:
        canonical_target = False
    if not canonical_target:
        return None
    if (not isinstance(supplied_session_id, str)
            or not supplied_session_id):
        raise ValueError(
            "OpenCode Go requests require a conversation identity")
    return supplied_session_id


def _prepare_opencode_session_headers(headers, session_id):
    if session_id is None:
        return
    # Provider headers and saved connection data are not authority to choose
    # conversation identity. Remove any casing variant before installing the
    # value owned by the current Session.
    for name in list(headers):
        if str(name).lower() == OPENCODE_SESSION_HEADER:
            del headers[name]
    headers[OPENCODE_SESSION_HEADER] = session_id


def _chat_response_observer(config, request_url, *, context):
    if config is None or request_url != config.chat_provider.chat_url:
        return None
    provider = config.chat_provider
    credential = config.auth_spec.credential if config.auth_spec else None
    return context.response_headers.observer(
        request_url, credential.encode() if credential else None,
        config.model, provider.provider_id, provider.provider_name)


def input_too_large(error, provider):
    """Only a definite size rejection permits a smaller summary request.

    Chat and Responses HTTP/SSE errors already carry the shared native
    classification. Messages also has a specific first-party length diagnostic;
    neither a generic 400 nor arbitrary provider prose identifies overflow.
    A provider prohibition on retry (notably Ultra) still takes precedence.
    """
    if getattr(error, "retry_forbidden", False):
        return False
    if getattr(error, "category", None) == "context_window" or getattr(error, "status", None) == 413:
        return True
    return (provider.kind == protocols.ANTHROPIC_MESSAGES
            and provider.chat_url in [authentications.ANTHROPIC_MESSAGES_URL, authentications.ANTHROPIC_BETA_MESSAGES_URL]
            and (getattr(error, "status", None) == 400 or isinstance(error, protocols.StreamProtocolError))
            and getattr(error, "provider_error_type", None) == "invalid_request_error"
            and getattr(error, "error_message", "").lower().startswith("prompt is too long"))


async def async_provider_request(
        method: str, request_url: str, payload=None,
        request_headers: dict | None = None, report_errors: bool = False,
        show_timing: bool = False, cancel_check=None,
        codex_turn_state=None,
        opencode_session_id=None, *, context: RequestContext,
        recovery: recoveries.TurnRecovery | None = None, resize_on_overflow=False) -> protocols.ProviderResponse:
    """Execute a prepared provider request without transferring its identity.

    recovery is borrowed only for inference POSTs from the terminal/ACP turn.
    Its decisions also cover the caller's history continuation; this executor
    must not reset that accounting or generate a new idempotency key on replay.
    Read-only GET callers and tool-less/subagent calls retain their existing
    request policy when no user-turn recovery object is supplied.
    """
    start = time.perf_counter()
    config = context.config
    method = method.upper()
    if recovery is not None and method != "POST":
        raise ValueError("turn recovery applies only to inference POSTs")
    observe = (_chat_response_observer(config, request_url, context=context)
               if method == "POST" else None)
    if method not in {"GET", "POST"}:
        raise ValueError("provider request method must be GET or POST")
    if method == "GET" and payload is not None:
        raise ValueError("GET provider requests cannot contain a payload")
    if method == "POST" and payload is None:
        raise ValueError("POST provider requests require a payload")
    if method == "POST":
        payload = _prepare_anthropic_billing(payload, config)
    body = (
        json.dumps(payload).encode("utf-8")
        if method == "POST" else b"")
    turn_state = (
        _codex_turn_state_for_request(
            config, request_url, codex_turn_state)
        if method == 'POST' else None)
    opencode_session_id = (
        _opencode_session_id_for_request(
            config, request_url, opencode_session_id)
        if method == 'POST' else None)

    base_headers = request_headers
    if base_headers is None:
        base_headers = (
            config.chat_provider.headers if config else {})
    # Copy so the per-call idempotency key below does not mutate the cached
    # provider headers shared across requests.
    base_headers = dict(base_headers)
    if turn_state is not None:
        _prepare_codex_session_headers(base_headers, context)
    client_user_agent = _prepare_anthropic_client_headers(
        base_headers, config, context)

    retry_attempts = http_client.HTTP_RETRY_MAX_ATTEMPTS
    request_timeout = http_client.HTTP_DEFAULT_TIMEOUT_S
    response_timeout = http_client.HTTP_DEFAULT_TIMEOUT_S
    if method == 'POST':
        # Best-effort server-side dedup; Anthropic honors this header on
        # /v1/messages. OpenAI-compat servers may ignore it.
        kind = config.chat_provider.kind if config else None
        header = (LLM_IDEMPOTENCY_HEADER_ANTHROPIC
                  if kind == protocols.ANTHROPIC_MESSAGES
                  else LLM_IDEMPOTENCY_HEADER_OPENAI)
        base_headers[header] = uuid.uuid4().hex
        # A user turn's shared recovery object replaces the fixed retry policy,
        # rather than stacking another budget outside HTTP's automatic retries.
        # This function still owns body/key replay and its bounded 401 refresh.
        retry_attempts = 1 if recovery is not None else HTTP_RETRY_MAX_ATTEMPTS_LLM
        # Waiting for the response deliberately has no duration: a model may
        # compute silently for a long time (local inference, server-side
        # compaction), and elapsed silence is not evidence of failure.
        # Connection setup and request delivery stay bounded; user
        # cancellation remains the stop mechanism.
        response_timeout = None

    rejected_generation = None
    recovered = False
    while True:
        headers_to_use, lease = (
            await authentications.authorized_request_headers(
                context.credential_authority,
                config.auth_spec if config is not None else None,
                request_url,
                base_headers,
                rejected_generation,
            ))
        _prepare_opencode_session_headers(
            headers_to_use, opencode_session_id)
        transport_options = {
            "body": body,
            "headers_in": headers_to_use,
            "timeout": request_timeout,
            "response_timeout": response_timeout,
            "max_bytes": http_client.HTTP_MAX_RESPONSE_BYTES,
            "retry_max_attempts": retry_attempts,
            "retry_base_delay_s": http_client.HTTP_RETRY_BASE_DELAY_S,
            "retry_max_jitter_s": http_client.HTTP_RETRY_MAX_JITTER_S,
            "retry_backoff_factor": http_client.HTTP_RETRY_BACKOFF_FACTOR,
            "cancel_check": cancel_check,
        }
        if client_user_agent is not None:
            # Only the subscription path selects a client identity; other
            # requests keep the transport's own User-Agent and its callers'
            # existing transport contract.
            transport_options["user_agent"] = client_user_agent

        def on_response_headers(status, headers):
            if observe is not None:
                observe(status, headers)
            if 200 <= status < 300:
                _capture_codex_turn_state(headers, turn_state)

        if observe is not None or turn_state is not None:
            transport_options["on_response_headers"] = on_response_headers
        if turn_state is not None:
            transport_options["prepare_attempt_headers"] = (
                lambda headers: _prepare_codex_turn_headers(headers, turn_state))
        # The HTTP transport exposes delivery/network failures as OSError;
        # HttpRequestDeliveryError also derives from it. API status and JSON
        # failures are handled below, not selected by a catch-all classifier.
        try:
            response = await http_client.async_http_request(
                method,
                request_url,
                **transport_options,
            )
        except OSError as error:
            if recovery is not None and await recovery.retry(failure_event(error)):
                continue
            raise
        if (response.status == 401
                and lease is not None
                and lease.refreshable
                and not recovered):
            # The generation check in the broker ensures concurrent stale
            # 401s observe an already-refreshed token instead of replaying
            # the rotating refresh token.
            rejected_generation = lease.generation
            recovered = True
            continue
        response_text = http_client.decode_text(response.body, response.headers)
        if response.status >= 400:
            error = ApiError(request_url, response.status, response.reason, response_text,
                             headers=response.headers)
            if resize_on_overflow and input_too_large(error, config.chat_provider):
                raise error
            if recovery is not None and await recovery.retry(failure_event(error)):
                continue
            raise error
        # JSON decoding belongs to this prepared request too: no response has
        # been published, so a retry must keep the same body/idempotency key.
        try:
            data = json.loads(response_text)
        except json.JSONDecodeError as cause:
            error = protocols.ProtocolError(
                f"response from <{request_url}> was not valid JSON: "
                f"{cause.msg}",
                payload=response_text,
            )
            if recovery is not None and await recovery.retry(failure_event(error)):
                continue
            raise error from cause
        break

    elapsed = time.perf_counter() - start
    if show_timing:
        logging.getLogger(__name__).debug(
            "LLM Response Time: %.3fs", elapsed)
    return protocols.ProviderResponse(
        data,
        effective_model=(
            protocols.openai_response_model_header(response.headers)
            if turn_state is not None else None),
    )


async def _next_stream_chunk(iterator, cancel_check):
    # Refuse to resume the body after a cancelling delta. HttpBodyStream owns
    # the active read and gives revocation priority over its simultaneous
    # result or failure; a second supervisor here adds no independent owner.
    if cancel_check():
        raise recoveries.Cancelled()
    return await anext(iterator)


async def _collect_stream_body(iterator, first_chunk, cancel_check):
    chunks = [first_chunk] if first_chunk else []
    while True:
        try:
            chunk = await _next_stream_chunk(iterator, cancel_check)
        except StopAsyncIteration:
            return b"".join(chunks)
        chunks.append(chunk)


def _stream_body_kind(content_type, first_chunk):
    # Leading whitespace is legal before a JSON document but NOT before an
    # SSE field (SseDecoder would drop such a line), so strip it only for
    # the JSON check: "   data:" classifies as JSON and fails loudly, not
    # as SSE that silently loses its first event.
    prefix = first_chunk.lstrip()
    if prefix.startswith((b"{", b"[")):
        return "json"
    # A UTF-8 BOM may precede the first SSE line; SseDecoder strips one
    # per line itself (sse.py), so the sniffer must accept it here too.
    if first_chunk.startswith(b"\xef\xbb\xbf"):
        if first_chunk[3:].lstrip().startswith(
                (b"data:", b"event:", b":")):
            return "sse"
    if first_chunk.startswith((b"data:", b"event:", b":")):
        return "sse"
    media_type = content_type.partition(";")[0].strip().lower()
    if media_type == "text/event-stream":
        return "sse"
    if media_type in ["application/json", "application/problem+json"]:
        return "json"
    return "json"


_STREAM_MARKERS = (b"data:", b"event:", b":")


def _prefix_ambiguous(prefix):
    """Whether prefix so far could still become an SSE field marker.

    A first TCP read can end mid-marker ("da", "data") or hold only
    whitespace; such prefixes must not be classified yet, and one more
    chunk resolves them. Whitespace alone stays ambiguous even though a
    leading-whitespace stream cannot be SSE, because the whitespace may be
    the padding of a JSON document whose "{" arrives in the next chunk.
    """
    stripped = prefix.lstrip()
    if not stripped:
        return True
    if stripped.startswith(b"\xef\xbb\xbf"):
        stripped = stripped[3:]
        if not stripped:
            return True
    return any(marker.startswith(stripped) for marker in _STREAM_MARKERS)


async def _first_body_chunk(iterator, cancel_check):
    """Read body bytes until the SSE-vs-JSON sniff can decide.

    Returns the concatenated bytes (b"" on immediate EOF). Extra reads
    happen only while the bytes so far are still an ambiguous prefix of an
    SSE marker, so a normal first line (or JSON body) never blocks on this
    bounded lookahead.
    """
    chunks = []
    total = 0
    while True:
        try:
            chunk = await _next_stream_chunk(iterator, cancel_check)
        except StopAsyncIteration:
            return b"".join(chunks)
        if chunk:
            chunks.append(chunk)
            total += len(chunk)
        if not _prefix_ambiguous(b"".join(chunks)[-64:]):
            return b"".join(chunks)


async def _async_chat_stream_request_once(
        request_url, payload, request_headers, on_text_delta, cancel_check,
        codex_turn_state=None, observe=None, on_reasoning_delta=None,
        user_agent=None, *, config) -> protocols.ProviderResponse:
    payload = _prepare_anthropic_billing(payload, config)
    body = json.dumps(payload).encode("utf-8")
    # Connection setup and delivery keep the transport budget; waiting for
    # the stream -- before the first token and between tokens -- deliberately
    # has no duration: a model may compute silently for a long time (local
    # inference, server-side compaction), and elapsed silence is not evidence
    # of failure. User cancellation remains the stop mechanism.
    async with http_client.async_http_stream(
            "POST",
            request_url,
            body=body,
            headers_in=request_headers,
            timeout=http_client.HTTP_DEFAULT_TIMEOUT_S,
            response_timeout=None,
            max_bytes=http_client.HTTP_MAX_RESPONSE_BYTES,
            cancel_check=cancel_check,
            user_agent=user_agent) as response:
        if observe is not None:
            observe(response.status, response.headers)
        effective_model = (
            protocols.openai_response_model_header(response.headers)
            if codex_turn_state is not None else None)
        if 200 <= response.status < 300:
            # Capture as soon as the HTTP headers arrive. If the body then
            # fails before yielding an SSE event, the transport retry must
            # already be able to replay the routing token.
            _capture_codex_turn_state(
                response.headers, codex_turn_state)
        iterator = response.body.__aiter__()
        first_chunk = await _first_body_chunk(iterator, cancel_check)
        google = config.chat_provider.kind == google_subscriptions.PROTOCOL

        if response.status >= 400 or (google and not 200 <= response.status < 300):
            try:
                response_body = await _collect_stream_body(
                    iterator, first_chunk, cancel_check)
            except OSError as e:
                if first_chunk:
                    raise protocols.StreamProtocolError(
                        f"HTTP response body interrupted: {e}") from e
                raise
            response_text = http_client.decode_text(
                response_body, response.headers)
            error_type = GoogleAIQuotaError if google else StreamingApiError
            raise error_type(request_url, response.status, response.reason, response_text, headers=response.headers)

        if _stream_body_kind(
                response.header("content-type"), first_chunk) == "json":
            if google:
                raise protocols.StreamProtocolError("Google AI Ultra did not send a response stream")
            try:
                response_body = await _collect_stream_body(
                    iterator, first_chunk, cancel_check)
            except OSError as e:
                if first_chunk:
                    raise protocols.StreamProtocolError(
                        f"HTTP response body interrupted: {e}") from e
                raise
            try:
                return protocols.ProviderResponse(
                    json.loads(http_client.decode_text(
                        response_body, response.headers)),
                    effective_model=effective_model,
                )
            except json.JSONDecodeError as e:
                raise protocols.StreamProtocolError(
                    "streaming response was neither valid SSE nor JSON: "
                    f"{e}") from e

        accumulator = config.chat_provider.stream_accumulator(
            on_text_delta, on_reasoning_delta)

        def observed_model():
            return (
                effective_model
                or getattr(accumulator, "effective_model", None))

        decoder = sse.SseDecoder()
        received_body = bool(first_chunk)
        try:
            for event in decoder.feed(first_chunk):
                if accumulator.feed(event):
                    return protocols.ProviderResponse(
                        accumulator.finish(),
                        effective_model=observed_model(),
                        reasoning_field=getattr(accumulator, "reasoning_field", None),
                        notice_codes=tuple(
                            getattr(accumulator, "notice_codes", ())),
                    )
            while True:
                try:
                    chunk = await _next_stream_chunk(
                        iterator, cancel_check)
                except StopAsyncIteration:
                    break
                received_body = received_body or bool(chunk)
                for event in decoder.feed(chunk):
                    if accumulator.feed(event):
                        return protocols.ProviderResponse(
                            accumulator.finish(),
                            effective_model=observed_model(),
                            reasoning_field=getattr(accumulator, "reasoning_field", None),
                            notice_codes=tuple(
                                getattr(
                                    accumulator, "notice_codes", ())),
                        )
            for event in decoder.finish():
                if accumulator.feed(event):
                    return protocols.ProviderResponse(
                        accumulator.finish(),
                        effective_model=observed_model(),
                        reasoning_field=getattr(accumulator, "reasoning_field", None),
                        notice_codes=tuple(
                            getattr(accumulator, "notice_codes", ())),
                    )
        except recoveries.Cancelled:
            raise
        except protocols.ResponseApiError:
            raise
        except protocols.StreamProtocolError:
            raise
        except ValueError as e:
            raise protocols.StreamProtocolError(
                f"invalid SSE stream: {e}") from e
        except OSError as e:
            if received_body:
                raise protocols.StreamProtocolError(
                    f"HTTP response body interrupted: {e}") from e
            raise
        return protocols.ProviderResponse(
            accumulator.finish(),
            effective_model=observed_model(),
            reasoning_field=getattr(accumulator, "reasoning_field", None),
            notice_codes=tuple(
                getattr(accumulator, "notice_codes", ())),
        )


async def async_chat_stream_request(
        request_url: str, payload, request_headers: dict | None = None,
        on_text_delta=None, cancel_check=None,
        report_errors: bool = False, show_timing: bool = False,
        codex_turn_state=None,
        opencode_session_id=None, on_reasoning_delta=None,
        *, context: RequestContext,
        recovery: recoveries.TurnRecovery | None = None,
        validate_response=None, discard_deltas=False, resize_on_overflow=False) -> protocols.ProviderResponse:
    # Compaction owns an unpublished candidate, unlike ordinary model output.
    # Its validator runs INSIDE this existing prepared replay boundary: successful
    # SSE transport alone cannot establish a usable checkpoint. It may discard
    # deltas, allowing replay after ignored output without weakening ordinary
    # inference's output guard. Validation has no history/tool/save side effects;
    # the caller alone publishes its candidate after this request has returned.
    if discard_deltas and (on_text_delta is not None or on_reasoning_delta is not None):
        raise ValueError("discarded deltas cannot have output callbacks")
    # The shared user-turn policy may authorize a prepared replay only before
    # output. After output, the model/tool loop must decide continuation from
    # its valid history instead. Both sites borrow one object/counter; this loop
    # retains the original body and idempotency key, including 401 recovery.
    start = time.perf_counter()
    config = context.config
    observe = _chat_response_observer(config, request_url, context=context)
    output_started = False

    def callback(text):
        nonlocal output_started
        output_started = output_started or (bool(text) and not discard_deltas)
        if on_text_delta is not None:
            on_text_delta(text)

    def reasoning_callback(key, kind, text):
        nonlocal output_started
        output_started = output_started or (bool(text) and not discard_deltas)
        if on_reasoning_delta is not None:
            on_reasoning_delta(key, kind, text)

    cancel = cancel_check or (lambda: False)
    turn_state = _codex_turn_state_for_request(
        config, request_url, codex_turn_state)
    opencode_session_id = _opencode_session_id_for_request(
        config, request_url, opencode_session_id)
    base_headers = dict(
        request_headers if request_headers is not None
        else (config.chat_provider.headers if config else {}))
    if turn_state is not None:
        _prepare_codex_session_headers(base_headers, context)
    base_headers.setdefault("Accept", "text/event-stream")
    kind = config.chat_provider.kind if config else None
    if kind != google_subscriptions.PROTOCOL:
        idempotency_header = (LLM_IDEMPOTENCY_HEADER_ANTHROPIC if kind == protocols.ANTHROPIC_MESSAGES
                              else LLM_IDEMPOTENCY_HEADER_OPENAI)
        base_headers[idempotency_header] = uuid.uuid4().hex
    client_user_agent = _prepare_anthropic_client_headers(
        base_headers, config, context)

    transport_attempt = 0
    rejected_generation = None
    recovered = False
    while True:
        headers_to_use, lease = (
            await authentications.authorized_request_headers(
                context.credential_authority,
                config.auth_spec if config is not None else None,
                request_url,
                base_headers,
                rejected_generation,
            ))
        _prepare_opencode_session_headers(
            headers_to_use, opencode_session_id)
        _prepare_codex_turn_headers(headers_to_use, turn_state)
        transport_attempt += 1
        try:
            stream_kwargs = {
                "codex_turn_state": turn_state,
                "observe": observe,
                "config": config,
            }
            if client_user_agent is not None:
                stream_kwargs["user_agent"] = client_user_agent
            if on_reasoning_delta is not None:
                stream_kwargs["on_reasoning_delta"] = reasoning_callback
            response = await _async_chat_stream_request_once(
                request_url, payload, headers_to_use, callback, cancel, **stream_kwargs)
            if cancel():
                raise recoveries.Cancelled()
            if validate_response is not None:
                validate_response(response)
            break
        except http_client.HttpRequestCancelled:
            raise recoveries.Cancelled()
        except (ApiError, protocols.ResponseApiError, protocols.StreamProtocolError,
                protocols.ProtocolError, OSError) as exc:
            # Preserve observed model-output progress when the same exception
            # reaches the history owner. HTTP body bytes alone are not output,
            # and a formatted error string cannot communicate that distinction.
            exc.output_started = output_started
            if (isinstance(exc, StreamingApiError)
                    and exc.status == 401
                    and lease is not None
                    and lease.refreshable
                    and not recovered):
                rejected_generation = lease.generation
                recovered = True
                # Authentication recovery is independent of transport retry
                # accounting and preserves the same idempotency key.
                transport_attempt = 0
                continue
            if kind == google_subscriptions.PROTOCOL and not isinstance(exc, GoogleAIQuotaError):
                # An accepted quota POST can fail before the first delta. No
                # idempotency contract was supplied for replay from this point.
                exc.retry_forbidden = True
            if getattr(exc, "retry_forbidden", False):
                raise
            if resize_on_overflow and input_too_large(exc, config.chat_provider):
                raise
            if recovery is not None:
                failure = failure_event(exc)
                if output_started or failure is None:
                    raise
                if await recovery.retry(failure):
                    continue
                raise
            retryable_response_error = (
                isinstance(exc, GoogleAIQuotaError)
                or (isinstance(exc, protocols.ResponseApiError) and exc.retryable))
            if (output_started or transport_attempt >= HTTP_RETRY_MAX_ATTEMPTS_LLM
                    or not (
                        retryable_response_error
                        or http_client.is_transient_error(exc))):
                raise
            delay = (
                exc.retry_after
                if (retryable_response_error
                    and exc.retry_after is not None)
                else (
                    http_client.HTTP_RETRY_BASE_DELAY_S
                    * (http_client.HTTP_RETRY_BACKOFF_FACTOR
                       ** (transport_attempt - 1))))
            if (http_client.HTTP_RETRY_MAX_JITTER_S
                    and not (
                        retryable_response_error
                        and exc.retry_after is not None)):
                delay += random.uniform(0, http_client.HTTP_RETRY_MAX_JITTER_S)
            try:
                # The backoff wait itself has no duration beyond the delay:
                # waking late from scheduling is fine, and cancellation ends it.
                await wait_with_cancel(asyncio.sleep(delay), None, cancel)
            except OperationCancelled:
                raise recoveries.Cancelled()

    elapsed = time.perf_counter() - start
    if show_timing:
        logging.getLogger(__name__).debug(
            "LLM Response Time: %.3fs", elapsed)
    return response


def sampling_payload(items, tools, *, context, thinking, reasoning_effort, stream):
    """Use the same projection to sample and to compare compaction candidates."""
    provider = context.config.chat_provider
    build = provider.streaming_chat_payload if stream else provider.chat_payload
    return build(items, tools, context.config.model, prompt_cache_key=context.conversation_id,
                 reasoning_effort=reasoning_effort, thinking_mode=thinking.mode,
                 thinking_budget=thinking.budget, reasoning_retention=thinking.retention,
                 reasoning_traces=thinking.traces)


async def async_chat_completion(transcript_items: list, tools, report_errors: bool = False,
                                show_timing: bool = False,
                                on_text_delta=None, on_reasoning_delta=None,
                                cancel_check=None, codex_turn_state=None,
                                reasoning_effort=None, *, context: RequestContext,
                                thinking: TurnThinkingSettings,
                                recovery: recoveries.TurnRecovery | None = None,
                                for_summary=False) -> formats.DecodedTurn:
    """Project one sampling operation and borrow its user's recovery policy.

    Pass the same TurnRecovery to the selected request executor, never into a
    provider payload or a new per-request policy/counter. Decoded incomplete
    output returns to the tool loop, which owns canonical-history continuation.
    """
    if (reasoning_effort is not None
            and (context.config.reasoning_effort_profile is None
                 or not context.config.reasoning_effort_profile.supports(
                     reasoning_effort))):
        raise protocols.ProtocolError(
            "reasoning effort is not supported by the selected model")
    effective_model = context.config.model
    notice_codes = ()
    reasoning_source = context.config.chat_provider.reasoning_field

    if context.config.chat_provider.kind == protocols.DUMMY:
        # No-op LLM for testing: never touches the network.  The reply is a
        # canned assistant message, so the whole input/turn/render loop runs
        # deterministically. LOKI_DUMMY_STREAM_CHUNKS optionally supplies a
        # JSON array of deltas. A test can make the provider pause after its
        # first delta by setting LOKI_DUMMY_STREAM_GATE to a path that the test
        # creates after observing the corresponding terminal output. The gate
        # belongs to that controller: an elapsed watchdog cannot establish
        # startup failure. Release, request cancellation or enclosing runtime
        # owner loss ends the hold; normal non-gated dummy replies are unchanged.
        reply = os.environ.get("LOKI_DUMMY_REPLY", "ok")
        raw_chunks = os.environ.get("LOKI_DUMMY_STREAM_CHUNKS")
        if context.config.stream and on_text_delta and raw_chunks is not None:
            try:
                chunks = json.loads(raw_chunks)
            except json.JSONDecodeError as error:
                raise protocols.ProtocolError(
                    f"LOKI_DUMMY_STREAM_CHUNKS is invalid JSON: {error}"
                ) from error
            if (not isinstance(chunks, list)
                    or any(not isinstance(chunk, str) for chunk in chunks)):
                raise protocols.ProtocolError(
                    "LOKI_DUMMY_STREAM_CHUNKS must be a JSON array "
                    "of strings")
            gate = os.environ.get("LOKI_DUMMY_STREAM_GATE")
            for index, chunk in enumerate(chunks):
                # Cancellation also wins when the controller releases the file
                # and revokes the request in the same event-loop turn.
                if cancel_check and cancel_check():
                    raise recoveries.Cancelled()
                on_text_delta(chunk)
                if index == 0 and gate:
                    while not os.path.exists(gate):
                        if cancel_check and cancel_check():
                            raise recoveries.Cancelled()
                        await asyncio.sleep(0.01)
        # A test hook that makes the canned reply a tool call instead of text,
        # so a test can drive the model/tool loop through a real tool execution
        # with the DUMMY provider.  The value is a JSON object with a ``name``
        # and an optional ``arguments`` object.  It fires only while the
        # transcript contains no tool call yet, so the loop's follow-up model
        # call gets the ordinary text reply instead of the call again.
        tool_call_spec = os.environ.get("LOKI_DUMMY_TOOL_CALL")
        if tool_call_spec and not formats.response_tool_calls(transcript_items):
            try:
                spec = json.loads(tool_call_spec)
            except json.JSONDecodeError as error:
                raise protocols.ProtocolError(
                    f"LOKI_DUMMY_TOOL_CALL is invalid JSON: {error}"
                ) from error
            if (not isinstance(spec, dict)
                    or not isinstance(spec.get("name"), str)):
                raise protocols.ProtocolError(
                    "LOKI_DUMMY_TOOL_CALL must be an object with a "
                    "string 'name'")
            arguments = spec.get("arguments", {})
            if not isinstance(arguments, dict):
                raise protocols.ProtocolError(
                    "LOKI_DUMMY_TOOL_CALL 'arguments' must be an object")
            return formats.DecodedTurn(
                [formats.tool_call_item(
                    "dummy-tool-call", spec["name"], arguments)],
                {
                    "protocol": "dummy",
                    "provider_id": "dummy",
                    "model": context.config.model,
                    "response": {},
                },
            )
        return formats.DecodedTurn(
            [formats.message_item("assistant", reply)],
            {
                "protocol": "dummy",
                "provider_id": "dummy",
                "model": context.config.model,
                "response": {},
            },
        )

    opencode_session_id = _opencode_session_id_for_request(
        context.config,
        context.config.chat_provider.chat_url,
        context.conversation_id,
    )
    # The quota method and ChatGPT subscription compaction both require SSE
    # even with display streaming off. A summary is buffered for validation
    # either way; do not change the connection's ordinary sampling preference.
    provider = context.config.chat_provider
    stream = (context.config.stream or provider.kind == google_subscriptions.PROTOCOL
              or (for_summary and provider.openai_request_profile is not None))
    payload = sampling_payload(transcript_items, tools, context=context, thinking=thinking,
                               reasoning_effort=reasoning_effort, stream=stream)
    request_kwargs = {
        "context": context, "request_headers": context.config.chat_provider.headers,
        "report_errors": report_errors, "show_timing": False if stream else show_timing,
    }
    if codex_turn_state is not None:
        request_kwargs["codex_turn_state"] = codex_turn_state
    if opencode_session_id is not None:
        request_kwargs["opencode_session_id"] = opencode_session_id
    if recovery is not None:
        request_kwargs["recovery"] = recovery
    if for_summary:
        # Only the summary owner can change a rejected body. Asking the
        # ordinary retry hook first could replay it indefinitely, or latch a
        # decline for the continuing turn. Other failures keep the same policy.
        request_kwargs["resize_on_overflow"] = True
    if stream:
        request_kwargs["on_text_delta"] = on_text_delta if context.config.stream else None
        request_kwargs["cancel_check"] = cancel_check
        if for_summary:
            request_kwargs["discard_deltas"] = True
        if context.config.stream and on_reasoning_delta is not None:
            request_kwargs["on_reasoning_delta"] = on_reasoning_delta
        response = await async_chat_stream_request(
            context.config.chat_provider.chat_url,
            payload,
            **request_kwargs,
        )
        data = response.payload
        effective_model = response.effective_model or effective_model
        notice_codes = response.notice_codes
        reasoning_source = response.reasoning_field or reasoning_source
    else:
        try:
            if cancel_check is not None:
                request_kwargs["cancel_check"] = cancel_check
            response = await async_provider_request(
                "POST",
                context.config.chat_provider.chat_url,
                payload,
                **request_kwargs,
            )
            data = response.payload
            effective_model = response.effective_model or effective_model
            notice_codes = response.notice_codes
        except http_client.HttpRequestCancelled:
            raise recoveries.Cancelled()
    return decode_chat_response(data, context=context, effective_model=effective_model,
                                notice_codes=notice_codes, reasoning_source=reasoning_source)


def decode_chat_response(data, *, context: RequestContext, effective_model=None,
                         notice_codes=None, reasoning_source=None):
    """Decode ordinary sampling and V2 checkpoint output with the SAME origin.

    The dedicated checkpoint request cannot enter the tool loop merely to obtain
    provenance. Its selected native item still needs the executor's trusted
    endpoint/provider/requested-model bindings; returned envelope text cannot
    choose them. Provider.parse_chat_response separately stamps selected wire
    profile restrictions. The returned turn owns decoded data, not Session state
    or credentials, and callers decide what (if anything) becomes authoritative.
    """
    effective_model = effective_model or context.config.model
    reasoning_source = reasoning_source or context.config.chat_provider.reasoning_field
    if not isinstance(data, dict):
        raise protocols.ProtocolError(
            "chat response must be a JSON object", payload=data)
    detected = protocols.detect_protocol_from_response(data)
    if detected and detected != context.config.chat_provider.kind:
        # A configured adapter should not parse a response that clearly has
        # another protocol's shape; that usually means endpoint/config mismatch.
        raise protocols.ProtocolError(
            f"configured provider {context.config.chat_provider.kind!r} "
            f"but response looks like {detected!r}",
            payload=data,
        )
    try:
        turn = context.config.chat_provider.parse_chat_response(data)
    except formats.TranscriptFormatError as e:
        raise protocols.ProtocolError(
            f"invalid {context.config.chat_provider.kind} response: {e}",
            payload=data,
        ) from e
    provider = context.config.chat_provider
    turn.metadata["provider_id"] = provider.provider_id
    turn.metadata["provider_name"] = provider.provider_name
    turn.metadata["endpoint"] = (
        provider.chat_url)
    turn.metadata["model"] = effective_model
    turn.metadata["requested_model"] = context.config.model
    turn.metadata["protocol"] = context.config.chat_provider.kind
    if reasoning_source in ["reasoning", "reasoning_content", "reasoning_details"]:
        native = copy.deepcopy(turn.metadata.get("protocol_data") or {})
        if not isinstance(native, dict):
            native = {}
        native.setdefault("loki", {})["reasoning_field"] = reasoning_source
        turn.metadata["protocol_data"] = native
    if notice_codes:
        protocol_data = copy.deepcopy(
            turn.metadata.get("protocol_data") or {})
        if not isinstance(protocol_data, dict):
            protocol_data = {}
        protocol_data.setdefault("loki", {})["provider_notices"] = list(notice_codes)
        turn.metadata["protocol_data"] = protocol_data
    return turn
