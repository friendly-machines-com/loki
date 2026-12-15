"""models.dev-backed model/provider picker for /model.

Self-contained feature module: it owns the models.dev data model, the
"conflated" model-name grouping, and the two-level picker UI (model ->
provider). loki.py calls in; nothing here imports loki.py.

models.dev data is provider-keyed: {provider_id: {id, env, npm, name, api,
doc, models: {model_id: entry}}}. Model entries carry ``id``, ``name``, an
optional ``family``, and feature flags (reasoning, tool_call, ...).

Providers of the same real model often disagree on features and on wire
protocol, so:

  * the first menu lists conflated model identities keyed by *name*, showing
    in parentheses the *minimal* features guaranteed across that model's
    providers (the intersection over providers); and
  * the second menu lists that model's providers, showing each provider's own
    features and its protocol (inferred from the provider's ``api`` base URL
    via protocols.detect_protocol_from_url, falling back to the ``npm`` SDK).

Menus mirror the existing numbered-list look ("N. <text>", "User choice: ")
and additionally accept "filter WORDS" to narrow a large list and empty to
cancel.
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass

from . import authentications
from . import google_subscriptions
from . import http_client
from . import openai_models
from . import protocols
from . import usages
from .credentials import (
    CredentialInventory,
    CredentialStore,
    is_credential_name,
)

MODELS_DEV_URL = "https://models.dev/api.json"
MODELS_DEV_TIMEOUT_S = 30
MODELS_DEV_MAX_BYTES = 20 * 1024 * 1024
MODELS_DEV_RETRY_MAX_ATTEMPTS = 3
OPENAI_MODELS_MAX_BYTES = 20 * 1024 * 1024
OPENAI_MODELS_RETRY_MAX_ATTEMPTS = 3

# models.dev omits endpoints that its native JavaScript SDK packages know
# internally.  Keep the downloaded catalog and cache faithful to models.dev,
# then apply narrowly matched, explicitly annotated repairs in memory.
OPENAI_PLATFORM_API_BASE = "https://api.openai.com/v1"
_LOKI_API_SOURCE_KEY = "_loki_api_source"
_LOKI_API_REJECTION_KEY = "_loki_api_rejection"
_OPENAI_PLATFORM_API_SOURCE = "built-in OpenAI Platform default"
_OPENAI_SUBSCRIPTION_API_SOURCE = (
    "built-in OpenAI ChatGPT subscription endpoint")
_LOKI_CREDENTIAL_REF_KEY = "_loki_credential_ref"
_LOKI_MODELS_URL_KEY = "_loki_models_url"
_LOKI_OPENAI_REQUEST_PROFILE_KEY = "_loki_openai_request_profile"
_LOKI_REASONING_EFFORT_PROFILE_KEY = "_loki_reasoning_effort_profile"
_LOKI_SYNTHETIC_KEY = "_loki_synthetic"
_OPENAI_SUBSCRIPTION_SENTINEL = object()
_ANTHROPIC_SUBSCRIPTION_SENTINEL = object()
_GOOGLE_AI_SENTINEL = object()
OPENAI_SUBSCRIPTION_PROVIDER_ID = "openai-subscription"
ANTHROPIC_SUBSCRIPTION_PROVIDER_ID = "anthropic-subscription"

# Feature flags shown in the pickers, in a stable order. A provider may set
# each one differently for the same model; menus show the ones that are on.
FEATURE_KEYS = (
    "reasoning",
    "tool_call",
    "structured_output",
    "temperature",
    "attachment",
    "audio",
    "open_weights",
)

FEATURE_LABELS = {
    "reasoning": "reasoning",
    "tool_call": "tools",
    "structured_output": "struct",
    "temperature": "temp",
    "attachment": "attach",
    "audio": "audio",
    "open_weights": "open",
}

_index_cache = None  # (data, groups) once fetched this session
_API_TEMPLATE_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


@dataclass(frozen=True)
class ProviderAccess:
    credential_ref: authentications.CredentialRef
    api_url: str
    protocol: str
    models_url: str | None = None


@dataclass(frozen=True)
class ExplicitConnectionOption:
    """A captured LOKI_* connection offered alongside catalog providers."""

    model: str
    api_url: str
    protocol: str


@dataclass(frozen=True, init=False)
class ReasoningEffortProfile:
    """Selectable effort values for one provider/model leaf, verbatim from
    its catalog entry, and the entry's own advertised default.

    Choices are catalog data, not wire policy: strings exactly as
    advertised, order preserved, published as copies from a frozen
    record. A JSON-null catalog entry is not an effort value: where a
    provider documents null as its off control, that control belongs to
    the wire layer's mode axis and never appears here.
    """

    _values: list[str]
    default: str | None = None

    def __init__(self, values, default=None):
        if (not isinstance(values, list)
                or not values
                or any(
                    not isinstance(value, str) or not value
                    for value in values
                )):
            raise ValueError(
                "reasoning effort profile requires non-empty string values")
        if len(set(values)) != len(values):
            raise ValueError(
                "reasoning effort profile contains duplicate values")
        object.__setattr__(self, "_values", values.copy())
        object.__setattr__(self, "default", default)

    @property
    def values(self) -> list[str]:
        return self._values.copy()

    def supports(self, value) -> bool:
        return isinstance(value, str) and value in self._values

    def to_dict(self):
        return {
            "options": [
                {"value": value, "description": None}
                for value in self._values
            ],
            "default_value": self.default,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict):
            raise ValueError("reasoning effort profile must be an object")
        options = value.get("options")
        if not isinstance(options, list):
            raise ValueError(
                "reasoning effort profile options must be an array")
        values = []
        for option in options:
            if not isinstance(option, dict):
                raise ValueError(
                    "reasoning effort option must be an object")
            values.append(option.get("value"))
        default = value.get("default_value")
        if not isinstance(default, str) or not default:
            default = None
        return cls(values, default=default)


@dataclass(frozen=True, init=False)
class ReasoningCapabilities:
    """Validated import of one catalog entry's advertised control hints.

    Catalog hints say what a model advertises: a thinking toggle, effort
    choices, a numerical allowance with its bounds, the response field
    interleaved reasoning arrives in. They carry no request spellings and
    no wire authority. ``controls`` is None when the entry says nothing
    (unknown) and an empty list when it explicitly advertises no
    controls; the distinction is real and preserved. Collections are
    copies at every published boundary.
    """

    reasoning: bool | None = None
    _controls: list[str] | None = None
    budget_min: int | None = None
    budget_max: int | None = None
    interleaved_field: str | None = None

    def __init__(self, reasoning=None, controls=None, budget_min=None,
                 budget_max=None, interleaved_field=None):
        object.__setattr__(self, "reasoning", reasoning)
        if controls is not None and not isinstance(controls, list):
            raise ValueError("reasoning controls must be an array or null")
        object.__setattr__(self, "_controls",
                           controls.copy() if controls is not None else None)
        object.__setattr__(self, "budget_min", budget_min)
        object.__setattr__(self, "budget_max", budget_max)
        object.__setattr__(self, "interleaved_field", interleaved_field)
        self._validate()

    @property
    def controls(self):
        return self._controls.copy() if self._controls is not None else None

    def supports(self, control) -> bool:
        """Whether the entry affirms this control. Unknown controls
        (None) affirm nothing; only a listed control does."""
        return self._controls is not None and control in self._controls

    def _validate(self):
        if self.reasoning is not None and not isinstance(
                self.reasoning, bool):
            raise ValueError("reasoning capability must be boolean or null")
        if self._controls is not None:
            if any(control not in ["toggle", "effort", "budget_tokens"]
                   for control in self._controls):
                raise ValueError("invalid reasoning control")
            if len(set(self._controls)) != len(self._controls):
                raise ValueError("duplicate reasoning control")
            if self.reasoning is False and self._controls:
                raise ValueError(
                    "non-reasoning model cannot advertise controls")
        for name in ["budget_min", "budget_max"]:
            value = getattr(self, name)
            if value is not None and (
                    not isinstance(value, int) or isinstance(value, bool)
                    or value < 0):
                raise ValueError(f"invalid reasoning {name}")
        if (self.budget_min is not None and self.budget_max is not None
                and self.budget_min > self.budget_max):
            raise ValueError("reasoning budget bounds are reversed")
        if ((self.budget_min is not None or self.budget_max is not None)
                and not self.supports("budget_tokens")):
            raise ValueError("budget bounds require a budget control")
        if self.interleaved_field not in [
                None, "reasoning_content", "reasoning_details"]:
            raise ValueError("invalid interleaved reasoning field")

    def to_dict(self):
        return {
            "reasoning": self.reasoning,
            "controls": self.controls,
            "budget_min": self.budget_min,
            "budget_max": self.budget_max,
            "interleaved_field": self.interleaved_field,
        }

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - {
                "reasoning", "controls", "budget_min", "budget_max",
                "interleaved_field"}:
            raise ValueError("invalid reasoning capabilities object")
        return cls(
            reasoning=value.get("reasoning"),
            controls=value.get("controls"),
            budget_min=value.get("budget_min"),
            budget_max=value.get("budget_max"),
            interleaved_field=value.get("interleaved_field"))


def reasoning_capabilities(model):
    """Build the validated capability record of one catalog model entry.

    Malformed optional hints never become authority: each drops to
    unknown rather than invalidating the model. An entry with no hints
    at all yields None; an explicitly empty ``reasoning_options`` array
    yields a record advertising no controls.
    """
    if not isinstance(model, dict):
        return None
    reasoning = model.get("reasoning")
    if not isinstance(reasoning, bool):
        reasoning = None
    options = model.get("reasoning_options")
    controls = None
    budget = {}
    if isinstance(options, list) and all(
            isinstance(option, dict) for option in options):
        try:
            controls = ReasoningCapabilities(
                reasoning,
                [option.get("type") for option in options]).controls
        except ValueError:
            controls = None
        budgets = [
            option for option in options
            if option.get("type") == "budget_tokens"]
        if len(budgets) == 1 and controls is not None:
            budget = budgets[0]
    interleaved = model.get("interleaved")
    field = interleaved.get("field") if isinstance(interleaved, dict) else None
    if field not in ["reasoning_content", "reasoning_details"]:
        field = None
    for args in [
            (reasoning, controls, budget.get("min"), budget.get("max"),
             field),
            (reasoning, controls),
    ]:
        try:
            record = ReasoningCapabilities(*args)
        except ValueError:
            continue
        if record != ReasoningCapabilities():
            return record
    return None


def validate_reasoning_effort(value, field_name="reasoning effort") -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


# --------------------------------------------------------------------------
# Data loading and indexing
# --------------------------------------------------------------------------

def _read_catalog_cache(cache_path):
    with open(cache_path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_catalog_cache(cache_path, data):
    with open(cache_path, "w", encoding="utf-8") as stream:
        json.dump(data, stream)


def _validate_catalog(data):
    if not isinstance(data, dict):
        raise ValueError("models.dev catalog must be a JSON object")
    return data


def normalize_catalog(data):
    """Return a catalog with Loki's endpoint repair applied.

    models.dev leaves the endpoint out for providers whose native SDK package
    knows it internally; substituting the documented OpenAI platform base
    keeps that provider usable.  Nothing else is decided here: which endpoint
    receives which credential is confirmed by the user on selection and
    enforced against exact request URLs by the supervisor at lease time.
    Repairing a missing endpoint does not create an approval.

    This function never mutates the raw downloaded or cached catalog.
    """
    # Only Loki can bind these provider IDs to broker-owned credentials.
    # Downloaded data must not manufacture or shadow a subscription.
    reserved = {OPENAI_SUBSCRIPTION_PROVIDER_ID, ANTHROPIC_SUBSCRIPTION_PROVIDER_ID,
                google_subscriptions.PROVIDER_ID}
    normalized = data
    if reserved.intersection(data):
        normalized = {key: value for key, value in data.items() if key not in reserved}

    provider_entry = data.get("openai")
    if not isinstance(provider_entry, dict) or provider_entry.get("api"):
        return normalized

    normalized = dict(normalized)
    normalized_provider = dict(provider_entry)
    normalized_provider["api"] = OPENAI_PLATFORM_API_BASE
    # Marked so the picker can say the endpoint came from Loki's own default
    # rather than from the catalog; the user still approves it on selection.
    normalized_provider[_LOKI_API_SOURCE_KEY] = _OPENAI_PLATFORM_API_SOURCE
    normalized["openai"] = normalized_provider

    return normalized


def _codex_reasoning_effort_profile(model, request_profile):
    if not request_profile.supports_reasoning_summaries:
        return None
    levels = model.get("supported_reasoning_levels", [])
    if not isinstance(levels, list):
        raise ValueError(
            "OpenAI Codex supported_reasoning_levels must be an array")
    values = []
    for level in levels:
        if not isinstance(level, dict):
            raise ValueError(
                "OpenAI Codex reasoning level must be an object")
        values.append(validate_reasoning_effort(
            level.get("effort"), "OpenAI Codex reasoning effort"))
    return (
        ReasoningEffortProfile(
            values, default=request_profile.default_reasoning_level)
        if values else None
    )


def _modelsdev_reasoning_effort_profile(model):
    if not isinstance(model, dict):
        raise ValueError("models.dev model must be an object")
    controls = model.get("reasoning_options")
    if controls is None:
        return None
    if not isinstance(controls, list):
        raise ValueError("models.dev reasoning_options must be an array")
    effort_controls = [
        control for control in controls
        if isinstance(control, dict) and control.get("type") == "effort"
    ]
    if not effort_controls:
        return None
    if len(effort_controls) != 1:
        raise ValueError(
            "models.dev model has multiple reasoning effort entries")
    values = effort_controls[0].get("values")
    if not isinstance(values, list) or not values:
        raise ValueError(
            "models.dev reasoning effort values must be a non-empty array")
    model_default = effort_controls[0].get("default")
    chosen_default = (
        model_default
        if isinstance(model_default, str) and model_default
        else None)
    # A JSON-null entry is not an effort value; where a provider documents
    # null as its off control, that control is the wire layer's mode axis.
    values = [value for value in values if value is not None]
    return ReasoningEffortProfile(
        [
            validate_reasoning_effort(
                value, "models.dev reasoning effort value")
            for value in values
        ],
        default=chosen_default,
    )


def _openai_subscription_model_entries(
        response, *, diagnostic_writer=None):
    """Translate the authenticated Codex catalog into picker metadata."""
    if not isinstance(response, dict):
        raise ValueError("OpenAI subscription model catalog is not an object")
    models = response.get("models")
    if not isinstance(models, list):
        raise ValueError(
            "OpenAI subscription model catalog has no models array")

    result = {}
    seen_slugs = set()
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring OpenAI subscription model "
                    f"{index}: entry is not an object")
            continue
        slug = model.get("slug")
        if not isinstance(slug, str) or not slug:
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring OpenAI subscription model "
                    f"{index}: invalid slug")
            continue
        if slug in seen_slugs:
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring repeated OpenAI subscription model "
                    f"slug {slug!r}")
            continue
        seen_slugs.add(slug)

        if model.get("visibility") != "list":
            continue

        modalities = model.get("input_modalities", ["text", "image"])
        if (not isinstance(modalities, list)
                or not all(isinstance(item, str) for item in modalities)):
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring OpenAI subscription model "
                    f"{slug!r}: invalid discovery metadata")
            continue
        if "text" not in modalities:
            continue
        try:
            request_profile = (
                openai_models.CodexModelRequestProfile.from_catalog_model(
                    model))
        except openai_models.OpenAIModelProfileError as error:
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring OpenAI subscription model "
                    f"{slug!r}: {error}")
            continue
        try:
            reasoning_effort_profile = (
                _codex_reasoning_effort_profile(model, request_profile))
        except ValueError as error:
            reasoning_effort_profile = None
            if diagnostic_writer is not None:
                diagnostic_writer(
                    "Ignoring reasoning effort choices for OpenAI "
                    f"subscription model {slug!r}: {error}")

        display_name = model.get("display_name")
        if not isinstance(display_name, str) or not display_name:
            display_name = slug
        result[slug] = {
            "id": slug,
            "name": display_name,
            "reasoning": request_profile.supports_reasoning_summaries,
            "tool_call": True,
            "temperature": False,
            "attachment": "image" in modalities,
            "modalities": {"input": modalities.copy()},
            "structured_output": False,
            "open_weights": False,
            # Keep only validated request profiles and display-only capacity;
            # never propagate the full authenticated catalog/application prompts.
            "limit": {"context": (
                usages.token_count(model.get("context_window")))},
            _LOKI_OPENAI_REQUEST_PROFILE_KEY: request_profile,
            _LOKI_REASONING_EFFORT_PROFILE_KEY:
                reasoning_effort_profile,
        }
    return result


def add_openai_subscription_catalog(
        data, response, *, diagnostic_writer=None):
    """Add only models advertised for the authenticated ChatGPT account."""
    normalized = dict(data)
    normalized[OPENAI_SUBSCRIPTION_PROVIDER_ID] = {
        "id": OPENAI_SUBSCRIPTION_PROVIDER_ID,
        "name": "OpenAI ChatGPT subscription",
        "npm": "@ai-sdk/openai",
        "api": authentications.OPENAI_CHATGPT_RESPONSES_URL,
        "env": [],
        "models": _openai_subscription_model_entries(
            response, diagnostic_writer=diagnostic_writer),
        _LOKI_API_SOURCE_KEY: _OPENAI_SUBSCRIPTION_API_SOURCE,
        _LOKI_CREDENTIAL_REF_KEY: (
            authentications.CredentialRef.openai_subscription().encode()),
        _LOKI_MODELS_URL_KEY: (
            authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL),
        # This object cannot arrive through JSON. provider_access() therefore
        # accepts broker authority only for a provider constructed in memory
        # by this function.
        _LOKI_SYNTHETIC_KEY: _OPENAI_SUBSCRIPTION_SENTINEL,
    }
    return normalized


def add_anthropic_subscription_catalog(data):
    """Offer public model metadata without treating it as account entitlements."""
    provider = data.get("anthropic")
    entries = provider.get("models") if isinstance(provider, dict) else None
    if not isinstance(entries, dict):
        return data
    # API-key prices do not describe subscription billing, and API-key
    # endpoint overrides cannot grant new OAuth destinations.
    leaves = {
        model_id: {key: value for key, value in entry.items() if key not in {"cost", "provider"}}
        for model_id, entry in entries.items() if isinstance(entry, dict)
    }
    if not leaves:
        return data
    normalized = dict(data)
    normalized[ANTHROPIC_SUBSCRIPTION_PROVIDER_ID] = {
        "id": ANTHROPIC_SUBSCRIPTION_PROVIDER_ID,
        "name": "Anthropic subscription",
        "npm": "@ai-sdk/anthropic",
        # Must be the exact URL the credential is allowed to use; the
        # selection path rejects any destination outside its allowlist.
        "api": authentications.ANTHROPIC_BETA_MESSAGES_URL,
        "env": [],
        "models": leaves,
        _LOKI_CREDENTIAL_REF_KEY: authentications.CredentialRef.anthropic_subscription().encode(),
        # A JSON catalog cannot create the in-process marker for broker access.
        _LOKI_SYNTHETIC_KEY: _ANTHROPIC_SUBSCRIPTION_SENTINEL,
    }
    return normalized


def _add_google_ai_catalog(data):
    # Google Ultra has no quota model-list request in the reference contract.
    # Only Loki's configured plan models enter the existing picker; the
    # downloaded catalog cannot nominate a model that spends this quota.
    provider_id = google_subscriptions.PROVIDER_ID
    return {**data, provider_id: {
        "id": provider_id, "name": google_subscriptions.PROVIDER_NAME,
        "api": google_subscriptions.QUOTA_URL, "env": [],
        "models": {model: {"id": model, "name": name, "tool_call": True}
                   for model, name in google_subscriptions.MODEL_NAMES.items()},
        _LOKI_CREDENTIAL_REF_KEY: authentications.CredentialRef.google_ai_ultra().encode(),
        _LOKI_SYNTHETIC_KEY: _GOOGLE_AI_SENTINEL,
    }}


def openai_request_profile(provider_entry, model_entry):
    """Return a trusted request profile from Loki's synthetic catalog.

    Downloaded models.dev JSON is untrusted configuration and must not be
    able to configure the private OpenAI request contract. The unforgeable
    in-process sentinel proves both objects came through authenticated
    ChatGPT discovery before this request profile is honored.
    """
    if provider_entry.get(_LOKI_SYNTHETIC_KEY) is not (
            _OPENAI_SUBSCRIPTION_SENTINEL):
        return None
    profile = model_entry.get(_LOKI_OPENAI_REQUEST_PROFILE_KEY)
    return (
        profile
        if isinstance(profile, openai_models.CodexModelRequestProfile)
        else None
    )


def context_capacity(provider_entry, model_entry):
    """The selected leaf's advertised window, not output/compaction budgets."""
    limits = model_entry.get("limit")
    if not isinstance(limits, dict):
        return None
    source = (
        "openai-subscription"
        if provider_entry.get(_LOKI_SYNTHETIC_KEY) is (
            _OPENAI_SUBSCRIPTION_SENTINEL) else "models.dev")
    return usages.catalog_capacity(limits.get("context"), source)


def reasoning_effort_profile(
        provider_id, provider_entry, model_entry):
    """Return validated effort choices for one usable provider/model leaf.

    The catalog entry owns the choices; the connection's protocol merely
    needs an effort spelling (any compatible endpoint speaks its
    protocol's standard fields, so an unknown provider is not excluded).
    """
    protocol = provider_protocol(effective_provider(provider_entry, model_entry))
    if not protocols.reasoning_effort_supported(provider_id, protocol):
        return None
    if provider_entry.get(_LOKI_SYNTHETIC_KEY) is (
            _OPENAI_SUBSCRIPTION_SENTINEL):
        # The authenticated catalog is this request contract; its stored
        # profile was validated when the entry was built.
        profile = model_entry.get(_LOKI_REASONING_EFFORT_PROFILE_KEY)
        return (
            profile
            if isinstance(profile, ReasoningEffortProfile)
            else None
        )
    if model_entry.get("reasoning") is False:
        # The entry affirms this model does not reason; effort choices
        # for it cannot authorize a request.
        return None
    try:
        return _modelsdev_reasoning_effort_profile(model_entry)
    except ValueError:
        # Malformed optional metadata must not make an otherwise usable model
        # disappear. It merely cannot authorize an effort selector/request.
        return None


def reconcile_openai_subscription_profile(
        model, saved_profile, catalog):
    """Use fresh exact-slug data, or a saved profile only while offline.

    A present synthetic provider means authenticated discovery succeeded, even
    when its model mapping is empty. In that case absence of ``model`` is an
    authoritative removal and must not silently fall back to stale saved data.
    """
    provider = catalog.get(OPENAI_SUBSCRIPTION_PROVIDER_ID)
    if provider is None:
        if saved_profile is None:
            raise ValueError(
                "OpenAI subscription request profile is unavailable")
        return saved_profile
    model_entry = (provider.get("models") or {}).get(model)
    if model_entry is None:
        raise ValueError(
            f"OpenAI subscription model {model!r} is not present in the "
            "authenticated catalog")
    profile = openai_request_profile(provider, model_entry)
    if profile is None:
        raise ValueError(
            f"OpenAI subscription model {model!r} has no trusted request "
            "profile")
    return profile


def reconcile_openai_subscription_reasoning_effort_profile(
        model, saved_profile, catalog):
    """Refresh exact-slug effort choices, or retain saved choices offline."""
    provider = catalog.get(OPENAI_SUBSCRIPTION_PROVIDER_ID)
    if provider is None:
        return saved_profile
    model_entry = (provider.get("models") or {}).get(model)
    if model_entry is None:
        raise ValueError(
            f"OpenAI subscription model {model!r} is not present in the "
            "authenticated catalog")
    return reasoning_effort_profile(
        OPENAI_SUBSCRIPTION_PROVIDER_ID,
        provider,
        model_entry,
    )


async def fetch_models_dev(cache_path=None, url=MODELS_DEV_URL):
    """Fetch and parse models.dev/api.json through Loki's HTTP transport."""
    if cache_path:
        try:
            return _validate_catalog(_read_catalog_cache(cache_path))
        except OSError:
            pass
    response = await http_client.async_http_request(
        "GET",
        url,
        headers_in={
            "Accept": "application/json",
        },
        timeout=MODELS_DEV_TIMEOUT_S,
        response_timeout=MODELS_DEV_TIMEOUT_S,
        max_bytes=MODELS_DEV_MAX_BYTES,
        retry_max_attempts=MODELS_DEV_RETRY_MAX_ATTEMPTS,
    )
    if response.status >= 400:
        raise OSError(
            f"models.dev returned HTTP {response.status} {response.reason}")
    if response.truncated:
        raise OSError(
            f"models.dev catalog exceeds {MODELS_DEV_MAX_BYTES} bytes")
    data = _validate_catalog(json.loads(
        response.body.decode("utf-8-sig")))
    if cache_path:
        _write_catalog_cache(cache_path, data)
    return data


async def fetch_openai_subscription_models(
        credential_authority, *, request=None):
    """Fetch the account-specific model catalog through a brokered lease."""
    credential = authentications.CredentialRef.openai_subscription()
    if credential not in credential_authority.available():
        raise authentications.CredentialUnavailable(
            "OpenAI subscription credential is unavailable")
    request_function = request or http_client.async_http_request
    auth_spec = authentications.AuthSpec(
        credential, "openai-subscription",
        authorized_urls=authentications.OPENAI_CHATGPT_CODEX_URLS)
    request_url = authentications.OPENAI_CHATGPT_MODELS_REQUEST_URL
    authentications.validate_authorization_target(auth_spec, request_url)

    rejected_generation = None
    recovered = False
    while True:
        headers, lease = await authentications.authorized_request_headers(
            credential_authority,
            auth_spec,
            request_url,
            {"Accept": "application/json"},
            rejected_generation,
        )
        if lease is None:
            raise authentications.CredentialUnavailable(
                "OpenAI subscription credential produced no lease")
        response = await request_function(
            "GET",
            request_url,
            headers_in=headers,
            # Bounded discovery with the ordinary retrieval budget: the
            # former five-second allowance was aggressive for a catalog the
            # provider may assemble on demand, and its failure only means
            # the fallback picker loses one source.
            timeout=http_client.HTTP_DEFAULT_TIMEOUT_S,
            response_timeout=http_client.HTTP_DEFAULT_TIMEOUT_S,
            max_bytes=OPENAI_MODELS_MAX_BYTES,
            retry_max_attempts=OPENAI_MODELS_RETRY_MAX_ATTEMPTS,
        )
        if (response.status == 401
                and lease.refreshable
                and not recovered):
            # Match inference recovery: a rejected generation refreshes once;
            # concurrent callers then observe the already-advanced generation.
            rejected_generation = lease.generation
            recovered = True
            continue
        break

    if response.status >= 400:
        raise OSError(
            f"OpenAI subscription model catalog returned HTTP "
            f"{response.status} {response.reason}")
    if response.truncated:
        raise OSError(
            "OpenAI subscription model catalog exceeds its size limit")
    try:
        data = json.loads(response.body.decode("utf-8-sig"))
        _openai_subscription_model_entries(data)
    except (UnicodeDecodeError, ValueError) as error:
        raise OSError(
            f"OpenAI subscription model catalog is invalid: {error}"
        ) from error
    return data


def effective_provider(provider_entry, model_entry):
    """Resolve a model's transport overrides without changing catalog data.

    Credentials and Loki's authenticated subscription metadata remain owned by
    the provider. Catalog model overrides cannot supply either, or request
    headers. Only the transport-selection fields are projected here.
    """
    override = model_entry.get("provider")
    if override is None or provider_is_synthetic(provider_entry):
        return provider_entry
    resolved = dict(provider_entry)
    if not isinstance(override, dict):
        resolved[_LOKI_API_REJECTION_KEY] = "invalid model provider override"
        return resolved
    for key in ["npm", "api", "shape"]:
        if key not in override:
            continue
        value = override[key]
        if not isinstance(value, str) or not value.strip():
            resolved[_LOKI_API_REJECTION_KEY] = f"invalid model provider {key}"
            return resolved
        resolved[key] = value
    if "shape" in override and override["shape"] not in [
            "responses", "completions"]:
        resolved[_LOKI_API_REJECTION_KEY] = "invalid model provider shape"
    return resolved


def build_groups(data):
    """Group (provider_id, effective_provider, model_entry) by model name.

    Name is the "conflated" key: it is the human label providers share, where
    per-provider model *ids* diverge (zai-org/GLM-5.2 vs glm-5.2 vs glm-5-2)
    and the ``family`` key is missing/inconsistent across providers.
    """
    groups = defaultdict(list)
    for pid, prov in (data or {}).items():
        for mid, m in (prov.get("models") or {}).items():
            if not isinstance(m, dict):
                continue
            key = m.get("name") or mid
            groups[key].append((pid, effective_provider(prov, m), m))
    return dict(groups)


async def ensure_index(
        cache_path=None, *, credential_authority=None,
        diagnostic_writer=None):
    """Return all usable catalog sources without conflating their models.

    models.dev is cached because it is public and account-independent. The
    ChatGPT catalog is fetched from its authenticated endpoint for the current
    account. A failure in one source does not discard a successful independent
    source.
    """
    global _index_cache
    models_dev_error = None
    if _index_cache is None:
        try:
            data = normalize_catalog(
                await fetch_models_dev(cache_path=cache_path))
        except Exception as error:
            models_dev_error = error
            data = {}
        else:
            _index_cache = (data, build_groups(data))
    else:
        data, _groups = _index_cache

    credential = authentications.CredentialRef.openai_subscription()
    has_subscription = (
        credential_authority is not None
        and credential in credential_authority.available()
    )
    subscription_error = None
    if has_subscription:
        try:
            response = await fetch_openai_subscription_models(
                credential_authority)
            data = add_openai_subscription_catalog(
                data,
                response,
                diagnostic_writer=diagnostic_writer,
            )
        except Exception as error:
            subscription_error = error

    anthropic_credential = authentications.CredentialRef.anthropic_subscription()
    if (credential_authority is not None
            and anthropic_credential in credential_authority.available()):
        # No discovery URL is authorized for this grant. Use public metadata
        # without sending the credential to the catalog or caching it there.
        data = add_anthropic_subscription_catalog(data)

    google_credential = authentications.CredentialRef.google_ai_ultra()
    has_google = bool(google_subscriptions.MODEL_NAMES and credential_authority is not None
                      and google_credential in credential_authority.available())
    if has_google:
        data = _add_google_ai_catalog(data)

    if models_dev_error is not None and not (
            has_google or (has_subscription and subscription_error is None)):
        if subscription_error is not None and diagnostic_writer is not None:
            diagnostic_writer(
                f"OpenAI subscription model discovery failed: "
                f"{subscription_error}")
        raise models_dev_error

    if diagnostic_writer is not None:
        if models_dev_error is not None:
            diagnostic_writer(
                f"models.dev discovery failed: {models_dev_error}")
        if subscription_error is not None:
            diagnostic_writer(
                f"OpenAI subscription model discovery failed: "
                f"{subscription_error}")
    return data, build_groups(data)


# --------------------------------------------------------------------------
# Feature helpers
# --------------------------------------------------------------------------

def parse_input_modalities(values):
    """Only short modality names cross into saved and delegated connections."""
    if (not isinstance(values, (list, frozenset)) or len(values) > 32
            or not all(isinstance(item, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", item)
                       for item in values)):
        raise ValueError("expected a list of input modality names")
    return frozenset(values)


def input_modalities(model_entry):
    # The generic attachment flag can mean PDF or images alone. Do not infer
    # sound support from it, from a model name or from another provider's leaf.
    modalities = model_entry.get("modalities")
    if isinstance(modalities, dict):
        try:
            return parse_input_modalities(modalities.get("input"))
        except ValueError:
            pass
    return frozenset()


def feature_bits(model_entry):
    return ["audio" in input_modalities(model_entry) if k == "audio"
            else bool(model_entry.get(k)) for k in FEATURE_KEYS]


def feature_names(bits):
    labels = [FEATURE_LABELS[k] for k in FEATURE_KEYS]
    return ", ".join(label for label, on in zip(labels, bits) if on)


def minimal_feature_bits(members):
    """Intersection of features over a model's providers (AND)."""
    bits = feature_bits(members[0][2])
    for _, _, m in members[1:]:
        bits = list(a and b for a, b in zip(bits, feature_bits(m)))
    return bits


def union_feature_bits(members):
    """Union of features over a model's providers (OR)."""
    bits = feature_bits(members[0][2])
    for _, _, m in members[1:]:
        bits = list(a or b for a, b in zip(bits, feature_bits(m)))
    return bits


# --------------------------------------------------------------------------
# Cost helpers (USD per 1M tokens, from each model entry's "cost" object)
# --------------------------------------------------------------------------

def cost_pair(model_entry):
    """(input, output) USD per 1M tokens, or None if the entry has no cost."""
    c = model_entry.get("cost")
    if not isinstance(c, dict):
        return None
    i, o = c.get("input"), c.get("output")
    if i is None and o is None:
        return None
    return (i if isinstance(i, (int, float)) else 0,
            o if isinstance(o, (int, float)) else 0)


def _fmt_usd(value):
    # Compact dollar rendering: $0.6, $1.4, $30, $0.00015.
    return f"${value:g}"


def cost_range_text(members):
    """'cost: in $minIn-$maxIn per 1M tokens, out $minOut-$maxOut per 1M
    tokens' over providers, or ''. Units are USD per 1M tokens (models.dev
    convention); the unit is repeated on each figure.
    """
    pairs = [p for p in (cost_pair(m) for _, _, m in members) if p]
    if not pairs:
        return ""
    ins = [p[0] for p in pairs]
    outs = [p[1] for p in pairs]
    return (f" cost: in {_fmt_usd(min(ins))}-{_fmt_usd(max(ins))} per 1M tokens, "
            f"out {_fmt_usd(min(outs))}-{_fmt_usd(max(outs))} per 1M tokens")


def cost_text(model_entry):
    """'cost: in $in per 1M tokens, out $out per 1M tokens' for one provider,
    or ''."""
    pair = cost_pair(model_entry)
    if pair is None:
        return ""
    return (f" cost: in {_fmt_usd(pair[0])} per 1M tokens, "
            f"out {_fmt_usd(pair[1])} per 1M tokens")


def protocol_label(provider_entry):
    """Short wire-protocol-ish label for a provider entry."""
    detected = provider_protocol(provider_entry)
    if detected:
        return detected.replace("_", "-")
    return (provider_entry.get("npm") or "no-api")


def provider_protocol(provider_entry):
    """Implemented wire protocol for an effective catalog provider, or None."""
    if provider_entry.get(_LOKI_API_REJECTION_KEY):
        return None
    shape = provider_entry.get("shape")
    if shape is not None:
        return {
            "responses": protocols.OPENAI_RESPONSES,
            "completions": protocols.OPENAI_CHAT,
        }.get(shape)
    api = provider_entry.get("api") or ""
    detected = protocols.detect_protocol_from_url(api)
    if detected == google_subscriptions.PROTOCOL and provider_entry.get(_LOKI_SYNTHETIC_KEY) is not _GOOGLE_AI_SENTINEL:
        return None
    if detected in protocols.SUPPORTED_PROTOCOLS:
        return detected
    detected = protocols.detect_protocol_from_npm(provider_entry.get("npm"))
    if detected in protocols.SUPPORTED_PROTOCOLS:
        return detected
    if api.rstrip("/").endswith("/v1"):
        return protocols.OPENAI_CHAT
    return None


def provider_supported(provider_entry):
    """True if Loki can actually use this provider.

    An effective provider needs a concrete API URL and one of:
      1. An explicit model ``shape`` selects Responses or Chat Completions.
      2. Its ``api`` URL names one of the supported wire protocols via its
         endpoint path (.../chat/completions, .../messages, .../responses).
      3. Its ``npm`` package is one of the three that names a protocol
         directly (@ai-sdk/openai-compatible -> chat, @ai-sdk/anthropic ->
         messages, @ai-sdk/openai -> responses).
      4. Its ``api`` URL follows the OpenAI-compatible bare ``/v1`` base
         convention, which reinstall_provider treats as openai_chat.

    Providers with no API URL or usable protocol signal are dropped.
    """
    if provider_entry.get(_LOKI_API_REJECTION_KEY):
        return False
    return bool(provider_entry.get("api")) and provider_protocol(provider_entry) is not None


def provider_display_name(provider_id, provider_entry):
    """Provider name including the provenance of Loki-supplied defaults."""
    name = provider_entry.get("name") or provider_id
    if provider_entry.get(_LOKI_API_SOURCE_KEY) == (
            _OPENAI_PLATFORM_API_SOURCE):
        return f"{name} Platform API [endpoint supplied by Loki]"
    if provider_is_synthetic(provider_entry):
        return f"{name} [endpoint supplied by Loki]"
    return name


def provider_description(provider_entry):
    """ACP/provider description with any endpoint repair made explicit."""
    description = provider_entry.get("api") or ""
    if provider_entry.get(_LOKI_API_SOURCE_KEY) == (
            _OPENAI_PLATFORM_API_SOURCE):
        return (
            f"{description}; endpoint supplied by Loki because models.dev "
            "omits the native SDK default")
    if provider_entry.get(_LOKI_API_SOURCE_KEY) == (
            _OPENAI_SUBSCRIPTION_API_SOURCE):
        return (
            f"{description}; ChatGPT subscription provider synthesized "
            "by Loki from the canonical OpenAI catalog entry")
    if provider_entry.get(_LOKI_SYNTHETIC_KEY) is _ANTHROPIC_SUBSCRIPTION_SENTINEL:
        return (f"{description}; model metadata from models.dev; "
                "availability depends on the grant")
    return description


def provider_access(
        provider_entry,
        credentials: CredentialStore | CredentialInventory):
    """Resolve a catalog provider against the captured startup environment.

    Returns the credential name, expanded API URL, and implemented protocol.
    Credential candidates preserve models.dev declaration order. API-template
    variables may use any startup variable, not only credential-shaped ones.
    """
    if not provider_supported(provider_entry):
        return None
    encoded_ref = provider_entry.get(_LOKI_CREDENTIAL_REF_KEY)
    if encoded_ref is not None:
        if not provider_is_synthetic(provider_entry):
            return None
        try:
            credential_ref = authentications.CredentialRef.decode(
                encoded_ref)
        except ValueError:
            return None
        if not credentials.has_ref(credential_ref):
            return None
    else:
        credential_names = [
            name for name in (provider_entry.get("env") or [])
            if is_credential_name(name)
        ]
        credential_env = credentials.first_available_name(
            credential_names)
        if not credential_env:
            return None
        credential_ref = authentications.CredentialRef.environment(
            credential_env)

    api_template = provider_entry.get("api")
    template_names = _API_TEMPLATE_VAR_RE.findall(api_template)
    # Persisted and displayed endpoint URLs are non-secret configuration.
    # Never expand a credential itself into a URL.
    if any(is_credential_name(name) for name in template_names):
        return None
    missing = [
        name for name in template_names if not credentials.has(name)]
    if missing:
        return None
    api_url = _API_TEMPLATE_VAR_RE.sub(
        lambda match: credentials.get(match.group(1)), api_template)
    return ProviderAccess(
        credential_ref=credential_ref,
        api_url=api_url,
        protocol=provider_protocol(provider_entry),
        models_url=(
            provider_entry.get(_LOKI_MODELS_URL_KEY)
            if provider_entry.get(_LOKI_SYNTHETIC_KEY) is (
                _OPENAI_SUBSCRIPTION_SENTINEL)
            else None),
    )


def is_deprecated(model_entry):
    return model_entry.get("status") == "deprecated"


def filter_supported_groups(
        groups,
        credentials: CredentialStore | CredentialInventory | None = None):
    """Drop unusable provider members and then empty model groups.

    With a credential store, usable also means that a declared credential and
    every API-template variable are present. The optional protocol-only mode is
    useful to callers that are inspecting catalog support independently of one
    process environment.
    """
    out = {}
    for name, members in groups.items():
        kept = [m for m in members
                if provider_supported(m[1])
                and (credentials is None
                     or provider_access(m[1], credentials) is not None)]
        if kept:
            out[name] = kept
    return out


# --------------------------------------------------------------------------
# Picker UI
# --------------------------------------------------------------------------

def _row_matches(row, query):
    """Match a menu row against "filter WORDS" (words in any order).

    A row is (value, display) or (value, display, search_blob); the search
    blob, when present, extends what the filter can match beyond the visible
    line.
    """
    if len(row) >= 3:
        blob = row[2]
    else:
        blob = row[1]
    words = query.lower().split()
    blob = blob.lower()
    return all(w in blob for w in words)


async def _numbered_menu_async(
        rows, prompt, input_fn, *, text_writer, header=None, initial_text=""):
    """Numbered menu over rows=[(value, display_text)] (optionally a third
    search_text element for filtering beyond the visible line).

    Bare int selects that row; "filter WORDS" narrows (words in any order);
    empty cancels (returns None). Mirrors the session-picker gestures.
    initial_text prefills only the first prompt; subsequent choices start empty.
    """
    query = ""
    while True:
        shown = [r for r in rows if _row_matches(r, query)] if query else list(rows)
        if header:
            print()
            print(header)
        for i, row in enumerate(shown, 1):
            print(f"{i}. ", end="")
            text_writer(row[1])
            print()
        choice = (await input_fn(prompt, initial_text=initial_text) or "").strip()
        initial_text = ""
        if choice == "filter" or choice.startswith("filter "):
            query = choice[len("filter"):].strip()
            continue
        try:
            n = int(choice)
        except ValueError:
            n = None
        if n is not None:
            if 1 <= n <= len(shown):
                return shown[n - 1][0]
            continue
        if not choice:
            return None
        continue


def _provider_list(members):
    """All provider ids for a grouped model, in catalog order."""
    return ", ".join(
        "explicit LOKI_*" if isinstance(member, ExplicitConnectionOption)
        else member[0]
        for member in members)


def _catalog_members(members):
    return [
        member for member in members
        if not isinstance(member, ExplicitConnectionOption)]


def _add_explicit_connection(groups, explicit_connection):
    if explicit_connection is None:
        return {name: list(members) for name, members in groups.items()}

    result = {name: list(members) for name, members in groups.items()}
    matching_name = next(
        (name for name in result
         if name.casefold() == explicit_connection.model.casefold()),
        None,
    )
    if matching_name is None:
        matching_name = next(
            (name for name, members in result.items()
             if any(
                 (model_entry.get("id") or "") == explicit_connection.model
                 for _, _, model_entry in members)),
            explicit_connection.model,
        )
    result.setdefault(matching_name, []).append(explicit_connection)
    return result


def _model_rows(groups):
    rows = []
    for name, members in groups.items():
        catalog_members = _catalog_members(members)
        explicit_members = [
            member for member in members
            if isinstance(member, ExplicitConnectionOption)]
        has_explicit = bool(explicit_members)
        status = " (deprecated)" if (
            catalog_members
            and not has_explicit
            and all(is_deprecated(model)
                    for _, _, model in catalog_members)) else ""
        feat = (
            feature_names(minimal_feature_bits(catalog_members))
            if catalog_members else "")
        more = " [and more]" if (
            catalog_members
            and union_feature_bits(catalog_members)
            != minimal_feature_bits(catalog_members)) else ""
        cost = cost_range_text(catalog_members)
        count = len(members)
        label = f"{name}{status} ({feat}){more}{cost} [{count} providers: {_provider_list(members)}]" if feat \
            else f"{name}{status}{more}{cost} [{count} providers: {_provider_list(members)}]"
        # Search blob also includes provider display names, which do not
        # necessarily appear in the visible list of provider ids.
        search = " ".join(
            [name]
            + [pid for pid, _, _ in catalog_members]
            + [
                provider_display_name(pid, provider)
                for pid, provider, _ in catalog_members
            ]
            + [m.get("status") or "" for _, _, m in catalog_members]
            + [
                value
                for explicit in explicit_members
                for value in [
                    "explicit LOKI connection",
                    explicit.api_url,
                    explicit.protocol,
                ]
            ])
        rows.append((members, label, search))
    rows.sort(key=lambda r: r[1].lower())
    return rows


def _provider_rows(members):
    rows = []
    for member in members:
        if isinstance(member, ExplicitConnectionOption):
            label = (
                f"Explicit LOKI_* connection id={member.model} "
                f"[{member.protocol.replace('_', '-')}] "
                f"api={member.api_url}")
            rows.append((member, label))
            continue
        pid, prov, m = member
        parts = [provider_display_name(pid, prov)]
        model_id = m.get("id")
        if model_id:
            parts.append(f"id={model_id}")
        if is_deprecated(m):
            parts.append("(deprecated)")
        feat = feature_names(feature_bits(m))
        if feat:
            parts.append(f"({feat})")
        parts.append(f"[{protocol_label(prov)}]")
        if prov.get("api"):
            parts.append(f"api={prov['api']}")
        cost = cost_text(m).strip()
        if cost:
            parts.append(cost)
        rows.append(((pid, prov, m), " ".join(parts)))
    rows.sort(key=lambda r: r[1].lower())
    return rows


async def run_flat_model_picker_async(
        input_fn, model_ids,
        explicit_connection: ExplicitConnectionOption | None = None,
        *,
        text_writer):
    """Single-level menu over a flat list of model ids (outage fallback).

    Used when models.dev is unreachable: loki.py fetches the current
    provider's own /models list via the existing load_models_async() and feeds
    it here, so /model keeps the same menu UI and gestures instead of falling
    back to a different, older menu. Returns the chosen model id, or None.
    """
    ids = [m for m in (model_ids or []) if m]
    if not ids and explicit_connection is None:
        print()
        print("Usable models:")
        print("No models available from the current provider.")
        return None
    current_suffix = (
        " [current provider]" if explicit_connection is not None else "")
    rows = [(m, m + current_suffix) for m in ids]
    if explicit_connection is not None:
        rows.append((
            explicit_connection,
            f"{explicit_connection.model} "
            f"[Explicit LOKI_* connection; "
            f"{explicit_connection.protocol.replace('_', '-')}; "
            f"api={explicit_connection.api_url}]",
        ))
    rows.sort(key=lambda r: r[1].lower())
    return await _numbered_menu_async(
        rows,
        'Model choice (number selects, "filter WORDS" narrows, empty cancels): ',
        input_fn,
        text_writer=text_writer,
        header="Usable models:",
        initial_text="filter ")


def flattened_config_option_choices(
        credentials, explicit_connection=None, groups=None):
    """Return ``(ACP option, selectable leaf)`` pairs.

    ``groups`` lets asynchronous front-ends supply catalog discovery after
    loading it through ``ensure_index``. Passing ``None`` is deliberately
    offline-only: synchronous option formatting must never perform network
    I/O. An explicit LOKI_* connection therefore remains available without
    depending on the catalog service.
    """
    if groups is None:
        groups = {}
    groups = _add_explicit_connection(
        filter_supported_groups(groups, credentials),
        explicit_connection,
    )
    choices = []
    for row in _model_rows(groups):
        for member in row[0]:
            if isinstance(member, ExplicitConnectionOption):
                choices.append(({
                    "value": "loki-explicit",
                    "name": f"{member.model} [LOKI_* connection]",
                    "description": (
                        f"explicit LOKI_* env connection; "
                        f"{member.protocol}; api={member.api_url}"),
                }, member))
                continue
            provider_id, provider_entry, model_entry = member
            model_id = model_entry.get("id") or model_entry.get("name")
            label = provider_display_name(provider_id, provider_entry)
            description = provider_description(provider_entry)
            if "audio" in input_modalities(model_entry):
                description += "; audio input"
            choices.append(({
                "value": f"{provider_id}/{model_id}",
                "name": f"{model_id} ({label})",
                "description": description,
            }, member))
    return choices


def provider_is_synthetic(provider_entry) -> bool:
    """Whether this provider entry was built in-process, not downloaded.

    A synthetic entry's endpoint is an exact Loki-owned constant, not a
    URL the model catalog can choose. Use identity rather than set membership
    because downloaded JSON can put an unhashable value in this field.
    """
    marker = provider_entry.get(_LOKI_SYNTHETIC_KEY)
    return any(marker is trusted for trusted in [
        _OPENAI_SUBSCRIPTION_SENTINEL, _ANTHROPIC_SUBSCRIPTION_SENTINEL, _GOOGLE_AI_SENTINEL,
    ])


async def _confirm_catalog_endpoint(
        input_fn, text_writer, credentials, provider_id, provider_entry,
        model_entry, credential_authority):
    """Confirm the effective connection's concrete request destinations."""
    if provider_is_synthetic(provider_entry):
        return True  # The broker still enforces the canonical subscription URLs.
    if provider_access(effective_provider(provider_entry, model_entry), credentials) is None:
        return True  # The pure constructor rejects unusable selections.
    from . import connections
    config = connections.config_from_modelsdev_selection(
        provider_id, provider_entry, model_entry, credentials)
    reference = config.auth_spec.credential
    destinations = config.credential_destinations()
    if credential_authority is None:
        raise authentications.CredentialUnavailable("no credential authority is installed")
    missing = await credential_authority.unapproved_destinations(reference, destinations)
    if not missing:
        return True
    print()
    print("Send this credential to these request destinations?")
    print("  credential: ", end="")
    text_writer(reference.encode())
    print()
    for destination in destinations:
        print("  endpoint: ", end="")
        text_writer(destination)
        print()
    answer = (await input_fn("Approve these destinations? [y/N] ") or "")
    if answer.strip().lower() not in ["y", "yes"]:
        return False
    await credential_authority.approve_destinations(reference, destinations)
    return True


async def run_model_picker_async(
        input_fn,
        credentials: CredentialStore | CredentialInventory,
        cache_path=None,
        explicit_connection: ExplicitConnectionOption | None = None,
        credential_authority=None,
        diagnostic_writer=None,
        *,
        text_writer):
    """Two-level picker: conflated model -> provider.

    Returns (provider_id, provider_entry, model_entry) for the chosen
    catalog provider, an ExplicitConnectionOption for the captured LOKI_*
    connection, or None if the user cancelled (at either menu). If models.dev
    cannot be fetched, the network exception from fetch_models_dev propagates
    naturally; the caller catches it and uses the outage picker.
    """
    _, groups = await ensure_index(
        cache_path=cache_path,
        credential_authority=credential_authority,
        diagnostic_writer=diagnostic_writer,
    )
    # Keep only models served by at least one provider whose wire protocol
    # Loki can speak, so the menu is not flooded with the long tail.
    groups = _add_explicit_connection(
        filter_supported_groups(groups, credentials),
        explicit_connection,
    )

    model_rows = _model_rows(groups)
    if not model_rows:
        print()
        print("Usable models:")
        print("No models available for configured provider credentials.")
        return None
    members = await _numbered_menu_async(
        model_rows,
        'Model choice (number selects, "filter WORDS" narrows, empty cancels): ',
        input_fn,
        text_writer=text_writer,
        header="Usable models:",
        initial_text="filter ")
    if members is None:
        return None

    provider_rows = _provider_rows(members)
    picked = await _numbered_menu_async(
        provider_rows,
        'Provider choice (number selects, "filter WORDS" narrows, empty cancels): ',
        input_fn,
        text_writer=text_writer,
        header="Usable providers:")
    if picked is None:
        return None
    if not isinstance(picked, ExplicitConnectionOption):
        # An explicit LOKI_* connection is the user's own configuration, not a
        # downloaded catalog entry, so it is not subject to endpoint approval.
        provider_id, provider_entry, model_entry = picked
        if not await _confirm_catalog_endpoint(
                input_fn, text_writer, credentials, provider_id,
                provider_entry, model_entry, credential_authority):
            return None
    return picked
