#!/usr/bin/env python3

# TODO: chat (and file) history rewinding
# TODO: Provide command to set effort level
# TODO: /goal
# TODO: paste support ? maybe not; automatic; weird 4096 Byte length limit ?  It's especially good so pasting something doesnt send 237 requests in a row
# TODO: mouse support; but what for?
# TODO: input with readline support (just print the text you have so far--up to the cursor)
# TODO: maybe sixel bitmap support; but what for?
# TODO: background tasks and job control, maybe
# TODO: make this an actual shell; pipeable and so on like always; history search etc

import sys
import os
import asyncio
import collections
import copy
import hashlib
import json
import time
import urllib.parse
import socket
import stat
from dataclasses import replace
from functools import partial

from . import connections, selections
from . import command_deliveries, compactions
from . import diagnostics
from . import google_subscriptions
from . import model_requests
from . import recoveries
from . import files
from . import jobs
from . import host_process, private_files, runtime_isolation
from . import web_tools
from . import tool_contracts
from . import formats
from . import models as modelsdev
from . import paths
from . import prompts
from . import protocols
from . import process_outputs
from . import authentications
from . import savefiles
from . import skills
from . import tool_runtime
from .arguments import abstract_unix_launch_args
from .connections import ConnectionDescriptor
from .credentials import (
    CredentialInventory,
    CredentialStore,
    is_credential_name,
)
from .sessions import (
    Session,
    conversation_id_for_path,
    default_session,
)


# Conversation state lives in a sessions.Session.  current_session() returns
# the process-wide session used by the terminal and headless front-ends; a
# front-end hosting several conversations passes its own Session instead.

_DEFAULT_SESSION: Session | None = None


def current_session() -> Session:
    global _DEFAULT_SESSION
    if _DEFAULT_SESSION is None:
        _DEFAULT_SESSION = default_session()
    return _DEFAULT_SESSION


def current_shell_cwd() -> str:
    """Return the session's default shell cwd, not Loki's fixed process cwd."""
    return current_session().shell_cwd


def current_config():
    return current_session().runtime_config


def current_model() -> str:
    return current_session().model


def current_reasoning_effort_preference() -> str | None:
    return current_session().reasoning_effort_preference


def current_reasoning_effort_profile():
    config = current_config()
    return (
        getattr(config, "reasoning_effort_profile", None)
        if config is not None else None
    )


def effective_reasoning_effort() -> str | None:
    """The effort selection that applies to the current connection.

    A saved preference stays dormant when the selected model does not
    advertise it, or while thinking is off on a wire whose effort only
    applies to thinking. Anthropic effort guides non-thinking output
    too and stays active.
    """
    profile = current_reasoning_effort_profile()
    preference = current_reasoning_effort_preference()
    if profile is None or not profile.supports(preference):
        return None
    config = current_config()
    if config is None:
        return None
    spec = config.chat_provider.reasoning_spec
    mode, _budget, _retention = effective_thinking_settings()
    if (mode == "off" and spec is not None
            and spec.wire_format != "anthropic"):
        return None
    return preference


def reasoning_effort_default() -> str | None:
    """The default effort a request without a selection uses: the entry's
    own advertised default, or the authenticated Codex catalog's."""
    profile = current_reasoning_effort_profile()
    if profile is None:
        return None
    if profile.default is not None:
        return profile.default
    provider = current_config().chat_provider
    if (provider.provider_id == modelsdev.OPENAI_SUBSCRIPTION_PROVIDER_ID
            and provider.openai_request_profile is not None):
        return provider.openai_request_profile.default_reasoning_level
    return None


def reasoning_effort_default_text() -> str | None:
    profile = current_reasoning_effort_profile()
    if profile is None:
        return None
    preference = current_reasoning_effort_preference()
    name = "Model default"
    default = reasoning_effort_default()
    if default is not None:
        name += f" ({default})"
    if preference is not None and not profile.supports(preference):
        name += f" - preferred {preference} is unavailable"
    return name


def reasoning_effort_status_text() -> str | None:
    if current_reasoning_effort_profile() is None:
        return None
    return effective_reasoning_effort() or reasoning_effort_default() or "unknown"


def current_transcript() -> list:
    return current_session().transcript_items


def current_todos() -> list:
    return current_session().session_todos


def current_toolsets() -> list:
    return current_session().session_toolsets


def current_state() -> dict:
    return current_session().session_state


def current_chat_log_path():
    return current_session().chat_log_path


def current_agent_mode() -> str:
    return current_session().agent_mode


def set_reasoning_effort(value: str | None):
    """Apply one advertised effort value; the /thinking effort control."""
    set_thinking_controls({"effort": value})


# -- thinking controls ------------------------------------------------------


def _thinking_connection(config=None):
    if config is None:
        config = current_config()
    if config is None:
        return None
    return {
        "model": config.model,
        "protocol": config.chat_provider.kind,
        "endpoint": config.chat_provider.chat_url,
    }


def effective_thinking_settings(config=None):
    """Mode, allowance, and retention that apply to the current connection.

    Saved preferences that do not apply here stay dormant (and surface as
    inactive in the status output), never erased: switching back to a
    connection where they apply restores them.
    """
    session = current_session()
    if config is None:
        config = current_config()
    if config is None or not config.model:
        return None, None, "default"
    provider = config.chat_provider
    model = config.model
    mode = session.thinking_mode
    if mode is not None and mode not in provider.thinking_modes(model):
        mode = None
    budget = session.thinking_budget
    if budget is not None and not (
            mode == "manual"
            and provider.kind == protocols.ANTHROPIC_MESSAGES):
        budget = None
    retention = session.reasoning_retention
    if (retention == "preserve"
            and provider.reasoning_preservation(model) is None):
        retention = "default"
    return mode, budget, retention


def capture_turn_settings(config=None) -> model_requests.TurnThinkingSettings:
    """Project the saved thinking controls into this turn's settings.

    This is the turn-admission projection and the single point that
    validates the joint state: assignment accepted each control
    independently, so an invalid combination surfaces here, once, as an
    error -- never silently, and never as an artifact of the order the
    controls were set in. Dormant-but-applicable handling stays as it
    was: a saved control that does not apply to this connection is
    dropped from the projection, not from the session.
    """
    session = current_session()
    if config is None:
        config = session.runtime_config
    if config is None or not config.model:
        return model_requests.TurnThinkingSettings(traces=session.reasoning_traces)
    provider = config.chat_provider
    model = config.model
    effort = session.reasoning_effort_preference
    profile = config.reasoning_effort_profile
    if profile is None or not profile.supports(effort):
        effort = None
    if config is session.runtime_config:
        mode, budget, retention = session.thinking_mode, session.thinking_budget, session.reasoning_retention
    else:
        mode, budget, retention = effective_thinking_settings(config)
    settings = model_requests.TurnThinkingSettings(
        effort=effort,
        mode=mode,
        budget=budget,
        retention=retention,
        traces=session.reasoning_traces,
    )
    if settings.mode == "off":
        # The allowance and (outside Anthropic, whose effort guides
        # non-thinking output) the effort apply to thinking only; with
        # thinking off they are dormant, not erased.
        settings = replace(settings, budget=None)
        spec = provider.reasoning_spec
        if spec is None or spec.wire_format != "anthropic":
            settings = replace(settings, effort=None)
    if settings.mode != "manual" or provider.kind != protocols.ANTHROPIC_MESSAGES:
        # An allowance rides a request only in manual mode on the wire
        # that spells manual; anything else is a dormant saved value.
        settings = replace(settings, budget=None)
    if settings.retention == "preserve":
        if provider.reasoning_preservation(model) is None:
            settings = replace(settings, retention="default")
    # The wire contract sees what a request would carry and owns the
    # joint verdict: an invalid combination is an error here, once,
    # instead of an order-dependent rejection at assignment.
    provider.validate_thinking(
        model, settings.effort, settings.mode,
        settings.budget if settings.mode == "manual" else None,
        settings.retention)
    return settings


def thinking_choices_text(values):
    """The ``default, ...`` enumeration of one model-fact control's choices.

    Shared by the status text and by the typed-command rejections so
    every surface that speaks of the choices quotes the same advertised
    set. ``None`` entries (an unconfirmed catalog value) stay unlisted.
    """
    return ", ".join(["default", *(
        value for value in values if isinstance(value, str))])


def set_thinking_controls(changes, *, persist=True):
    """Assign thinking controls in any order.

    ``changes`` maps a control name ("effort", "mode", "budget",
    "retention") to its requested value; ``None`` clears it. Assignment
    validates field-level syntax only: the joint state becomes valid or
    invalid together, and that verdict belongs to projection
    (``capture_turn_settings``, the status text) -- never to the order
    of assignment. A saved value that does not apply to the current
    connection stays saved and dormant; a value the endpoint rejects
    surfaces as the endpoint's error, in the open.
    """
    session = current_session()
    config = current_config()
    if config is None or not config.model:
        raise ValueError("no model is selected")
    names = {
        "effort": "reasoning_effort_preference",
        "mode": "thinking_mode",
        "budget": "thinking_budget",
        "retention": "reasoning_retention",
    }
    if set(changes) - set(names):
        raise ValueError("unknown thinking control")
    candidate = {
        name: getattr(session, attribute)
        for name, attribute in names.items()}
    candidate.update(changes)
    if candidate["retention"] not in ["default", "preserve"]:
        raise ValueError("expected retention default or preserve")
    if candidate["mode"] is not None and candidate["mode"] not in [
            "on", "off", "manual", "adaptive", "between-tools"]:
        raise ValueError(
            "unknown thinking mode; expected default, on, off, manual, "
            "adaptive, or between-tools")
    if candidate["budget"] is not None and (
            not isinstance(candidate["budget"], int)
            or isinstance(candidate["budget"], bool)
            or candidate["budget"] < 0):
        raise ValueError("thinking budget must be a nonnegative integer")
    if candidate["effort"] is not None:
        modelsdev.validate_reasoning_effort(candidate["effort"])
        # Advertised choices are model facts, not joint state: an
        # unlisted value is invalid in every order. The rejection names
        # the choices it just consulted; the typed command otherwise
        # prints only the failure sentence, while the success path gets
        # the enumeration from the status text.
        profile = current_reasoning_effort_profile()
        if profile is None:
            raise ValueError(
                f"reasoning effort {candidate['effort']!r} is not "
                "available for the selected model; no effort choices "
                "are advertised for this connection")
        if not profile.supports(candidate["effort"]):
            raise ValueError(
                f"reasoning effort {candidate['effort']!r} is not "
                "available for the selected model; effort choices: "
                f"{thinking_choices_text(profile.values)}")
    for name, value in changes.items():
        setattr(session, names[name], value)
    mark_chat_log_dirty()
    if persist:
        try:
            save_chat_log()
        except OSError as error:
            raise OSError(
                "thinking settings are active in this session but could "
                f"not be saved: {error}") from error


def thinking_command(argument):
    """Parse and apply one /thinking command; return its status text."""
    parts = argument.split()
    if len(parts) % 2:
        raise ValueError(
            "usage: /thinking [effort VALUE] [mode VALUE] [budget N] "
            "[retention default|preserve]")
    changes = {}
    for name, value in zip(parts[::2], parts[1::2]):
        if (name not in ["effort", "mode", "budget", "retention"]
                or name in changes):
            raise ValueError("expected distinct thinking field/value pairs")
        if value == "default":
            value = "default" if name == "retention" else None
        elif name == "effort":
            value = modelsdev.validate_reasoning_effort(value)
        elif name == "budget":
            try:
                value = int(value)
            except ValueError as error:
                raise ValueError(
                    "thinking budget must be a positive integer") from error
        changes[name] = value
    if changes:
        set_thinking_controls(changes)
    return thinking_status_text()


def set_reasoning_traces(value, *, persist=True):
    """Show or hide readable thinking output. Observation only: traces
    never change effort, enablement, allowance, or preservation."""
    if value not in ["off", "on"]:
        raise ValueError("expected off or on")
    current_session().reasoning_traces = value
    mark_chat_log_dirty()
    if persist:
        save_chat_log()


def trace_command(argument):
    """Parse and apply one /trace command; return its status text."""
    parts = argument.split()
    if parts not in [
            [], ["thinking"], ["thinking", "on"], ["thinking", "off"]]:
        raise ValueError("usage: /trace thinking [on|off]")
    if len(parts) == 2:
        set_reasoning_traces(parts[1])
    return reasoning_traces_status_text()


def thinking_status_text():
    config = current_config()
    if config is None or not config.model:
        return "Thinking: no model selected"
    provider = config.chat_provider
    model = config.model
    session = current_session()
    mode, budget, retention = effective_thinking_settings()
    modes = provider.thinking_modes(model)
    lines = [f"Thinking controls for {model}"]
    profile = current_reasoning_effort_profile()
    if profile is not None:
        lines.append("Effort choices: "
                     + thinking_choices_text(profile.values))
    if modes:
        lines.append(
            "Mode: " + (mode or provider.thinking_default_mode(model)
                        or "not selected"))
        lines.append("Mode choices: " + thinking_choices_text(modes))
    if provider.kind == protocols.ANTHROPIC_MESSAGES and "manual" in modes:
        lines.append("Allowance: " + (
            f"{budget} thinking tokens" if budget is not None
            else "default"))
    if provider.reasoning_preservation(model) is not None:
        lines.append(f"Retention: {retention} (default, preserve)")
    for label, saved, active in [
            ("effort", session.reasoning_effort_preference,
             effective_reasoning_effort()),
            ("mode", session.thinking_mode, mode),
            ("budget", session.thinking_budget, budget),
            ("retention",
             None if session.reasoning_retention == "default"
             else session.reasoning_retention,
             None if retention == "default" else retention)]:
        if saved != active:
            lines.append(f"Inactive {label} preference: {saved}")
    if profile is None and not modes:
        lines.append("No verified computation controls for this connection.")
    if profile is not None:
        effective = effective_reasoning_effort()
        if effective is not None:
            lines.append(f"Effort: {effective}")
        else:
            default = reasoning_effort_default()
            lines.append(
                f"Effort: not selected (model default: {default})"
                if default is not None else "Effort: not selected")
    return "\n".join(lines)


def reasoning_traces_status_text():
    session = current_session()
    text = ("Thinking traces: " + session.reasoning_traces
            + " (display only; use /thinking for model controls)")
    config = current_config()
    if config is not None and session.reasoning_traces == "on":
        provider = config.chat_provider
        mode, _budget, _retention = effective_thinking_settings()
        effort = effective_reasoning_effort()
        if ((mode or provider.thinking_default_mode(config.model)) == "off"
                or effort == "none"
                or (effort is None
                    and reasoning_effort_default() == "none")):
            text += "; thinking off"
    return text


def _tool_bootstrap_command():
    return runtime_isolation.internal_command('--tool-exec')


def _tool_process_creator():
    # Capture the owner, not an fd number which could be closed and reused.
    # Hook payloads and their reduced environments never select this authority.
    session = current_session()
    store = session.response_headers
    command = _tool_bootstrap_command() if sys.platform != 'win32' else None
    allow_abstract_unix = session.allow_abstract_unix

    async def create(*arguments, **options):
        session.require_active()
        before_resume = options.pop('before_resume', None)

        def check_owner():
            session.require_active()
            if before_resume is not None:
                before_resume()

        return await host_process.create_exec(
            *arguments, state_directory=store.directory_handle,
            tool_command=command, allow_abstract_unix=allow_abstract_unix,
            before_resume=check_owner, **options)

    return create


def current_job_manager():
    session = current_session()
    session.require_active()
    if session.job_manager is None:
        # A hook can run before the first job. Select jobs under the root this
        # Session already owns, even if an ancestor spelling moved meanwhile.
        root = session.response_headers.directory_handle
        private_files.create_directory_at(root, 'jobs')
        directory = private_files.open_directory_at(root, 'jobs')
        try:
            session.job_manager = jobs.JobManager(
                LOKI_JOB_STATE_DIR, directory=directory,
                create_exec=_tool_process_creator())
        finally:
            private_files.close(directory)
    return session.job_manager


# --------------------------------------------------------------------------

computer = socket.gethostname()

TOOL_CALL_COLOR = 5

MAX_LOOP_LIMIT = 500
TODO_MAX_TODOS = 100
LOKI_CONFIG_DIR_NAME = paths.LOKI_CONFIG_DIR_NAME
LOKI_CONFIG_DIR = paths.loki_config_dir()
LOKI_STATE_DIR = paths.loki_state_dir()
LOKI_JOB_STATE_DIR = os.path.join(LOKI_STATE_DIR, "jobs")
# Lookup context for operation pathnames (including PreCompact's chat_log_path),
# not the workspace or the location of conversation storage.
STARTUP_CWD = os.getcwd()


CREDENTIALS: CredentialStore | CredentialInventory | None = None


async def refresh_connection_descriptor_async(
        descriptor, credential_authority, diagnostic_writer=None):
    """Refresh a subscription descriptor, retaining it only on fetch failure."""
    if not connections._is_openai_subscription_connection(descriptor):
        return descriptor
    try:
        response = await modelsdev.fetch_openai_subscription_models(
            credential_authority)
        catalog = modelsdev.add_openai_subscription_catalog(
            {}, response, diagnostic_writer=diagnostic_writer)
    except (OSError, authentications.CredentialError) as error:
        if diagnostic_writer is not None:
            diagnostic_writer(
                "OpenAI subscription model discovery failed; using saved "
                f"request profile: {error}")
        catalog = {}
    return connections.reconcile_connection_descriptor(descriptor, catalog)


def active_connection_descriptor() -> ConnectionDescriptor | None:
    config = current_config()
    if config is None:
        return None
    return connections.connection_descriptor_from_config(config)


def validate_checkpoint_connection(config: connections.RuntimeConfig, events):
    # Before endpoint approval or publication, check the same checkpoint rule
    # as inference. A saved log may veto a selection; it never supplies approval,
    # chooses a credential, or changes what the provider sends.
    provider = config.chat_provider
    formats.validate_checkpoint_replay(events, provider.projection_target(config.model))


def apply_runtime_config(config: connections.RuntimeConfig, *, events=None):
    session = current_session()
    validate_checkpoint_connection(config, session.transcript_items if events is None else events)
    session.runtime_config = config


_UNSET = object()


def reinstall_provider(*, model=None, url=None, provider_kind=None,
                       models_url=None, max_tokens=None, anthropic_version=None,
                       auth_header=_UNSET, provider_id=None, provider_name=None,
                       credential_ref=_UNSET, auth_scheme=_UNSET,
                       model_status=_UNSET, stream=None, prompt_cache=None,
                       openai_request_profile=_UNSET,
                       reasoning_effort_profile=_UNSET,
                       context_capacity=_UNSET):
    """Rebuild and swap RUNTIME_CONFIG (and its Provider) mid-session.

    Overrides default to the current runtime config, so a bare call reinstates
    the Provider from the existing settings
    """
    current = current_config()
    if current is None:
        raise RuntimeError("cannot reinstall provider before startup config is applied")
    current_provider = current.chat_provider
    current_auth = current.auth_spec
    new_url = (
        url if url is not None else current_provider.input_url)
    new_kind = (
        provider_kind if provider_kind is not None else current_provider.kind)
    new_model = model if model is not None else current.model
    new_anthropic_version = (
        anthropic_version
        if anthropic_version is not None
        else current_provider.headers.get(
            "anthropic-version", "2023-06-01"))
    new_provider_id = (
        provider_id
        if provider_id is not None else current_provider.provider_id)
    provider_connection_changed = (
        (provider_kind is not None
         and provider_kind != current_provider.kind)
        or (url is not None and url != current_provider.input_url)
        or (provider_id is not None
            and provider_id != current_provider.provider_id))
    auth_identity_changed = (
        provider_connection_changed
        or credential_ref is not _UNSET)
    if auth_header is _UNSET:
        new_auth_header = (
            None
            if auth_identity_changed
            else (
                current_auth.header_name
                if current_auth is not None
                and current_auth.scheme == "custom" else None))
    else:
        new_auth_header = auth_header
    new_credential_ref = (
        (None
         if provider_connection_changed
         else (current_auth.credential
               if current_auth is not None else None))
        if credential_ref is _UNSET else credential_ref)
    if auth_scheme is _UNSET:
        new_auth_scheme = (
            None
            if auth_identity_changed or auth_header is not _UNSET
            else (
                current_auth.scheme
                if current_auth is not None else None))
    else:
        new_auth_scheme = auth_scheme
    same_catalog_entry = (
        new_model == current.model
        and new_url == current_provider.input_url
        and new_kind == current_provider.kind
        and new_provider_id == current_provider.provider_id)
    if model_status is _UNSET:
        new_model_status = (
            current.model_status if same_catalog_entry else None)
    else:
        new_model_status = model_status
    if openai_request_profile is _UNSET:
        # The authenticated request profile is one indivisible per-model
        # contract.
        # Preserve it only for the same catalog leaf; carrying even part of it
        # across a model/provider change would manufacture capabilities.
        new_openai_request_profile = (
            current_provider.openai_request_profile
            if same_catalog_entry else None)
    else:
        new_openai_request_profile = openai_request_profile
    if reasoning_effort_profile is _UNSET:
        new_reasoning_effort_profile = (
            current.reasoning_effort_profile
            if same_catalog_entry else None)
    else:
        new_reasoning_effort_profile = reasoning_effort_profile
    apply_runtime_config(connections.make_runtime_config(
        new_url,
        new_kind,
        model=new_model,
        # models_url is passed through as-is (None -> derive from new_url);
        # never carry the previous provider's models URL across a provider
        # switch.
        models_url=models_url,
        max_tokens=(
            max_tokens
            if max_tokens is not None else current_provider.max_tokens),
        anthropic_version=new_anthropic_version,
        auth_header=new_auth_header,
        auth_scheme=new_auth_scheme,
        provider_id=new_provider_id,
        provider_name=(provider_name if provider_name is not None
                       else current_provider.provider_name),
        credential_ref=new_credential_ref,
        model_status=new_model_status,
        stream=stream if stream is not None else current.stream,
        prompt_cache=(
            prompt_cache
            if prompt_cache is not None
            else current_provider.prompt_cache),
        openai_request_profile=new_openai_request_profile,
        input_modalities=(current_provider.input_modalities
                          if same_catalog_entry and not auth_identity_changed else frozenset()),
        reasoning_effort_profile=new_reasoning_effort_profile,
        context_capacity=(
            (current.context_capacity if same_catalog_entry else None)
            if context_capacity is _UNSET else context_capacity),
    ))


class LruCache(object):
    def __init__(self, max_size):
        self.max_size = max_size
        self.items = collections.OrderedDict()

    def __setitem__(self, key, value):
        self.items[key] = value
        self.items.move_to_end(key)
        while len(self.items) > self.max_size:
            self.items.popitem(last=False)

    def get(self, key, default=None):
        if key not in self.items:
            return default
        self.items.move_to_end(key)
        return self.items[key]


_webfetch_cache = LruCache(web_tools.WEBFETCH_CACHE_MAX_ENTRIES)  # url -> (fetched_at_epoch, content_text, content_type, final_url, status)


def _resolve_path(path: str, base_dir: str | None = None) -> str:
    return files.resolve_path(path, base_dir if base_dir is not None else current_shell_cwd())


def display_path(path: str) -> str:
    return path


def change_shell_cwd(path: str) -> str:
    session = current_session()
    resolved = _resolve_path(path)
    observed = os.stat(resolved)
    if not stat.S_ISDIR(observed.st_mode):
        raise FileNotFoundError(resolved)
    resolved = files._follow_final_link(resolved)
    old_cwd = session.shell_cwd
    session.shell_cwd = resolved
    session.previous_shell_cwd = old_cwd
    return session.shell_cwd


ToolSchemaError = tool_runtime.ToolSchemaError


SCHEMA_ANNOTATION_KEYS = tool_runtime.SCHEMA_ANNOTATION_KEYS
SCHEMA_VALIDATION_KEYS = tool_runtime.SCHEMA_VALIDATION_KEYS
SCHEMA_ALLOWED_KEYS = tool_runtime.SCHEMA_ALLOWED_KEYS


def _schema_path(path: str, key) -> str:
    if isinstance(key, int):
        return f"{path}[{key}]"
    return f"{path}.{key}" if path else str(key)


def _close_object_schemas(schema: dict):
    if not isinstance(schema, dict):
        return
    if schema.get("type") == "object" or "properties" in schema:
        # Closed object schemas make unexpected model-generated arguments fail
        # validation before they reach tool handlers.
        schema.setdefault("additionalProperties", False)
        for subschema in schema.get("properties", {}).values():
            _close_object_schemas(subschema)
    if "items" in schema:
        _close_object_schemas(schema["items"])


def _check_schema_supported(schema: dict, path: str = "$"):
    if not isinstance(schema, dict):
        raise ToolSchemaError(f"{path}: schema must be an object")
    unsupported = sorted(set(schema) - SCHEMA_ALLOWED_KEYS)
    if unsupported:
        raise ToolSchemaError(f"{path}: unsupported schema keys: {', '.join(unsupported)}")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict):
            raise ToolSchemaError(f"{path}: properties must be an object")
        for key, subschema in properties.items():
            _check_schema_supported(subschema, _schema_path(path, key))
    if "items" in schema:
        _check_schema_supported(schema["items"], f"{path}[]")


def _build_tool_registry(tools: list, handlers: dict) -> dict:
    registry = {}
    seen = set()
    for tool in tools:
        tool_kind = tool.get("type")
        if tool_kind == "function":
            function = tool.get("function", {})
            name = function.get("name")
            parameters = function.get("parameters")
        elif tool_kind == "custom":
            name = tool.get("name")
            # A Responses custom tool receives one opaque freeform string.
            # Its optional wire-level grammar constrains model generation,
            # while Loki's runtime boundary only needs to enforce that type.
            parameters = {"type": "string"}
        else:
            continue
        if not name or parameters is None:
            continue
        if name in seen:
            raise ToolSchemaError(f"duplicate tool definition: {name}")
        seen.add(name)
        if name not in handlers:
            raise ToolSchemaError(f"missing handler for tool: {name}")
        _close_object_schemas(parameters)
        _check_schema_supported(parameters)
        handler = handlers[name]
        sync_handler = handler.get("handler")
        async_handler = handler.get("async_handler")
        if sync_handler is None and async_handler is None:
            raise ToolSchemaError(f"tool {name} has neither handler nor async_handler")
        registry[name] = {
            "definition": tool,
            "tool_kind": tool_kind,
            "schema": parameters,
            "handler": sync_handler,
            "async_handler": async_handler,
            "explore": handler.get("explore", False),
            "plan": handler.get("plan", False),
        }

    extra_handlers = sorted(set(handlers) - seen)
    if extra_handlers:
        raise ToolSchemaError(f"handler without tool definition: {', '.join(extra_handlers)}")
    return registry


async def run_bash_async(command: str,
                         timeout: int | None = tool_contracts.BASH_DEFAULT_TIMEOUT_MS,
                         description: str = "",
                         run_in_background: bool = False,
                         cancel_event: asyncio.Event | None = None,
                         cwd: str | None = None, *, structured=False):
    return await current_job_manager().run_shell(
        command, timeout=timeout, description=description,
        run_in_background=run_in_background,
        cancel_event=cancel_event,
        cwd=cwd if cwd is not None else current_shell_cwd(), structured=structured)


async def prepare_prompt_text(text: str, *, cancel_event: asyncio.Event, show_output, on_command=None) -> str | None:
    """Expand a foreground ! command once, before either frontend admits model input.

    Display can include partial output. Only a completed command in a still
    active turn can supply model text: cancellation can follow process exit.
    A nonzero exit code is data, not a launch or capture failure.
    """
    command = command_deliveries.shell_command(text)
    if command is None:
        return text
    if cancel_event.is_set():
        return None
    if on_command is not None:
        on_command(command)
    try:
        manager = current_job_manager()
    except Exception as error:
        raise jobs.ManualShellError(f'Could not run command: {diagnostics.exception_text(error)}') from error
    try:
        status, output = await manager.run_manual_shell(command, cwd=current_shell_cwd(), cancel_event=cancel_event)
    except jobs.ManualShellError:
        if cancel_event.is_set():
            return None
        raise
    if output:
        show_output(output)
    if status != 'completed' or cancel_event.is_set():
        return None
    return f"I ran the local command `{command}`.\nOutput:\n```\n{output}\n```"


def run_jobs() -> str:
    return current_job_manager().list_jobs()


def run_ps(argument: str = "") -> str:
    # /ps is immediate user job control, allowed even during a running turn.
    # Keep it synchronous: JobManager transitions cannot interleave, and this
    # must never reset cancellation, mutate the transcript, or start inference.
    parts = argument.split()
    if not parts or parts == ["all"]:
        listing = current_job_manager().list_jobs(show_all=parts == ["all"])
        if not parts:
            listing += "\nfailed = job setup/launch failure, not command exit code."
        return (listing + "\n/ps all - history; /ps ID - tail; "
                "/ps stop ID - stop; /ps kill ID - force termination")
    if len(parts) == 1 and parts[0].isdecimal():
        return run_job_status(parts[0])
    if len(parts) == 2 and parts[0] in ['stop', 'kill'] and parts[1].isdecimal():
        return run_job_stop(parts[1], force=parts[0] == 'kill')
    raise ValueError("usage: /ps [all | ID | stop ID | kill ID]")


def run_job_status(job_id: str, tail_chars: int = tool_contracts.JOB_TAIL_CHARS, *, structured=False):
    if not job_id:
        raise ValueError('job_id is required')
    try:
        tail_chars = int(tail_chars)
    except (TypeError, ValueError) as error:
        raise ValueError(f'invalid tail_chars: {error}') from error
    if tail_chars < 0:
        raise ValueError('tail_chars must be non-negative')
    return current_job_manager().job_status(job_id, tail_chars=tail_chars, structured=structured)


def run_job_stop(job_id: str, force: bool = False) -> str:
    if not job_id:
        raise ValueError('job_id is required')
    return current_job_manager().stop_job(job_id, force=bool(force))


def run_read(file_path: str, offset: int | None = None, limit: int | None = None,
             *, structured=False, cwd=None):
    config = current_config()
    return files.run_read(file_path, offset, limit, structured=structured,
                          allowed_audio=config.chat_provider.audio_formats if config else frozenset(),
                          cwd=cwd if cwd is not None else current_shell_cwd(), observations=current_session().file_observations)


def run_write(file_path: str, content: str, *, cwd=None) -> str:
    return files.run_write(file_path, content,
                           cwd=cwd if cwd is not None else current_shell_cwd(), observations=current_session().file_observations)


def run_edit(file_path: str, old_string: str, new_string: str,
             replace_all: bool = False, *, cwd=None) -> str:
    return files.run_edit(file_path, old_string, new_string, replace_all,
                          cwd=cwd if cwd is not None else current_shell_cwd(), observations=current_session().file_observations)


async def run_glob_async(pattern: str, path: str | None = None,
                         cancel_event: asyncio.Event | None = None, *,
                         hidden: bool = False, no_ignore: bool = False, cwd=None) -> str:
    cwd = cwd if cwd is not None else current_shell_cwd()
    return await files.run_glob_async(
        pattern, path, cancel_event, hidden=hidden, no_ignore=no_ignore, cwd=cwd,
        run_exec=partial(current_job_manager().run_exec, cwd=cwd))


async def run_grep_async(pattern: str, path: str | None = None, glob: str | None = None,
                         output_mode: str = "files_with_matches",
                         cancel_event: asyncio.Event | None = None, *, cwd=None, **kwargs) -> str:
    cwd = cwd if cwd is not None else current_shell_cwd()
    return await files.run_grep_async(
        pattern, path, glob, output_mode, cancel_event, cwd=cwd,
        run_exec=partial(current_job_manager().run_exec, cwd=cwd), **kwargs)


def run_todoread() -> str:
    if not current_todos():
        return "No todos for this session."
    out = ["Todos:"]
    for i, t in enumerate(current_todos(), start=1):
        out.append(f"  {i}. [{t['status']}] ({t['priority']}) {t['content']}")
    return "\n".join(out)


def run_todowrite(todos: list) -> str:
    if not isinstance(todos, list):
        raise ValueError('todos must be an array')
    if len(todos) > TODO_MAX_TODOS:
        raise ValueError(f'too many todos (max {TODO_MAX_TODOS})')
    in_progress = sum(1 for t in todos if t.get('status') == 'in_progress')
    if in_progress > 1:
        raise ValueError('At most one todo can be in_progress at a time')
    cleaned = []
    for t in todos:
        content = (t.get('content') or '').strip()
        status = t.get('status')
        priority = t.get('priority')
        if not content:
            raise ValueError('each todo requires non-empty content')
        if status not in ['pending', 'in_progress', 'completed']:
            raise ValueError(f'invalid status {status!r}')
        if priority not in ['high', 'medium', 'low']:
            raise ValueError(f'invalid priority {priority!r}')
        cleaned.append({'content': content, 'status': status, 'priority': priority})
    current_session().session_todos = cleaned
    mark_chat_log_dirty()
    summary = {'total': len(cleaned), 'pending': sum(1 for t in cleaned if t['status'] == 'pending'),
               'in_progress': in_progress,
               'completed': sum(1 for t in cleaned if t['status'] == 'completed')}
    return f"Updated todos: {summary}"


async def _handle_bash_async(args: dict, extra_context=None):
    return await run_bash_async(args["command"],
                                timeout=args.get("timeout", tool_contracts.BASH_DEFAULT_TIMEOUT_MS),
                                description=args.get("description", ""),
                                run_in_background=args.get("run_in_background", False),
                                cancel_event=(extra_context or {}).get("cancel_event")
                                if isinstance(extra_context, dict) else None,
                                cwd=(extra_context or {}).get("tool_cwd"),
                                structured=True)


def _handle_read(args: dict):
    return run_read(args["file_path"], offset=args.get("offset"), limit=args.get("limit"),
                    structured=True)


# These adapters are the tool-result boundary. The underlying operations also
# serve text-only commands such as /ps and /todo: successful text stays text,
# but failures raise into the existing exception boundary below. No caller has
# to infer success from a message, a captured stream, or a rendered exit header.
def _handle_write(args: dict) -> dict:
    return tool_runtime.tool_result(True, run_write(args['file_path'], args['content']))


def _handle_edit(args: dict) -> dict:
    return tool_runtime.tool_result(True, run_edit(
        args['file_path'], args['old_string'], args['new_string'],
        replace_all=args.get('replace_all', False)))


async def _handle_glob_async(args: dict, extra_context=None) -> dict:
    return tool_runtime.tool_result(True, await run_glob_async(
        args['pattern'], args.get('path'),
        cancel_event=(extra_context or {}).get('cancel_event'),
        hidden=args.get('hidden', False), no_ignore=args.get('no_ignore', False)))


async def _handle_grep_async(args: dict, extra_context=None) -> dict:
    extra = {k: v for k, v in args.items()
             if k not in ['pattern', 'path', 'glob', 'output_mode']}
    return tool_runtime.tool_result(True, await run_grep_async(
        args['pattern'], path=args.get('path'), glob=args.get('glob'),
        output_mode=args.get('output_mode', 'files_with_matches'),
        cancel_event=(extra_context or {}).get('cancel_event'), **extra))


def _handle_jobs(args: dict) -> dict:
    # Inspecting a list containing failed jobs is still a successful listing.
    return tool_runtime.tool_result(True, run_jobs())


def _handle_job_status(args: dict) -> dict:
    return run_job_status(args['job_id'], args.get('tail_chars', tool_contracts.JOB_TAIL_CHARS), structured=True)


def _handle_job_stop(args: dict) -> dict:
    return tool_runtime.tool_result(True, run_job_stop(args['job_id'], args.get('force', False)))


def _handle_todoread(args: dict) -> dict:
    return tool_runtime.tool_result(True, run_todoread())


def _handle_todowrite(args: dict) -> dict:
    return tool_runtime.tool_result(True, run_todowrite(args['todos']))


async def _handle_agent_async(args: dict, extra_context=None) -> dict:
    context = extra_context or {}
    return tool_runtime.tool_result(True, await run_agent_async(
        args.get('description', ''), args['prompt'],
        args.get('run_in_background', False), args.get('subagent_type', 'Explore'),
        cancel_event=context.get('cancel_event'),
        reasoning_effort=context.get('reasoning_effort', _UNSET),
        thinking=context.get('thinking')))


def _handle_skill(args: dict) -> dict:
    content = run_skill(args["skill"], args.get("args"))
    output = process_outputs.ProcessOutput(
        f"Loaded skill: {args['skill']}", content, "", shell=False, skill=True)
    return tool_runtime.tool_result(True, content, process_output=output.to_dict())


async def _handle_webfetch_async(args: dict, extra_context=None) -> dict:
    context = extra_context or {}
    return tool_runtime.tool_result(True, await run_webfetch_async(
        args['url'], args['prompt'], cancel_event=context.get('cancel_event'), on_switch=context.get('on_switch'),
        reasoning_effort=context.get('reasoning_effort', _UNSET),
        thinking=context.get('thinking')))


async def _handle_websearch_async(args: dict, extra_context=None) -> dict:
    return tool_runtime.tool_result(True, await web_tools.run_websearch_async(
        args['query'], allowed_domains=args.get('allowed_domains'),
        blocked_domains=args.get('blocked_domains'),
        cancel_event=(extra_context or {}).get('cancel_event')))


async def _handle_ask_async(args: dict, extra_context=None) -> dict:
    asker = (extra_context or {}).get('ask_user')
    if asker is None:
        return tool_runtime.tool_result(
            False, 'Ask is not available in this session: it has no interactive user who could answer.')
    options = args.get('options')
    if not isinstance(options, list) or len(options) < 2:
        return tool_runtime.tool_result(False, 'Ask requires at least two options.')
    labels = []
    for option in options:
        if not isinstance(option, dict):
            return tool_runtime.tool_result(False, 'Ask options must be objects with a label.')
        label = option.get('label')
        if not isinstance(label, str) or not label.strip():
            return tool_runtime.tool_result(False, 'Ask option labels must be nonempty strings.')
        labels.append(label)
    if len(set(labels)) != len(labels):
        return tool_runtime.tool_result(False, 'Ask option labels must be unique so an answer is unambiguous.')
    question = args.get('question')
    if not isinstance(question, str) or not question.strip():
        return tool_runtime.tool_result(False, 'Ask requires a nonempty question.')
    outcome = await asker(
        question,
        [(option['label'], option.get('description')) for option in options],
        multi_select=bool(args.get('multi_select', False)),
    )
    if not isinstance(outcome, dict):
        return tool_runtime.tool_result(False, 'The question could not be delivered to the user.')
    action = outcome.get('action')
    if action == 'declined':
        # A refusal is information, not an error: the turn continues.
        return tool_runtime.tool_result(True, 'The user declined to answer the question.')
    if action != 'answered':
        return tool_runtime.tool_result(True, 'The user dismissed the question without answering.')
    answer = outcome.get('answer')
    if isinstance(answer, list):
        rendered = ', '.join(f'"{item}"' for item in answer)
    else:
        rendered = f'"{answer}"'
    note = outcome.get('custom')
    if note:
        return tool_runtime.tool_result(
            True, f'The user answered "{question}" with {rendered}. The user also noted: {note}')
    return tool_runtime.tool_result(True, f'The user answered "{question}" with {rendered}.')


async def with_exception_to_tool_result_async(context: str, thunk) -> dict:
    # Tool payloads and captured streams are arbitrary data, not a status
    # protocol. Every maintained handler supplies the existing envelope; raised
    # operation failures use this boundary instead of being flattened to prose.
    try:
        result = await thunk()
        if not (isinstance(result, dict)
                and {'ok', 'content'} <= set(result) <= {'ok', 'content', 'process_output'}
                and isinstance(result['ok'], bool)):
            raise TypeError('tool handler must return an explicit tool result')
        return tool_runtime.tool_result(
            result['ok'], result['content'], process_output=result.get('process_output'))
    except (KeyboardInterrupt, SystemExit):
        raise
    except FileNotFoundError as e:
        return tool_runtime.tool_result(False, f'Error: File not found: {e}')
    except PermissionError as e:
        return tool_runtime.tool_result(False, f"Error while {context}: permission denied: {e}")
    except TimeoutError as e:
        return tool_runtime.tool_result(False, f"Error while {context}: timed out: {e}")
    except OSError as e:
        return tool_runtime.tool_result(False, f'Error: {diagnostics.exception_text(e)}')
    except model_requests.ApiError as e:
        return tool_runtime.tool_result(False, model_requests.format_error(e))
    except (formats.TranscriptFormatError, protocols.ProtocolError) as e:
        # A nested processing request can fail independently of tool input.
        # Preserve its provider/protocol diagnostic, not an invalid-value label.
        return tool_runtime.tool_result(False, model_requests.format_error(e))
    except ValueError as e:
        return tool_runtime.tool_result(False, f"Error while {context}: invalid value: {e}")
    except Exception as e:
        return tool_runtime.tool_result(False, f"Failed while {context}: {type(e).__name__}: {e}")


def _refused_tool_hint(fn_name, args, allowed):
    """Best-effort read-only alternative for a refused call. """
    if fn_name != "Bash":
        return None
    try:
        command = args["command"]
        if "grep" in command and "Grep" in TOOL_REGISTRY and (allowed is None or "Grep" in allowed):
            return 'This command looks like a grep; the Grep tool is still available.'
    except Exception:
        return None


def _tool_entry(fn_name, extra_context):
    registry = (extra_context or {}).get('turn_tool_registry')
    return (TOOL_REGISTRY if registry is None else registry).get(fn_name)


def _tool_access_error(fn_name: str, args=None, allowed=None, extra_context=None):
    if not current_session().active:
        return 'This conversation has closed'
    inhibit_edits = (extra_context or {}).get('inhibit_edits', False)
    spec = _tool_entry(fn_name, extra_context)
    if spec is None:
        return f"Unknown function: {fn_name}"
    if allowed is not None and fn_name not in allowed:
        return (
            f"Tool {fn_name} not available in this subagent "
            f"(allowed: {sorted(allowed)})")
    if inhibit_edits and spec.get('explore') is not True:
        plan_only_tool = (
            inhibit_edits == "plan mode" and spec.get('plan') is True)
        if not plan_only_tool:
            message = (
                f"Tool {fn_name} is unavailable while "
                f"{inhibit_edits} is active.")
            hint = _refused_tool_hint(fn_name, args, allowed)
            if hint:
                message = f"{message} {hint}"
            return message
    return None


def _tool_denial(fn_name, args, allowed, extra_context):
    # Check before exposing input to hooks and again after they yield. Only
    # admission can supply denied_by: a handler's ok=False means it DID run.
    error = _tool_access_error(fn_name, args=args, allowed=allowed, extra_context=extra_context)
    if error:
        return dict(tool_runtime.tool_result(False, error), denied_by="loki.capability-gate")
    cancel_event = (extra_context or {}).get("cancel_event")
    if cancel_event is not None and cancel_event.is_set():
        return dict(tool_runtime.tool_result(
            False, "Tool call not executed because the user cancelled the turn."), denied_by="loki.cancellation")
    return None


async def dispatch_tool_async(fn_name: str, args: dict, allowed=None, extra_context=None, *, on_start=None) -> dict:
    denial = _tool_denial(fn_name, args, allowed, extra_context)
    if denial:
        return denial
    spec = _tool_entry(fn_name, extra_context)
    # The loop cannot announce execution before this check, or wait for the
    # result to announce a long-running tool. No more gates after on_start.
    if on_start is not None:
        on_start()

    async def run_handler():
        if spec.get("async_handler") is not None:
            return await spec["async_handler"](
                args, extra_context=extra_context)
        return spec["handler"](args)

    return await with_exception_to_tool_result_async(f"executing {fn_name}", run_handler)


def _raw_tool_arguments(call):
    if "input" in call:
        return copy.deepcopy(call["input"])
    return call.get("arguments", "{}")


def _runtime_provider_label():
    if current_config() is None:
        return None
    provider = current_config().chat_provider
    return (
        provider.provider_id
        or provider.provider_name
        or urllib.parse.urlparse(provider.input_url).netloc
    )


def _repair_event(invocation):
    return {
        "type": "tool_input_repaired",
        "name": invocation.tool_name,
        "call_id": invocation.call_id,
        "model": invocation.model,
        "provider": invocation.provider,
        "repairs": [
            {
                "hook": adjustment.hook,
                "rule": adjustment.rule,
                "path": list(adjustment.path),
                "display_path": tool_runtime.format_path(
                    adjustment.path),
            }
            for adjustment in invocation.adjustments
        ],
    }


def _execution_metadata(invocation, outcome, defaults):
    if not (invocation.adjustments
            or invocation.hook_records
            or defaults
            or invocation.denied_by
            or invocation.changed_paths
            or invocation.invalidate_all_files):
        return None
    result = {
        "executed": outcome.executed,
        "status": outcome.status,
    }
    if invocation.adjustments:
        adjustment_key = (
            "adjustments"
            if outcome.executed else "attempted_adjustments")
        result[adjustment_key] = [
            adjustment.to_dict()
            for adjustment in invocation.adjustments
        ]
    if invocation.hook_records:
        result["hooks"] = [
            record.to_dict() for record in invocation.hook_records
        ]
    if defaults:
        result["defaults"] = copy.deepcopy(defaults)
    if invocation.denied_by:
        result["denied_by"] = invocation.denied_by
    if invocation.changed_paths:
        result["changed_paths"] = list(invocation.changed_paths)
    if invocation.invalidate_all_files:
        result["invalidated_all_file_state"] = True
    return result


def _invalidate_hook_file_state(invocation):
    observations = current_session().file_observations
    if invocation.invalidate_all_files:
        observations.clear()
        return
    for path in invocation.changed_paths:
        observations.pop(_resolve_path(path, invocation.cwd), None)


def _read_default_notes(invocation):
    if invocation.tool_name != "Read":
        return [], []
    args = invocation.effective_arguments
    if not isinstance(args, dict):
        return [], []
    has_offset = "offset" in args
    has_limit = "limit" in args
    if has_offset == has_limit:
        return [], []
    if has_offset:
        return (
            ["Note: limit was omitted; Read used the default of "
             f"{tool_contracts.READ_DEFAULT_LINES} lines."],
            [{"field": "limit", "value": tool_contracts.READ_DEFAULT_LINES}],
        )
    return (
        ["Note: offset was omitted; Read started at line offset 0."],
        [{"field": "offset", "value": 0}],
    )


def _prepend_tool_notes(content, notes):
    useful = [str(note).strip() for note in notes if str(note).strip()]
    if not useful:
        return content
    if isinstance(content, list):
        return [formats.text_block("\n\n".join(useful))] + content
    return "\n\n".join(useful + [str(content)])


async def execute_tool_call_async(
        call, allowed=None, extra_context=None, on_event=None,
        hook_pipeline=None):
    if on_event is None:
        on_event = lambda event: None
    if hook_pipeline is None:
        hook_pipeline = TOOL_HOOK_PIPELINE
    fn_name = formats.tool_call_name(call)
    call_id = formats.tool_call_id(call)
    spec = _tool_entry(fn_name, extra_context)
    if spec is None:
        result = tool_runtime.tool_result(False, f"Unknown function: {fn_name}")
        on_event({
            "type": "tool_rejected",
            "name": fn_name,
            "call_id": call_id,
            "args": _raw_tool_arguments(call),
            "cwd": current_shell_cwd(),
        })
        return result, None
    call_kind = call.get("tool_kind", "function")
    if call_kind != spec.get("tool_kind", "function"):
        result = tool_runtime.tool_result(
            False,
            f"Tool {fn_name} was called as {call_kind}, but it is "
            f"registered as {spec.get('tool_kind', 'function')}.",
        )
        on_event({
            "type": "tool_rejected",
            "name": fn_name,
            "call_id": call_id,
            "args": _raw_tool_arguments(call),
            "cwd": current_shell_cwd(),
        })
        return result, None

    parse_error = call.get("parse_error")
    try:
        original_args = formats.tool_call_input(call)
    except formats.TranscriptFormatError as error:
        original_args = None
        if parse_error is None:
            parse_error = str(error)
    invocation = tool_runtime.ToolInvocation(
        call_id=formats.tool_call_id(call),
        tool_name=fn_name,
        raw_arguments=_raw_tool_arguments(call),
        original_arguments=copy.deepcopy(original_args),
        effective_arguments=copy.deepcopy(original_args),
        schema=spec["schema"],
        cwd=current_shell_cwd(),
        model=current_model() or None,
        provider=_runtime_provider_label(),
        parse_error=parse_error,
        repair_builtin=spec.get("repair_builtin", True),
    )

    def started():
        if invocation.adjustments:
            on_event(_repair_event(invocation))
        on_event({
            "type": "tool_call",
            "name": fn_name,
            "call_id": invocation.call_id,
            "args": copy.deepcopy(invocation.effective_arguments),
            "cwd": invocation.cwd,
        })

    cancel_event = (extra_context or {}).get('cancel_event')
    result = _tool_denial(fn_name, original_args, allowed, extra_context)
    if result is None:
        try:
            invocation = await hook_pipeline.prepare(invocation, cancel_event=cancel_event)
        except asyncio.CancelledError:
            _invalidate_hook_file_state(invocation)
            raise
        except recoveries.Cancelled:
            result = _tool_denial(fn_name, invocation.effective_arguments, allowed, extra_context)
            if result is None:
                raise
        else:
            if not invocation.denied_reason and not invocation.validation_issues:
                result = await dispatch_tool_async(
                    fn_name, invocation.effective_arguments, allowed=allowed,
                    extra_context=dict(extra_context or {}, tool_cwd=invocation.cwd), on_start=started)
    if result is not None and "denied_by" in result:
        invocation.denied_by = result["denied_by"]
        invocation.denied_reason = result["content"]
    if invocation.denied_reason:
        outcome = tool_runtime.ToolOutcome("rejected", False, False, invocation.denied_reason)
    elif invocation.validation_issues:
        on_event({
            "type": "tool_input_invalid",
            "name": fn_name,
            "call_id": invocation.call_id,
            "model": invocation.model,
            "provider": invocation.provider,
            "issues": [
                {
                    "code": issue.code,
                    "path": list(issue.path),
                    "display_path": tool_runtime.format_path(issue.path),
                }
                for issue in invocation.validation_issues
            ],
        })
        outcome = tool_runtime.ToolOutcome(
            "invalid", False, False,
            tool_runtime.invalid_input_message(fn_name, invocation.validation_issues))
    else:
        if fn_name == "TodoWrite" and result["ok"]:
            # TodoWrite has committed. Post-hooks may await or be cancelled,
            # so publish the snapshot before waiting for their completion.
            on_event({"type": "todos_updated", "todos": copy.deepcopy(current_todos())})
        outcome = tool_runtime.ToolOutcome(
            "success" if result["ok"] else "tool_error", True, result["ok"], result["content"],
            process_output=result.get("process_output"))

    # Structured Read results are whole images, not line-oriented text. Do not
    # claim that omitted offset/limit values selected lines from an image.
    if fn_name == "Read" and isinstance(outcome.content, list):
        default_notes, defaults = [], []
    else:
        default_notes, defaults = _read_default_notes(invocation)
    if outcome.executed:
        if invocation.adjustments:
            invocation.notes.insert(
                0,
                "Note: Loki repaired or adjusted tool input before "
                "execution:\n"
                + "\n".join(
                    "- " + tool_runtime.adjustment_summary(adjustment)
                    for adjustment in invocation.adjustments),
            )
        invocation.notes.extend(default_notes)
    else:
        defaults = []
    try:
        invocation, outcome = await hook_pipeline.finish(invocation, outcome, cancel_event=cancel_event)
    finally:
        _invalidate_hook_file_state(invocation)
    if (fn_name == "Read" or (fn_name == "Bash" and not outcome.ok)) and outcome.process_output is None:
        # Rejections, errors and Read notices contain diagnostics, not stdout.
        # Preserve that distinction for terminal display and transcript replay.
        outcome.process_output = process_outputs.ProcessOutput(
            process_outputs.presentation_text(outcome.content), "", "",
            shell=fn_name == "Bash", read=fn_name == "Read").to_dict()
    outcome.content = _prepend_tool_notes(
        outcome.content, invocation.notes)
    if not outcome.executed:
        on_event({
            "type": "tool_rejected",
            "name": fn_name,
            "call_id": invocation.call_id,
            "args": copy.deepcopy(
                invocation.effective_arguments),
            "cwd": invocation.cwd,
        })
    if outcome.process_output is not None:
        output = process_outputs.ProcessOutput.from_dict(outcome.process_output)
        outcome.process_output = replace(
            output, preamble=_prepend_tool_notes(output.preamble, invocation.notes)).to_dict()
    result = tool_runtime.tool_result(
        outcome.ok, outcome.content, process_output=outcome.process_output)
    return result, _execution_metadata(
        invocation, outcome, defaults)


def _last_user_question(transcript_items: list) -> bool:
    """True when the pending turn opens with a user question.

    run_tool_loop_async calls this exactly once per turn, before the
    first model response, so the transcript's last item is then the
    user's message. If the turn opens as a question, the whole turn's
    non-explore tool calls are refused; the next user turn starts with
    a fresh decision. Detection is the original ed8c342 semantics --
    do not change it silently; QuestionGuardTests pins it.
    """
    if not transcript_items:
        return False
    item = transcript_items[-1]
    if item.get("type") != "message" or item.get("role") != "user":
        return False
    content = item.get("content")
    if not isinstance(content, list):
        return False
    text_blocks = [
        block for block in content
        if isinstance(block, dict) and block.get("type") == "text"]
    if not text_blocks:
        return False
    text = text_blocks[-1].get("text")
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    return stripped.endswith("?") or "what?" in stripped.lower()


def get_tool_loop_extra_context(transcript_items: list):
    inhibit_edits = False
    if current_agent_mode() in ["explore", "plan"]:
        inhibit_edits = f"{current_agent_mode()} mode"
    if _last_user_question(transcript_items):
        inhibit_edits = "answering the user's question"

    return {'inhibit_edits': inhibit_edits}


def record_agent_mode_instruction():
    session = current_session()
    mode = session.agent_mode
    if session.last_instructed_agent_mode == mode:
        return
    descriptions = {
        "normal": (
            "Normal mode is active. Use available tools as needed to answer "
            "or implement the user's request."),
        "explore": (
            "Explore mode is active for this turn. Investigate and answer, "
            "but do not modify files, todos, jobs, or other state."),
        "plan": (
            "Plan mode is active for this turn. Inspect read-only context and "
            "produce a plan; do not modify files, jobs, or other state. "
            "Tracking the plan with TodoWrite is allowed."),
        "edit": (
            "Edit mode is active. Implement the requested changes and verify "
            "them with the available tools."),
    }
    session.transcript_items.append(formats.instruction_item(
        descriptions.get(mode, descriptions["normal"])))
    session.last_instructed_agent_mode = mode
    mark_chat_log_dirty()


def _capture_tool_registry(session, allowed, inhibit_edits):
    if allowed is not None or inhibit_edits or session.mcp_connections is None:
        return None
    overlay = session.mcp_connections.tool_entries()
    if not overlay:
        return None
    if TOOL_REGISTRY.keys() & overlay.keys():
        raise ToolSchemaError("MCP tool names conflict with built-in tools")
    # These entries carry the same handlers and schemas through advertisement,
    # validation and dispatch for the whole turn; saved toolsets carry neither.
    return TOOL_REGISTRY | overlay


def offered_tools(allowed=None, *, allow_ask=False, registry=None):
    """Project declarations for sampling or compaction, never grant execution."""
    if registry is None and allowed is None:
        tools = TOOLS
    else:
        selected = TOOL_REGISTRY if registry is None else registry
        tools = [spec["definition"] for name, spec in selected.items() if allowed is None or name in allowed]
    if not allow_ask:
        tools = tool_contracts.without_ask_tool(tools)
    return skills.tools_for_model(tools, LOKI_CONFIG_DIR)


async def run_tool_loop_async(
        transcript_items: list, allowed=None, max_loops=MAX_LOOP_LIMIT,
        chat_fn=None, on_event=None, cancel_check=None,
        stream_chat=False, report_timing=False,
        on_response=None, hook_pipeline=None,
        recovery: recoveries.TurnRecovery | None = None,
        cancel_event: asyncio.Event | None = None,
        ask_user=None,
        reasoning_effort=_UNSET,
        thinking: model_requests.TurnThinkingSettings | None = None,
        compaction_requests=None) -> str:
    """Run the model/tool loop over canonical session events.

    ``chat_fn`` returns a DecodedTurn carrying completion and response metadata
    along with the items; the loop needs those facts before appending the turn.
    Mutates ``transcript_items`` by appending one ``model_response`` for each
    actual provider response and one event for each local tool result. The
    callback receives ``codex_turn_state`` explicitly because it changes the
    routing semantics of every provider request in this logical user turn.
    recovery is borrowed from the terminal/ACP owner and is also supplied to
    that owner's chat_fn request path. It owns one policy/counter across replay
    and continuation; this loop retains canonical history and response limits.
    """
    codex_turn_state = model_requests.CodexTurnState()
    # One snapshot for the whole logical turn: tool continuations use the
    # settings captured before the first request, not mid-turn changes.
    if thinking is None:
        thinking = capture_turn_settings()
    if reasoning_effort is _UNSET:
        reasoning_effort = thinking.effort
    elif reasoning_effort is not None:
        reasoning_effort = modelsdev.validate_reasoning_effort(
            reasoning_effort)
    # User turns have one event: callback APIs see its is_set view, and tools
    # and recovery waits observe the same object. A caller without an event may
    # supply its predicate; that creates no second cancellation state here.
    # Never choose the signal's meaning according to recovery configuration.
    if cancel_event is not None:
        if not isinstance(cancel_event, asyncio.Event):
            raise TypeError("cancel_event must be an asyncio.Event")
        cancel_check = cancel_event.is_set
    if recovery is not None and recovery.cancel_event is not cancel_event:
        raise ValueError("recovery and inference must share the owning turn event")
    session = current_session()
    requested_cancel = cancel_check
    cancel_check = lambda: not session.active or (requested_cancel is not None and requested_cancel())
    # Sampling and dispatch borrow the same owner-aware predicate. Capturing
    # only the turn event here would miss Session/broker loss during a request.
    tool_loop_extra_context = get_tool_loop_extra_context(transcript_items)
    advertised_tools = None
    if chat_fn is None:
        registry = _capture_tool_registry(session, allowed, tool_loop_extra_context["inhibit_edits"])
        if registry is not None:
            tool_loop_extra_context["turn_tool_registry"] = registry
            tool_loop_extra_context["cancel_check"] = cancel_check
        advertised_tools = offered_tools(allowed, allow_ask=ask_user is not None, registry=registry)

        def chat_fn(items, on_text_delta=None, *, codex_turn_state, on_reasoning_delta=None):
            kwargs = {
                "tools": advertised_tools,
                "codex_turn_state": codex_turn_state,
                "reasoning_effort": reasoning_effort,
                "thinking": thinking,
            }
            if on_text_delta is not None:
                kwargs["on_text_delta"] = on_text_delta
            if on_reasoning_delta is not None:
                kwargs["on_reasoning_delta"] = on_reasoning_delta
            kwargs["cancel_check"] = cancel_check
            if recovery is not None:
                kwargs["recovery"] = recovery
            return async_chat_completion(items, **kwargs)
    if on_event is None:
        on_event = lambda event: None
    if on_response is None:
        on_response = lambda turn, event: None
    # The foreground owner serializes both manual and automatic compaction.
    # Capture the same admitted inputs once; pending UI preferences cannot alter
    # a rollover or its continuation. Helpers/headless callers lend no intake.
    compaction_context = None
    compaction_tools = None
    automatic_at = None
    if compaction_requests is not None:
        compaction_context = replace(_model_request_context(), config=copy.deepcopy(session.runtime_config))
        compaction_tools = (advertised_tools if advertised_tools is not None else
                            offered_tools(allowed, allow_ask=ask_user is not None))

    async def service_compaction(*, after_answer=False):
        nonlocal automatic_at
        if compaction_requests is None or (compaction_requests.pending is None and automatic_at is None):
            return True
        if cancel_check():
            on_event({"type": "response_cancelled", "partial": False, "saved": True})
            return False
        if transcript_items and compactions.must_defer(compaction_context, transcript_items[-1]):
            return True
        # A manual control received during the batch already owns this slot.
        # Otherwise open one joinable group here, not a synthetic submission
        # behind the queued prompts that need the space. Consume the observation
        # once, before any await, including on failure or cancellation.
        automatic = compaction_requests.pending is None
        percent = automatic_at if automatic else None
        automatic_at = None
        if automatic:
            compaction_requests.request()
        # After the final answer the ordinary retry hook (possibly unlimited)
        # must not keep an editor's queue waiting on automatic maintenance.
        outcome = await compaction_requests.run(
            lambda started: compact_context_async(
                cancel_event=cancel_event, thinking=thinking, context=compaction_context,
                tools=compaction_tools, codex_turn_state=codex_turn_state, on_start=started,
                recovery=None if automatic and after_answer else recovery, automatic=automatic, on_switch=on_event),
            on_event, automatic_at=percent, after_answer=after_answer)
        if automatic and (outcome["type"] != "compaction_completed" or "compaction_id" not in outcome):
            session.context_usage.compaction_finished(automatic=True, published=False)
        if outcome["type"] == "compaction_cancelled":
            on_event({"type": "response_cancelled", "partial": False, "saved": True})
            return False
        return not compactions.fails_turn(outcome)

    async def finish_settled(text):
        # A final response does not pass through the batch loop-back. Finish
        # maintenance before releasing the prompt, without another model turn.
        return text if await service_compaction(after_answer=True) else ""

    if max_loops < 1:
        raise ValueError("max_loops must be at least 1")

    tool_loop_extra_context["reasoning_effort"] = reasoning_effort
    tool_loop_extra_context["thinking"] = thinking
    if recovery is not None:
        tool_loop_extra_context['on_switch'] = on_event
    if cancel_event is not None:
        tool_loop_extra_context["cancel_event"] = cancel_event
    if ask_user is not None:
        # The interactive-question seam. Only a frontend that can actually
        # put a question to the user supplies one, and the Ask tool is
        # advertised to the model only by such callers.
        tool_loop_extra_context["ask_user"] = ask_user

    def append_progress(events):
        # Only the owning conversation persists. A settings save or compaction
        # can clear dirty between any two results. Publish each accepted reply
        # and each finished tool before allowing another external action, never
        # individual stream chunks. The final save can retry a failed write;
        # model recovery must not retry the work that produced these events.
        if not events:
            return True
        transcript_items.extend(events)
        if transcript_items is not session.transcript_items or session.chat_log_path is None:
            return True
        mark_chat_log_dirty()
        try:
            if save_chat_log(events=transcript_items):
                return True
            message = "Could not save conversation."
        except (OSError, ValueError) as error:
            message = f"Could not save conversation: {error}"
        # No tool is running at this boundary. Do not start the next one.
        transcript_items.extend(_missing_tool_result(
            call, "Tool call not executed because the conversation could not be saved.")
            for call in formats.pending_tool_calls(transcript_items))
        on_event({"type": "transcript_error", "error": OSError(message)})
        return False

    def cancel_remaining_tools():
        reason = "Tool call not executed because the user cancelled the turn."
        return append_progress([_missing_tool_result(call, reason) for call in formats.pending_tool_calls(transcript_items)])

    def switch_after_failure(failure):
        nonlocal thinking, reasoning_effort, codex_turn_state, compaction_context, automatic_at
        staged = recovery.pending_fallback
        if (staged is None or cancel_check() or session is not current_session()
                or session.routes is not sampling_routes or session.runtime_config is not sampling_config
                or failure.get('retry_forbidden') or formats.pending_tool_calls(transcript_items)):
            return False
        try:
            # Never reuse an already prepared body, request key, routing token
            # or model-specific controls. Check the actual continuing history
            # against the new wire before making a sticky session change.
            target = staged.effective_config('main')
            controls = capture_turn_settings(target)
            model_requests.sampling_payload(
                transcript_items, advertised_tools, context=replace(_model_request_context(), config=target),
                thinking=controls, reasoning_effort=controls.effort, stream=target.stream)
            publish_routes(staged)
        except (ValueError, OSError, authentications.CredentialError) as error:
            current_session().report('Cannot switch model:', error, severity='warning')
            return False
        recovery.switched()
        thinking, reasoning_effort = controls, controls.effort
        tool_loop_extra_context.update(thinking=thinking, reasoning_effort=reasoning_effort)
        codex_turn_state = model_requests.CodexTurnState()
        if compaction_context is not None:
            compaction_context = replace(compaction_context, config=copy.deepcopy(target))
        automatic_at = None
        on_event(_switch_event('main', sampling_routes, staged, failure))
        return True

    async def recover_failure(failure: dict, *, saved=False):
        # The same object was already available to prepared-request replay.
        # A terminal request decision is latched there; do not create/reset a
        # second budget here. Only this loop may continue canonical history.
        if not saved:
            finish_live_text(False, "cancelled" if cancel_check() else "error")
        if recovery is not None and loop_count < max_loops:
            try:
                # saved=True is used only after the current assistant_text
                # has been extracted/rendered. A buffered incomplete response
                # can therefore have produced output without any live deltas.
                if await recovery.retry(
                        failure, recovery_point="history_resample",
                        output_started=bool(live_text_parts or live_reasoning
                                            or (saved and assistant_text)
                                            or getattr(failure.get("error"),
                                                       "output_started", False)),
                        response_saved=saved):
                    return True
                if switch_after_failure(failure):
                    return True
            except recoveries.Cancelled:
                pass
        if cancel_check():
            on_event({
                "type": "response_cancelled",
                "partial": bool(live_text_parts or live_reasoning) or saved,
                "saved": saved,
            })
        else:
            # Final classifiers must not retain an earlier recovered failure;
            # ACP and turn_end consume only the final outcome, not retry history.
            on_event(failure)
        return False

    loop_count = 0
    while True:
        if cancel_check():
            on_event({
                "type": "response_cancelled",
                "partial": False,
                "saved": False,
            })
            return ""
        # Every continuation reaches this settled boundary after ALL prior tool
        # results/hooks, never inside prepared-body replay or an unresolved Ask.
        # Compaction is not a model response and must not consume this counter.
        if not await service_compaction():
            return ""
        loop_count += 1
        live_text_started = False
        live_text_parts = []
        live_reasoning: dict[tuple, str] = {}
        open_reasoning = None

        def close_reasoning(complete=True, reason=None):
            nonlocal open_reasoning
            if open_reasoning is not None:
                on_event({"type": "reasoning_end", "key": open_reasoning,
                          "complete": complete, "reason": reason})
                open_reasoning = None

        def on_reasoning_delta(key, kind, text):
            nonlocal open_reasoning
            if thinking.traces != "on" or not text:
                return
            if open_reasoning != key:
                close_reasoning()
                if live_text_started:
                    finish_live_text(True)
                open_reasoning = key
                on_event({"type": "reasoning_start", "key": key, "kind": kind})
            live_reasoning[key] = live_reasoning.get(key, "") + text
            on_event({"type": "reasoning_delta", "key": key, "kind": kind, "text": text})

        def on_text_delta(text):
            nonlocal live_text_started
            if not text:
                return
            close_reasoning()
            live_text_parts.append(text)
            if not live_text_started:
                live_text_started = True
                on_event({"type": "assistant_start"})
            on_event({"type": "assistant_delta", "content": text})

        def finish_live_text(complete, reason=None):
            nonlocal live_text_started
            close_reasoning(complete, reason)
            if live_text_started:
                on_event({
                    "type": "assistant_end",
                    "complete": complete,
                    "reason": reason,
                })
                live_text_started = False

        sampling_routes = session.routes
        sampling_config = session.runtime_config
        if recovery is not None:
            recovery.sampling(partial(_recovery_options, 'main', sampling_routes, sampling_config,
                                      can_switch=loop_count < max_loops and transcript_items is session.transcript_items))
        request_start = time.perf_counter()
        try:
            if stream_chat:
                stream_kwargs = {"codex_turn_state": codex_turn_state}
                if thinking.traces == "on":
                    stream_kwargs["on_reasoning_delta"] = on_reasoning_delta
                turn = await chat_fn(transcript_items, on_text_delta, **stream_kwargs)
            else:
                turn = await chat_fn(
                    transcript_items,
                    codex_turn_state=codex_turn_state)
            # A provider may return inline compaction during ordinary inference.
            # Refuse the whole response before appending or dispatching calls;
            # filtering it on save would leave different live and resumed turns.
            # This is a local admission failure, never an invitation to retry.
            if not session.compaction_settings.allow_opaque_checkpoints and formats.has_opaque_checkpoint(turn.items):
                raise formats.TranscriptFormatError(
                    "The provider returned an opaque compaction checkpoint. The response was not saved.")
        except recoveries.Cancelled:
            finish_live_text(False, "cancelled")
            on_event({
                "type": "response_cancelled",
                "partial": bool(live_text_parts or live_reasoning),
                "saved": False,
            })
            return ""
        except (formats.TranscriptFormatError, authentications.CredentialError) as error:
            if cancel_check():
                finish_live_text(False, "cancelled")
                on_event({
                    "type": "response_cancelled",
                    "partial": bool(live_text_parts or live_reasoning),
                    "saved": False,
                })
                return ""
            # Local failures end this turn. A recovery hook must not replay
            # the request or send the conversation to another provider.
            finish_live_text(False, "error")
            kind = "credential_error" if isinstance(error, authentications.CredentialError) else "transcript_error"
            on_event({"type": kind, "error": error})
            return ""
        except (protocols.ProtocolError, model_requests.ApiError, OSError) as error:
            # None is the completed-turn branch; every caught exception
            # type maps to a failure event.
            failure = model_requests.failure_event(error)
            assert failure is not None
            if await recover_failure(failure):
                continue
            return ""
        except BaseException:
            finish_live_text(False, "cancelled" if cancel_check() else "error")
            raise
        if cancel_check():
            finish_live_text(False, "cancelled")
            on_event({
                "type": "response_cancelled",
                "partial": bool(live_text_parts or live_reasoning),
                "saved": False,
            })
            return ""
        elapsed = time.perf_counter() - request_start
        response_event = turn.to_event()
        tool_calls = formats.response_tool_calls(turn.items)
        refused = formats.turn_is_refusal(turn)
        # If dispatch is already ruled out, save the actual reason in the
        # same revision. There is no uncertain outcome to recover here.
        progress = [response_event]
        if tool_calls:
            reason = None
            if refused:
                reason = "Tool call not executed because the provider refused the turn."
            elif not turn.complete:
                reason = "Tool call not executed because the provider response was incomplete."
            elif loop_count >= max_loops:
                reason = f"Tool call not executed because Loki reached its {max_loops}-response autonomous loop limit."
            if reason:
                progress.extend(_missing_tool_result(call, reason) for call in tool_calls)
        if advertised_tools is not None:
            # Persist the exact declarations offered by this sampler.
            _remember_session_toolset(advertised_tools)
        if transcript_items is session.transcript_items:
            session.latest_usage_attribution = turn.usage_attribution
        if not append_progress(progress):
            finish_live_text(False, "error")
            return ""
        buffered_reasoning = thinking.traces == "on" and not (live_reasoning or live_text_parts)
        if thinking.traces == "on" and not buffered_reasoning:
            source = next((key[1] for key in live_reasoning if key[0] == "chat"), formats.reasoning_field(turn))
            for key, kind, text in formats.reasoning_segments(turn.items, source=source):
                delivered = live_reasoning.get(key, "")
                if text.startswith(delivered) and len(text) > len(delivered):
                    on_reasoning_delta(key, kind, text[len(delivered):])
        finish_live_text(turn.complete, None if turn.complete else "incomplete")
        if report_timing:
            on_event({
                "type": "response_timing",
                "elapsed": elapsed,
            })
        on_response(turn, response_event)
        for notice_code in formats.provider_notice_codes(turn):
            on_event({
                "type": "provider_notice",
                "code": notice_code,
            })

        buffered_answer_displayed = False
        if buffered_reasoning:
            for index, (item, thoughts) in enumerate(formats.response_display_items(turn, show_reasoning=True)):
                for key, kind, text in thoughts:
                    on_reasoning_delta(("buffered", index, key), kind, text)
                if item.get("type") == "message" and item.get("role") == "assistant":
                    text = formats.item_text(item)
                    if text:
                        close_reasoning(turn.complete)
                        on_event({"type": "assistant_message", "content": text})
                        buffered_answer_displayed = True
            close_reasoning(turn.complete)

        assistant_items = [
            item for item in turn.items
            if item.get("type") == "message" and item.get("role") == "assistant"
        ]
        assistant_text = "\n".join(
            text for text in (
                formats.item_text(item) for item in assistant_items)
            if text)
        if assistant_text and not live_text_parts and not buffered_answer_displayed:
            on_event({"type": "assistant_message", "content": assistant_text})

        if refused:
            on_event({"type": "response_refusal"})
            return assistant_text

        if not turn.complete:
            failure = model_requests.failure_event(turn)
            # None is the completed-turn branch; this response is incomplete.
            assert failure is not None
            if await recover_failure(failure, saved=True):
                continue
            return assistant_text

        if (turn.metadata.get("stop_reason") == "pause_turn"
                and not tool_calls):
            if loop_count >= max_loops:
                on_event({"type": "max_loops"})
                return await finish_settled(assistant_text)
            # Anthropic server tools require the paused assistant response to
            # be sent back unchanged in the next request. No synthetic user or
            # tool-result event belongs between the two provider responses.
            continue

        if turn.metadata.get("end_turn") is False and not tool_calls:
            if loop_count >= max_loops:
                on_event({"type": "max_loops"})
                return await finish_settled(assistant_text)
            # Responses-Lite can explicitly say that a completed response is
            # not the end of the logical turn.  Preserve the real response
            # boundary, then let the provider continue from that history
            # without inventing a user message or tool result.
            continue

        # Only a successful ordinary response can create automatic work. Never
        # infer it from status redraws, restored history, an overflow error or
        # a helper's usage. Remember the decision now: the first tool result
        # will make this observation stale before the next safe boundary.
        if (compaction_requests is not None and transcript_items is session.transcript_items
                and session.chat_log_path and compaction_context.config is not None
                and compaction_context.config.chat_provider.kind in protocols.SUPPORTED_PROTOCOLS
                and (not tool_calls or loop_count < max_loops)):
            snapshot = session.context_snapshot(live=True)
            if session.context_usage.automatic_due(snapshot, compaction_context.compaction_settings.auto_threshold_percent):
                automatic_at = snapshot.percentage

        if not turn.items:
            return await finish_settled("")
        if not assistant_items and not tool_calls:
            return await finish_settled("")

        if not tool_calls:
            return await finish_settled(assistant_text)

        if cancel_check():
            saved = cancel_remaining_tools()
            on_event({
                "type": "response_cancelled",
                "partial": bool(live_text_parts or live_reasoning),
                "saved": saved,
            })
            return assistant_text

        if loop_count >= max_loops:
            on_event({"type": "max_loops"})
            return await finish_settled(assistant_text)

        for tc in tool_calls:
            result, execution = await execute_tool_call_async(
                tc,
                allowed=allowed,
                extra_context=tool_loop_extra_context,
                on_event=on_event,
                hook_pipeline=hook_pipeline,
            )
            result_item = formats.tool_result_for_call(
                tc,
                result["content"],
                is_error=not result["ok"],
                execution=execution,
                process_output=result.get("process_output"),
            )
            saved = append_progress([result_item])
            if not result["ok"]:
                on_event({
                    "type": "tool_error",
                    "call_id": formats.tool_call_id(tc),
                    "result": result["content"],
                })
            event = {
                "type": "tool_result",
                "name": formats.tool_call_name(tc),
                "call_id": formats.tool_call_id(tc),
                "content": result["content"],
                "is_error": not result["ok"],
            }
            if "process_output" in result:
                event["process_output"] = copy.deepcopy(result["process_output"])
            on_event(event)
            if not saved:
                return ""
            if cancel_check():
                saved = cancel_remaining_tools()
                on_event({
                    "type": "response_cancelled",
                    "partial": False,
                    "saved": saved,
                })
                return assistant_text


def _purpose_config(purpose):
    session = current_session()
    routes = session.routes
    if not routes.source.named_connections:
        return session.runtime_config
    if purpose in routes.choices:
        return routes.effective_config(purpose, session.runtime_config)
    # Resolve lazily. Failed resolution must not leave a partial chain in
    # the session, and no global provider is changed for a helper request.
    staged = routes.copy()
    config = staged.effective_config(purpose, session.runtime_config)
    session.routes = staged
    remember_routes()
    return config


async def run_toolless_completion_async(
        transcript_items: list, cancel_check=None, recovery=None,
        reasoning_effort=_UNSET,
        thinking: model_requests.TurnThinkingSettings | None = None) -> str:
    # Tool helpers such as WebFetch may run inside an outer user turn, but
    # this completion is a distinct logical turn and therefore owns a
    # distinct routing token passed explicitly to the request path.
    codex_turn_state = model_requests.CodexTurnState()
    config = _purpose_config('webfetch')
    if config is not current_config():
        thinking = capture_turn_settings(config)
        reasoning_effort = thinking.effort
    elif thinking is None:
        thinking = capture_turn_settings()
    thinking = replace(thinking, traces="off")
    if reasoning_effort is _UNSET:
        reasoning_effort = thinking.effort
    kwargs = {}
    if recovery is not None:
        recovery.sampling(partial(_recovery_options, 'webfetch', current_session().routes, config, can_switch=True))
        kwargs['recovery'] = recovery
    if config is not current_config():
        kwargs['context'] = replace(_model_request_context(), config=config)
    if cancel_check is not None:
        kwargs['cancel_check'] = cancel_check
    # WebFetch's processing request is part of that tool operation. Returning
    # an exception's prose here would turn the failed request into page content;
    # let the existing outer tool exception boundary carry its failed status.
    turn = await async_chat_completion(
        transcript_items, tools=[], codex_turn_state=codex_turn_state,
        reasoning_effort=reasoning_effort, thinking=thinking, **kwargs)
    if isinstance(turn, formats.DecodedTurn) and turn.metadata.get("protocol") == google_subscriptions.PROTOCOL:
        if not turn.complete:
            raise protocols.ProtocolError(turn.metadata["stop_reason"])
        if formats.response_tool_calls(turn.items):
            raise protocols.ProtocolError("Google AI Ultra requested tools while reading the page")
    if not turn:
        return ""
    return "\n".join(
        text for text in (
            formats.item_text(item).strip()
            for item in turn.items
            if (item.get("type") == "message"
                and item.get("role") == "assistant"))
        if text)


def _format_subagent_result(agent_type: str, description: str, status: str,
                            exit_code: int | None, stdout: str, stderr: str) -> str:
    stdout_text = stdout.strip()
    stderr_text = stderr.strip()
    parts = [
        f"[{agent_type} subagent: {description or 'subagent task'}]",
        f"status: {status}",
    ]
    if exit_code is not None:
        parts.append(f"exit_code: {exit_code}")
    if stdout_text:
        parts.extend(["[stdout]", stdout_text])
    if stderr_text:
        parts.extend(["[stderr]", stderr_text])
    return "\n".join(parts)


def _subagent_env(reasoning_effort=_UNSET, *, environ=None, config=None,
                  thinking: model_requests.TurnThinkingSettings | None = None) -> dict:
    source_environ = os.environ if environ is None else environ
    # LOKI_DUMMY_TOOL_CALL makes the DUMMY provider emit a tool call instead of
    # text; a subagent that inherited it would emit the same call and recurse,
    # so it is the parent's test directive, never the subagent's.
    env = {
        name: value for name, value in source_environ.items()
        if not is_credential_name(name) and name != "LOKI_DUMMY_TOOL_CALL"
    }
    env.pop("LOKI_TURN_THINKING", None)
    env.pop("LOKI_REASONING_EFFORT", None)
    env.pop("LOKI_REASONING_TRACES", None)
    # Subagents receive only non-secret provider configuration. The request
    # credential travels through a fresh capability socket, never through
    # argv or the process environment.
    if config is None:
        config = current_config()
    if config is not None:
        if thinking is None:
            thinking = capture_turn_settings(config)
        if reasoning_effort is _UNSET:
            reasoning_effort = thinking.effort
        provider = config.chat_provider
        auth_spec = config.auth_spec
        env['LOKI_PROVIDER'] = provider.kind
        env['LOKI_API_BASE'] = provider.input_url
        env['LOKI_MODEL'] = config.model
        env.pop('LOKI_API_KEY', None)
        env['LOKI_STREAM'] = '1' if config.stream else '0'
        env['LOKI_PROMPT_CACHE'] = (
            '1' if provider.prompt_cache else '0')
        capabilities = config.reasoning_capabilities
        env["LOKI_TURN_THINKING"] = json.dumps({
            "connection": _thinking_connection(config),
            "input_modalities": sorted(provider.input_modalities),
            "settings": {"effort": reasoning_effort, "mode": thinking.mode,
                         "budget": thinking.budget, "retention": thinking.retention},
            "capabilities": capabilities.to_dict() if capabilities is not None else None,
        }, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
        profile = config.reasoning_effort_profile
        if provider.provider_id is not None:
            env['LOKI_PROVIDER_ID'] = provider.provider_id
        else:
            env.pop('LOKI_PROVIDER_ID', None)
        if profile is not None:
            env['LOKI_REASONING_EFFORT_PROFILE'] = json.dumps(
                profile.to_dict(),
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        else:
            env.pop('LOKI_REASONING_EFFORT_PROFILE', None)
        if reasoning_effort is not None:
            reasoning_effort = modelsdev.validate_reasoning_effort(
                reasoning_effort)
            if profile is None or not profile.supports(reasoning_effort):
                raise ValueError(
                    "cannot delegate an unsupported reasoning effort")
        if provider.openai_request_profile is not None:
            # This compact, non-secret request profile is process
            # configuration. Credentials still cross only the anonymous
            # capability socket. The full authenticated catalog record,
            # including application prompts, never enters the environment.
            env['LOKI_OPENAI_REQUEST_PROFILE'] = json.dumps(
                provider.openai_request_profile.to_dict(),
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
                sort_keys=True,
            )
        else:
            env.pop('LOKI_OPENAI_REQUEST_PROFILE', None)
        env.pop('LOKI_RESPONSES_LITE', None)
        env['LOKI_MAX_TOKENS'] = str(provider.max_tokens)
        if config.context_capacity is not None:
            env['LOKI_CONTEXT_WINDOW'] = str(config.context_capacity.tokens)
        else:
            env.pop('LOKI_CONTEXT_WINDOW', None)
        if provider.kind == protocols.ANTHROPIC_MESSAGES:
            env['LOKI_ANTHROPIC_VERSION'] = provider.headers[
                "anthropic-version"]
        else:
            env.pop('LOKI_ANTHROPIC_VERSION', None)
        if (auth_spec is not None
                and auth_spec.scheme == "custom"):
            env['LOKI_AUTH_HEADER'] = auth_spec.header_name
        else:
            env.pop('LOKI_AUTH_HEADER', None)
        if auth_spec is not None:
            # This is an identifier and policy, not a token. The child uses
            # it to request precisely this credential from its delegated
            # capability instead of inferring identity from absent env data.
            env['LOKI_CREDENTIAL_REF'] = (
                auth_spec.credential.encode())
            env['LOKI_AUTH_SCHEME'] = auth_spec.scheme
        else:
            env.pop('LOKI_CREDENTIAL_REF', None)
            env.pop('LOKI_AUTH_SCHEME', None)
        if provider.models_url:
            env['LOKI_MODELS_URL'] = provider.models_url
        else:
            env.pop('LOKI_MODELS_URL', None)
    return env


def delegated_turn_settings(credentials) -> model_requests.TurnThinkingSettings:
    """Import non-secret delegation data without importing request authority."""
    encoded = credentials.get("LOKI_TURN_THINKING")
    if not encoded:
        return replace(capture_turn_settings(), traces="off")
    envelope = json.loads(encoded)
    if not isinstance(envelope, dict) or set(envelope) != {
            "connection", "settings", "capabilities", "input_modalities"}:
        raise ValueError("invalid delegated thinking envelope")
    if envelope["connection"] != _thinking_connection():
        raise ValueError("delegated thinking settings do not match the connection")
    values = envelope["settings"]
    if not isinstance(values, dict) or set(values) != {"effort", "mode", "budget", "retention"}:
        raise ValueError("invalid delegated thinking settings")
    effort = values["effort"]
    profile = current_reasoning_effort_profile()
    if effort is not None:
        modelsdev.validate_reasoning_effort(effort)
        if profile is None or not profile.supports(effort):
            raise ValueError("delegated effort is not in the model's profile")
    if values["mode"] is not None and not isinstance(values["mode"], str):
        raise ValueError("delegated mode must be a string or null")
    config = current_config()
    provider = config.chat_provider
    provider.validate_thinking(config.model, effort, values["mode"], values["budget"], values["retention"])
    raw_capabilities = envelope["capabilities"]
    capabilities = (modelsdev.ReasoningCapabilities.from_dict(raw_capabilities)
                    if raw_capabilities is not None else None)
    # The endpoint, authentication recipe, and executable remain owned by the
    # established launch/capability protocol; only model hints are imported.
    apply_runtime_config(replace(
        config, reasoning_capabilities=capabilities,
        chat_provider=replace(
            provider, input_modalities=modelsdev.parse_input_modalities(envelope["input_modalities"]),
            reasoning_field=capabilities.interleaved_field if capabilities else None)))
    return model_requests.TurnThinkingSettings(
        effort=effort, mode=values["mode"], budget=values["budget"], retention=values["retention"], traces="off")


def _subagent_credential_refs(config):
    if config is None or config.auth_spec is None:
        return frozenset()
    return frozenset({config.auth_spec.credential})


def _format_started_background_job(job: jobs.Job, kind: str = "job") -> str:
    return "\n".join([
        f"Started background {kind} {job.id}",
        f"cwd: {job.cwd}",
        f"pid: {job.pid}",
        f"pgid: {job.pgid}",
        f"status: {job.status}",
        f"stdout: {job.stdout_path}",
        f"stderr: {job.stderr_path}",
    ])


def _subagent_argv(agent_type: str, prompt: str) -> list[str]:
    session = current_session()
    depth = session.subagent_depth
    if depth >= tool_contracts.MAX_SUBAGENT_DEPTH:
        raise ValueError(
            f"maximum subagent depth reached ({tool_contracts.MAX_SUBAGENT_DEPTH})")
    command = [sys.argv[0]]
    if (sys.platform == 'win32' and not getattr(sys, 'frozen', False)
            and not sys.argv[0].lower().endswith('.exe')):
        # CreateProcess cannot execute a Python source dispatcher directly.
        # An explicitly selected built dispatcher remains its own image, even
        # when its caller is source Python. Source dispatchers use this running
        # interpreter, never a PATH-selected Python or a different frontend.
        command.insert(0, sys.executable)
    return [
        *command,
        '--subagent',
        agent_type,
        *abstract_unix_launch_args(session.allow_abstract_unix),
        '--subagent-depth',
        str(depth + 1),
        '--root-conversation-id',
        session.root_conversation_id,
        '--prompt',
        prompt,
        '--shell-cwd',
        current_shell_cwd(),
    ]


async def run_agent_async(description: str, prompt: str, run_in_background: bool = False,
                          subagent_type: str = "Explore",
                          cancel_event: asyncio.Event | None = None,
                          reasoning_effort=_UNSET,
                          thinking: model_requests.TurnThinkingSettings | None = None) -> str:
    agent_type = subagent_type or "Explore"
    if not prompt:
        raise ValueError('prompt is required')
    if agent_type != 'Explore':
        raise ValueError(f"unknown subagent_type {agent_type!r} (only 'Explore' is supported)")
    argv = _subagent_argv(agent_type, prompt)
    config = _purpose_config('explore')
    if config is not current_config():
        thinking = capture_turn_settings(config)
        reasoning_effort = thinking.effort
    elif thinking is None:
        thinking = capture_turn_settings()
    manager = current_job_manager()
    environment = _subagent_env(reasoning_effort, thinking=thinking, config=config)
    references = _subagent_credential_refs(config)
    authority = current_session().credential_authority
    destinations = None
    if references:
        # The child uses this captured environment, not whatever
        # connection the parent may select after an await. Explore
        # only needs inference, never account/discovery authority.
        destinations = [config.chat_provider.chat_url]
    if run_in_background:
        job = await manager.run_background_exec(
            argv,
            description=description or 'subagent task',
            env=environment, cwd=os.getcwd(), session_owned=True,
            credential_refs=references, credential_authority=authority,
            credential_destinations=destinations, subagent=True)
        return _format_started_background_job(job, 'subagent')

    async with manager.run_exec(
            argv, description=description or 'subagent task',
            env=environment, cwd=os.getcwd(), cancel_event=cancel_event,
            session_owned=True, credential_refs=references, credential_authority=authority,
            credential_destinations=destinations, subagent=True) as execution:
        job, status, stdout, stderr = execution
        if status == 'cancelled':
            raise RuntimeError('subagent was cancelled by the user')
        limit = tool_contracts.BASH_MAX_OUTPUT_CHARS
        result = _format_subagent_result(
            agent_type, description, "completed", job.exit_code,
            process_outputs.preview(stdout, limit, tail=True),
            process_outputs.preview(stderr, limit, tail=True))
    if job.exit_code != 0:
        raise RuntimeError(f'subagent exited with code {job.exit_code}\n{result}')
    return result


def run_skill(skill: str, args: str | None = None) -> str:
    return skills.load(LOKI_CONFIG_DIR, skill, args)


async def run_webfetch_async(
        url: str, prompt: str,
        cancel_event: asyncio.Event | None = None, *, on_switch=None,
        reasoning_effort=_UNSET,
        thinking: model_requests.TurnThinkingSettings | None = None) -> str:
    # The web backend owns retrieval/presentation; this adapter supplies only
    # the distinct tool-less inference turn and the existing process cache.
    async def complete(messages, cancel_check=None):
        # Never refetch the URL during a model retry. Only a separately
        # configured helper opts in; it must not finish the parent's recovery.
        recovery = None
        if on_switch is not None and cancel_event is not None:
            _purpose_config('webfetch')
            routes = current_session().routes
            if routes.source.named_connections and routes.owner('webfetch') != routes.owner('main'):
                recovery = make_turn_recovery(cancel_event)
        while True:
            routes = current_session().routes
            try:
                return await run_toolless_completion_async(
                    messages, cancel_check=cancel_check, recovery=recovery,
                    reasoning_effort=reasoning_effort, thinking=thinking)
            except (protocols.ProtocolError, model_requests.ApiError, OSError) as error:
                if not _switch_helper('webfetch', routes, recovery, error, on_switch):
                    raise

    return await web_tools.run_webfetch_async(
        url, prompt, cache=_webfetch_cache, complete=complete,
        cancel_event=cancel_event)


TOOL_HANDLERS = {
    "Read": {
        "handler": _handle_read,
        "explore": True,
    },
    "Write": {"handler": _handle_write},
    "Edit": {"handler": _handle_edit},
    "Bash": {"async_handler": _handle_bash_async},
    "Jobs": {"handler": _handle_jobs, "explore": True},
    "JobStatus": {"handler": _handle_job_status, "explore": True},
    "JobStop": {"handler": _handle_job_stop},
    "Glob": {
        "async_handler": _handle_glob_async,
        "explore": True,
    },
    "Grep": {
        "async_handler": _handle_grep_async,
        "explore": True,
    },
    "TodoRead": {"handler": _handle_todoread, "explore": True},
    "TodoWrite": {"handler": _handle_todowrite, "plan": True},
    "Agent": {
        "async_handler": _handle_agent_async,
        "explore": True,
    },
    "Skill": {"handler": _handle_skill, "explore": True},
    "WebFetch": {"async_handler": _handle_webfetch_async, "explore": True},
    "WebSearch": {"async_handler": _handle_websearch_async, "explore": True},
    # Clarification does not modify workspace state, so it is safe in Explore
    # mode and question-guarded turns. Interactive callers still need a callback.
    tool_contracts.ASK_TOOL_NAME: {"async_handler": _handle_ask_async, "explore": True},
}
TOOL_REGISTRY = _build_tool_registry(tool_contracts.TOOLS, TOOL_HANDLERS)
TOOLS = [spec["definition"] for spec in TOOL_REGISTRY.values()]
EXPLORE_TOOLS = {
    name for name, spec in TOOL_REGISTRY.items() if spec["explore"]}
PLAN_TOOLS = EXPLORE_TOOLS | {
    name for name, spec in TOOL_REGISTRY.items() if spec.get("plan")}
TOOL_HOOK_PIPELINE = tool_runtime.ToolHookPipeline()


def _recovery_options(purpose, routes, config, *, can_switch):
    owner = routes.owner(purpose)
    facts = {'purpose': purpose, 'connection': routes.choices.get(owner),
             'model': config.model if config else None,
             'provider': config.chat_provider.provider_id if config else None}
    if not can_switch:
        return facts, None
    return facts, routes.fallback(purpose, current_config())


def _switch_helper(purpose, routes, recovery, error, on_switch):
    if recovery is None or recovery.pending_fallback is None:
        return False
    session = current_session()
    if (recovery.cancel_event.is_set() or not session.active or session.routes is not routes
            or routes.owner(purpose) == routes.owner('main')):
        return False
    staged = recovery.pending_fallback
    target = staged.effective_config(purpose, session.runtime_config)
    if purpose == 'compaction':
        validate_checkpoint_connection(target, session.transcript_items)
    capture_turn_settings(target)
    publish_routes(staged)
    recovery.switched()
    notice = _switch_event(purpose, routes, staged, model_requests.failure_event(error))
    if on_switch is not None:
        on_switch(notice)
    else:
        session.report(notice['text'], severity='info')
    return True


def _switch_event(purpose, before, after, failure):
    reason = recoveries.failure_fields(failure)
    code = reason.get('error_category') or reason.get('http_status') or reason['error_type']
    previous = before.choices.get(before.owner(purpose))
    detail = after.status(purpose, current_config())
    message = f'{purpose}: switched from {previous} to {detail} ({code}).'
    return {'type': 'model_switch', 'text': message}


def report_turn_notice(event, report):
    """Only live, advisory events. Turn failures and tool results have their own outcomes."""
    kind = event.get('type')
    if kind == 'model_switch':
        report(event['text'], severity='info')
    elif kind == 'provider_notice':
        text = formats.provider_notice_text(event.get('code'))
        if text:
            report('Provider notice:', text, severity='info')
    elif kind == 'reasoning_end' and not event.get('complete', True):
        report('thinking output incomplete; partial transport output not saved', severity='warning')
    elif kind == 'tool_input_repaired':
        details = "\n".join(f"{repair['display_path']!r}: {repair['rule'].replace('_', ' ')}"
                            for repair in event['repairs'])
        report(f"Repaired Tool Input: {event['name']!r}", details, severity='info')


def make_turn_recovery(cancel_event):
    """Select policy once for a terminal/ACP turn, not inside each retry.

    The bound pipeline supplies external commands; TurnRecovery supplies the
    shared state lent to model_requests and the tool loop. Headless/subagent
    callers do not opt in. This factory supplies the turn's shell context to
    the existing hook runner without changing its command or cwd policy.
    """
    pipeline = TOOL_HOOK_PIPELINE
    if not pipeline.turn_error_hooks:
        return None

    async def policy(payload, *, cancel_event):
        return await pipeline.recover_turn(
            {**payload, "cwd": current_shell_cwd()}, cancel_event=cancel_event)

    return recoveries.TurnRecovery(policy, cancel_event, report=current_session().report)


async def run_turn_end_hooks_async(events, text="", *, error=None):
    """Notify user-facing turn hooks after the model/tool loop has stopped."""
    pipeline = TOOL_HOOK_PIPELINE
    if not pipeline.turn_end_hooks or not current_session().active:
        return
    # Compaction failure is final notification input, never retry eligibility.
    error_kinds = recoveries.MODEL_FAILURE_TYPES | {"transcript_error", "credential_error"}
    failure = next((event for event in events
                    if event.get("type") in error_kinds or compactions.fails_turn(event)), None)
    kinds = {event.get("type") for event in events}
    if error is not None or failure is not None:
        reason = "error"
    elif "response_cancelled" in kinds:
        reason = "cancelled"
    elif "max_loops" in kinds:
        reason = "max_loops"
    else:
        reason = "completed"
    payload = {
        "event": "turn_end",
        "reason": reason,
        "cwd": current_shell_cwd(),
        "text": text,
    }
    if error is not None:
        payload["error_type"] = type(error).__name__
        payload["error_message"] = diagnostics.exception_text(error)
    elif failure is not None:
        payload.update(recoveries.failure_fields(failure))
    await pipeline.finish_turn(payload)


def configure_tool_hook_pipeline(configuration, stderr_reporter=diagnostics.report):
    """Install one config snapshot with this Session's launch capability.

    The creator captures the retained state owner and sanctioned bootstrap,
    not hook input. It rechecks active ownership before launch/publication, so
    configuration loading cannot bypass runtime revocation or isolation.
    """
    global TOOL_HOOK_PIPELINE
    TOOL_HOOK_PIPELINE = tool_runtime.build_hook_pipeline(
        configuration.hooks, create_exec=_tool_process_creator(), stderr_reporter=stderr_reporter)


def _model_request_context():
    session = current_session()
    return model_requests.RequestContext(
        config=session.runtime_config,
        credential_authority=session.credential_authority,
        conversation_id=session.conversation_id,
        root_conversation_id=session.root_conversation_id,
        response_headers=session.response_headers,
        compaction_settings=session.compaction_settings)


async def async_provider_request(
        method: str, request_url: str, payload=None,
        request_headers: dict | None = None, report_errors: bool = False,
        show_timing: bool = False, cancel_check=None,
        codex_turn_state=None, opencode_session_id=None) -> protocols.ProviderResponse:
    return await model_requests.async_provider_request(
        method, request_url, payload, request_headers=request_headers,
        report_errors=report_errors, show_timing=show_timing, cancel_check=cancel_check,
        codex_turn_state=codex_turn_state, opencode_session_id=opencode_session_id,
        context=_model_request_context())


async def async_chat_stream_request(
        request_url: str, payload, request_headers: dict | None = None,
        on_text_delta=None, cancel_check=None,
        report_errors: bool = False, show_timing: bool = False,
        codex_turn_state=None, opencode_session_id=None,
        on_reasoning_delta=None) -> protocols.ProviderResponse:
    return await model_requests.async_chat_stream_request(
        request_url, payload, request_headers=request_headers,
        on_text_delta=on_text_delta, cancel_check=cancel_check,
        report_errors=report_errors, show_timing=show_timing,
        codex_turn_state=codex_turn_state, opencode_session_id=opencode_session_id,
        on_reasoning_delta=on_reasoning_delta, context=_model_request_context())


async def async_chat_completion(
        transcript_items: list, tools=TOOLS, report_errors: bool = False,
        show_timing: bool = False, on_text_delta=None, on_reasoning_delta=None,
        cancel_check=None, codex_turn_state=None, reasoning_effort=_UNSET,
        thinking: model_requests.TurnThinkingSettings | None = None,
        recovery: recoveries.TurnRecovery | None = None, *, context=None) -> formats.DecodedTurn:
    # This facade supplies session authority/settings, not another retry owner.
    # Preserve the frontend's TurnRecovery identity through model_requests;
    # it must remain the object also borrowed by run_tool_loop_async.
    if cancel_check and cancel_check():
        raise recoveries.Cancelled()
    if context is None:
        context = _model_request_context()
    if context.config is None:
        return formats.DecodedTurn([])
    # Innermost default: a caller that owns a logical turn passes its
    # captured snapshot; a direct call captures one here.
    if thinking is None:
        thinking = capture_turn_settings()
    if reasoning_effort is _UNSET:
        reasoning_effort = thinking.effort
    elif reasoning_effort is not None:
        reasoning_effort = modelsdev.validate_reasoning_effort(reasoning_effort)
    return await model_requests.async_chat_completion(
        transcript_items, tools, report_errors=report_errors, show_timing=show_timing,
        on_text_delta=on_text_delta, on_reasoning_delta=on_reasoning_delta,
        cancel_check=cancel_check, codex_turn_state=codex_turn_state,
        reasoning_effort=reasoning_effort, thinking=thinking, context=context,
        recovery=recovery)


def _status_api_base() -> str:
    configured_url = ""
    if current_config():
        configured_url = current_config().chat_provider.input_url

    if not configured_url:
        return "not configured"
    parsed = urllib.parse.urlparse(configured_url)
    if not parsed.netloc:
        return configured_url
    host = parsed.hostname or parsed.netloc.rsplit("@", 1)[-1]
    if parsed.port is not None:
        host = f"{host}:{parsed.port}"
    path = parsed.path.rstrip("/")
    for suffix in [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/messages",
        "/messages",
        "/v1/responses",
        "/responses",
        "/v1",
    ]:
        if path.endswith(suffix):
            path = path[:-len(suffix)].rstrip("/")
            break
    return host + path


async def load_models_async(diagnostic_writer=None):
    """Fetch the active provider's /models listing; [] when unavailable."""
    if not current_config():
        return [current_model()] if current_model() else []

    model_urls = getattr(
        current_config().chat_provider, "model_urls", None) or (
            [current_config().chat_provider.models_url]
            if current_config().chat_provider.models_url else [])
    if not model_urls:
        return [current_model()] if current_model() else []
    errors = []
    for models_url in model_urls:
        try:
            response = await async_provider_request(
                "GET",
                models_url,
                request_headers=current_config().chat_provider.headers,
                report_errors=True,
            )
        except model_requests.ApiError as e:
            errors.append(model_requests.format_error(e))
            continue
        except OSError as e:
            errors.append(f"API Error for <{models_url}>: {diagnostics.exception_text(e)}")
            continue
        except (json.JSONDecodeError, protocols.ProtocolError) as e:
            # Some providers (e.g. Z.AI's /paas/v4 base) don't expose a /models
            # endpoint at all -- the response is an HTML error page or empty.
            # Treat as "couldn't load" rather than crashing the picker.
            message = e.msg if isinstance(e, json.JSONDecodeError) else str(e)
            errors.append(
                f"Model list at <{models_url}> was not JSON: {message}")
            continue
        loaded = current_config().chat_provider.parse_model_ids(
            response.payload)
        if loaded:
            return loaded

    if errors and diagnostic_writer is not None:
        diagnostic_writer("\n".join(errors))
    return [current_model()] if current_model() else []

# models = ['hy3-preview', 'glm-5.2', 'glm-5.1', 'kimi-k2.7', 'kimi-k2.6', 'deepseek-v4-pro', 'deepseek-v4-flash', 'mimo-v2.5', 'mimo-v2.5-pro']


# Agent mode, cycled by Shift-Tab: "explore" (read-only), "plan", "edit".
# Takes effect for the next turn; it does not cancel the current turn.
MODE_CYCLE_ORDER = ["normal", "explore", "plan", "edit"]


def cycle_agent_mode() -> str:
    session = current_session()
    i = MODE_CYCLE_ORDER.index(session.agent_mode)
    session.agent_mode = MODE_CYCLE_ORDER[(i + 1) % len(MODE_CYCLE_ORDER)]
    return session.agent_mode


def initial_transcript_items():
    instructions = prompts.load_system_prompt()
    items = [formats.instruction_item(instructions)] if instructions else []
    items.append(formats.instruction_item(
        f"Current date: {time.strftime('%Y-%m-%d')}. "
        f"Current shell cwd: {current_shell_cwd()}. "
        "Relative tool paths resolve against this directory; Bash commands start here. "
        "Loki's process cwd is fixed and does not change."
    ))
    return items


def _remember_session_toolset(tools):
    snapshot = copy.deepcopy(tools or [])
    for existing in current_toolsets():
        if existing == snapshot:
            return
    current_toolsets().append(snapshot)


def user_prompt_history(items):
    return formats.user_prompt_history(items)


def record_shell_cwd_instruction():
    current_transcript().append(formats.instruction_item(
        f"Current shell cwd changed to: {current_shell_cwd()}. "
        "Relative tool paths now resolve against this directory; Bash commands now start here. "
        "Loki's process cwd is unchanged."
    ))
    mark_chat_log_dirty()


def change_shell_cwd_from_text(arg_text: str) -> str:
    target = _parse_cd_arg_text(arg_text)
    # Only the slash command interprets shortcuts. Startup arguments and
    # saved directories must look up the supplied name, even if it is '-'.
    if not target:
        target = paths.home_directory()
    elif target == "-":
        target = current_session().previous_shell_cwd
    try:
        change_shell_cwd(target)
    except (FileNotFoundError, NotADirectoryError) as error:
        raise ValueError(f"no such directory: {error}") from error
    record_shell_cwd_instruction()
    return current_shell_cwd()


def _parse_cd_arg_text(arg_text: str) -> str:
    """The directory operand: the text as given, with one quote layer removed.

    The callers already pass everything after the command name, so this is one
    literal path, not a shell word list.  It used to be ``shlex.split``, which
    tokenises in POSIX mode, where a backslash escapes the next character: it
    ate every separator of a Windows path, so ``/cd D:\\a\\b`` stat'd
    ``D:ab``.  Nothing here may interpret escaping or split on whitespace; the
    only affordance kept is one layer of matching surrounding quotes, for a
    path typed with spaces out of habit.
    """
    target = arg_text.strip()
    if (len(target) >= 2 and target[0] == target[-1]
            and target[0] in ["'", '"']):
        target = target[1:-1]
    return target


def chat_log_filename(chat_id: str) -> str:
    return savefiles.chat_log_filename(chat_id)


def chat_log_directory() -> str:
    # Terminal allocation, picker and saved-ID lookup share this one derivation.
    # The former import-time process-cwd constant was unrelated to the selected
    # workspace on Windows. Derive from its session owner, never saved metadata
    # or current shell_cwd; keep the supplied workspace lookup key unchanged.
    return paths.chat_log_dir_for(current_session().workspace_cwd)


def new_chat_log_path() -> str:
    return savefiles.new_chat_log_path(chat_log_directory())


def resolve_chat_log_path(resume_arg: str) -> str:
    return savefiles.resolve_chat_log_path(
        resume_arg, STARTUP_CWD, chat_log_directory(), _resolve_path)


def new_chat_log(filename):
    # Selecting a conversation changes memory, not the filesystem. Publication
    # creates storage when a save is actually requested; the selected operation
    # pathname remains unchanged, independently of its provider partition label.
    session = current_session()
    session.conversation_id = conversation_id_for_path(filename)
    session.file_observations.clear()
    session.transcript_items = initial_transcript_items()
    session.latest_usage_attribution = None
    session.session_todos = []
    session.session_toolsets = []
    session.last_instructed_agent_mode = None
    session.reasoning_effort_preference = None
    session.thinking_mode = None
    session.thinking_budget = None
    session.reasoning_retention = "default"
    session.reasoning_traces = "off"
    session.chat_log_path = filename
    session.chat_log_revision = None
    session.session_state = {"shell_cwd": session.shell_cwd}
    descriptor = active_connection_descriptor()
    if descriptor is not None:
        # Hybrid persistence rule: an explicit connection belongs to a new
        # chat, but does not implicitly replace a resumed chat's connection.
        session.session_state["connection"] = descriptor.to_dict()
    session.chat_log_dirty = True


def _missing_tool_result(call, reason, *, interrupted=False):
    # Bash diagnostics are not stdout. Otherwise terminal replay hides the
    # warning as legacy combined output. ACP uses status to show the warning
    # in its title-only replay without guessing from text or claiming execution.
    output = None
    if formats.tool_call_name(call) == "Bash":
        output = process_outputs.ProcessOutput(reason, "", "").to_dict()
    return formats.tool_result_for_call(
        call, reason, is_error=True, process_output=output,
        execution={"status": "interrupted"} if interrupted else None)


def _interrupted_tool_results(events, *, restored=False):
    """Close open calls for recovery, not for the running model.

    Dispatch is serial. Only the first missing result can belong to a tool
    which started: append_progress publishes its result before the next call.
    Older settings saves could precede several executions with no more writes.
    Some providers carry just the text, not is_error. Explain the uncertainty
    there too; saved arguments must never become work to resume.
    """
    return [_missing_tool_result(
        call, "Turn interrupted. The tool may have run. Check its effects before retrying."
        if restored or index == 0 else "Tool call not executed because the turn was interrupted.",
        interrupted=True)
        for index, call in enumerate(formats.pending_tool_calls(events))]


def settle_interrupted_tools(*, restored=False):
    # Only after the turn has unwound (or on restore) can the live history
    # adopt the same errors as a recovery snapshot. No later result can arrive.
    archive = current_transcript()
    results = _interrupted_tool_results(archive, restored=restored)
    if results:
        archive.extend(results)
        mark_chat_log_dirty()


def save_chat_log(*, events=None, session_state=None, on_published=None):
    """Publish ordinary history or a candidate without temporary installation.

    ACP insertion changes only saved state, not the live model input. Its
    later consumption changes both together. Install neither before rename:
    a failed insertion must not leak into a later unrelated save.

    Ordinary autosaves and explicit candidates both use the session's last
    loaded/published revision. Atomic rename alone could let either overwrite
    another session's newer save. A conflict preserves the current disk file
    and unsaved RAM state; explicit callers get the error as their outcome.
    At rename, install the revision and prepared selection synchronously. A
    subsequent I/O cleanup error is a warning, not a failed save or rollback.
    This does not add a power-loss durability guarantee.
    """
    session = current_session()

    candidate = events is not None or session_state is not None
    if session.chat_log_path is None:
        if candidate:
            raise compactions.CompactionError("Select a saved conversation before compacting context.")
        return False
    if not candidate and not session.chat_log_dirty:
        return False

    state = dict(session.session_state if session_state is None else session_state)
    saved_connection = state.get("connection")
    if isinstance(saved_connection, dict) and "api_url" in saved_connection:
        saved_connection = dict(saved_connection)
        saved_connection.pop("api_url")
        state["connection"] = saved_connection
    state["shell_cwd"] = session.shell_cwd
    if session.last_instructed_agent_mode is None:
        state.pop("last_instructed_agent_mode", None)
    else:
        state["last_instructed_agent_mode"] = session.last_instructed_agent_mode
    if session.reasoning_effort_preference is None:
        state.pop("reasoning_effort", None)
    else:
        state["reasoning_effort"] = (
            session.reasoning_effort_preference)
    state["thinking_traces"] = session.reasoning_traces
    state["reasoning_retention"] = session.reasoning_retention
    for name in ["thinking_mode", "thinking_budget"]:
        value = getattr(session, name)
        if value is None:
            state.pop(name, None)
        else:
            state[name] = value
    # Even a settings change can publish while a tool is waiting for input.
    # Complete the disk copy only. The next revision replaces these errors
    # with actual outcomes; inference and compaction never see them in flight.
    archive = session.transcript_items if events is None else events
    interrupted = _interrupted_tool_results(archive)
    content = savefiles.serialize_chat_log(
        archive + interrupted if interrupted else archive,
        session.session_todos,
        state,
        toolsets=session.session_toolsets,
    )

    revision = hashlib.sha256(content.encode('utf-8')).digest()
    committed = False

    def published():
        nonlocal committed
        session.session_state = state
        session.chat_log_revision = revision
        session.chat_log_dirty = False
        if on_published is not None:
            on_published()
        committed = True

    try:
        files.atomic_write_text(session.chat_log_path, content, on_published=published,
                                write_guard=partial(savefiles.guard_chat_log_revision, session.chat_log_revision))
    except OSError as error:
        if committed:
            session.report('Conversation saved, but cleanup failed:',
                           diagnostics.exception_text(error), severity='warning')
        elif not candidate and isinstance(error, savefiles.ChatLogConflict):
            session.report('Conversation not saved:', f'{error}.')
            return False
        else:
            raise
    return True


async def compact_context_async(*, cancel_event, thinking=None, allowed=None, allow_ask=False,
                                context=None, tools=None, codex_turn_state=None, on_start=None, recovery=None,
                                automatic=False, on_switch=None):
    """Shared operation; the existing turn/idle task retains execution.

    Ordinary tool turns append responses before dispatch and ordinary clean saves
    may skip: neither can commit a checkpoint candidate safely. Capture identity,
    a private active-window/config snapshot and borrowed request authority before
    awaits. The canonical archive is append-only while this frontend-owned operation
    runs; identity/length and selected-window equality detect replacement/appends or
    active edits. Configuration equality also catches in-place model/profile edits.
    A lease refresh is NOT a conversation change. Recheck after policy and before
    commit; stale/closed/cancelled operations cannot install their candidate.

    Publish existing history first, even when clean, to reject an unsaveable session
    before billing rather than trusting a pathname/access precheck. PreCompact runs
    once per target, outside prepared request retries. Active turns lend their
    existing recovery object/counter only to that request; idle commands and
    post-turn tails have no turn policy to borrow. PostCompact checks the final
    result once, after all retries and switches. Neither hook's filesystem effects
    can be rolled back. All candidate state stays local across hook/request
    awaits. Immediately after final checks, save the explicit candidate
    and install its record in the EXISTING archive at the writer's publication
    notification, before cleanup can fail. That is cancellation's commit boundary:
    a later cancellation cannot relabel success or undo publication. Preserve todos,
    cwd, jobs, staged input, file observations (except declared hook effects), model,
    conversation identity and current preferences; reset/resume helpers would not.
    """
    if not isinstance(cancel_event, asyncio.Event):
        raise TypeError("cancel_event must be an asyncio.Event")
    if recovery is not None and recovery.cancel_event is not cancel_event:
        raise ValueError("recovery and compaction must share the owning turn event")
    session = current_session()
    if cancel_event.is_set() or not session.active:
        raise recoveries.Cancelled()
    archive = session.transcript_items
    length = len(archive)
    active = copy.deepcopy(formats.active_events(archive))
    formats.validate_replacement(active)
    # An idle startup already contains instructions. Adding a checkpoint when
    # nothing can be omitted only breaks the first mode announcement's prefix.
    # A running caller reaches here only after its whole current batch settles.
    original_config = session.runtime_config
    if context is None:
        context = replace(_model_request_context(), config=copy.deepcopy(original_config))
    operation = compactions.operation(context, active)
    if operation is None:
        return "Nothing to compact."
    path = session.chat_log_path
    if not isinstance(path, str) or not path:
        raise compactions.CompactionError("Select a saved conversation before compacting context.")
    identity = context.conversation_id
    authority = context.credential_authority
    pipeline = TOOL_HOOK_PIPELINE
    thinking = thinking if thinking is not None else capture_turn_settings()
    # Native checkpoints never leave their origin. For text only, borrow a
    # distinct inference context without changing the owner of the archive.
    summary_context = context
    summary_thinking = thinking
    if operation == 'client_summary':
        try:
            target = _purpose_config('compaction')
            if target is not original_config:
                validate_checkpoint_connection(target, active)
                summary_context = replace(context, config=copy.deepcopy(target))
                summary_thinking = capture_turn_settings(target)
                codex_turn_state = model_requests.CodexTurnState()
        except ValueError as error:
            raise compactions.CompactionError(str(error)) from error
    routes = session.routes
    if tools is None:
        registry = _capture_tool_registry(session, allowed, get_tool_loop_extra_context(active)["inhibit_edits"])
        tools = offered_tools(allowed, allow_ask=allow_ask, registry=registry)
    tools = copy.deepcopy(tools)
    if codex_turn_state is None:
        codex_turn_state = model_requests.CodexTurnState()
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("Context compaction requires an owning task.")

    def cancelled():
        return cancel_event.is_set() or not session.active or bool(task.cancelling())

    def recheck():
        if cancelled():
            raise recoveries.Cancelled()
        if (current_session() is not session or session.conversation_id != identity
                or session.chat_log_path != path or session.transcript_items is not archive or len(archive) != length
                or session.runtime_config is not original_config or original_config != context.config
                or session.routes is not routes
                or (summary_context is not context and target != summary_context.config)
                or session.compaction_settings != context.compaction_settings
                or session.credential_authority is not authority or formats.active_events(archive) != active):
            raise compactions.CompactionError("The conversation or selected model changed; context was not compacted.")

    recheck()
    compaction_id = on_start() if on_start is not None else None
    if not save_chat_log(events=archive):
        raise compactions.CompactionError("The conversation could not be saved; context was not compacted.")

    def hook_input(phase):
        # Preserve the log's opaque key AND its lookup context: a configured
        # hook cwd need not be Loki's fixed process cwd. Do not absolutize it.
        return {"event": phase, "operation": operation, "conversation_id": identity,
                "trigger": "automatic" if automatic else "manual",
                "chat_log_path": path, "chat_log_cwd": STARTUP_CWD,
                "model": summary_context.config.model, "provider": summary_context.config.chat_provider.provider_id}

    async def admit_target():
        await pipeline.prepare_compaction(
            hook_input("pre_compact"), cancel_event=cancel_event, file_observations=session.file_observations)
        recheck()
        if recovery is not None:
            recovery.sampling(partial(_recovery_options, 'compaction', routes, summary_context.config, can_switch=operation == "client_summary"))

    await admit_target()
    if operation == "remote_v2":
        checkpoint = await compactions.request_v2(
            context, active, tools, thinking, cancelled, codex_turn_state=codex_turn_state, recovery=recovery)
        window = compactions.build_v2_window(active, checkpoint, compaction_id=compaction_id)
        # Validate checkpoint provenance against the selected wire profile.
        context.config.chat_provider.streaming_chat_payload(window, tools, context.config.model)
    else:
        # The text producer checks both projections while measuring progress.
        while True:
            try:
                window = await compactions.request_summary(
                    context, active, tools, thinking, cancelled, codex_turn_state=codex_turn_state, recovery=recovery,
                    compaction_id=compaction_id, recheck=recheck, summary_context=summary_context,
                    summary_thinking=summary_thinking)
                break
            except (protocols.ProtocolError, model_requests.ApiError, OSError) as error:
                recheck()
                if not _switch_helper('compaction', routes, recovery, error, on_switch):
                    raise
                # A switch is a new projection, not replay of the approved
                # body. Recheck the new target before sending any history.
                routes = session.routes
                target = routes.effective_config('compaction', original_config)
                summary_context = replace(context, config=copy.deepcopy(target))
                summary_thinking = capture_turn_settings(target)
                codex_turn_state = model_requests.CodexTurnState()
                await admit_target()
    record = formats.context_replace_event(window)
    summary = formats.CompactionSummary.from_window(record["events"])
    notices = []
    if pipeline.post_compact_hooks:
        payload = hook_input("post_compact")
        payload["compaction_id"] = compaction_id
        payload["summary"] = None if summary is None else {
            "text": summary.text, "prompt": summary.prompt, "submitted": summary.submitted, "total": summary.total}
        notices = await pipeline.finish_compaction(
            payload, cancel_event=cancel_event, file_observations=session.file_observations,
            recheck=recheck, report=session.report)
    candidate = archive + [record]
    recheck()

    def install():
        archive.append(record)
        session.latest_usage_attribution = None
        session.context_snapshot(live=True)
        session.context_usage.compaction_finished(automatic=automatic, published=True)

    if not save_chat_log(events=candidate, on_published=install):
        raise compactions.CompactionError("The compacted context could not be saved; previous context remains active.")
    for hook_id, message in notices:
        session.report(f"post_compact.{hook_id}:", message, severity="info")
    return summary or "Context compacted. Earlier messages remain in the transcript."


def mark_chat_log_dirty():
    session = current_session()
    if session.chat_log_path is not None:
        session.chat_log_dirty = True


def load_chat_log(filename, loaded=None, *, apply_shell_cwd=True):
    """Load a saved conversation's state; rendering is the caller's job."""
    if loaded is None:
        loaded = savefiles.read_chat_log_snapshot(filename)
    current_session().replace_transcript(
        loaded.events, loaded.todos, loaded.toolsets, loaded.state, filename, revision=loaded.revision)
    load_session_state(loaded.state, apply_shell_cwd=apply_shell_cwd)
    # A previous mid-turn save may still end in unanswered calls. Close
    # those before replay or another user message, not by running the tools.
    # Opening the log does not authorize a write; keep its revision guard.
    settle_interrupted_tools(restored=True)


def load_session_state(state: dict, *, apply_shell_cwd=True):
    session = current_session()
    # This describes an instruction already recorded in the transcript, not
    # the operating mode to activate or a server acknowledgement.
    session.last_instructed_agent_mode = None
    if "last_instructed_agent_mode" in state:
        mode = state["last_instructed_agent_mode"]
        if isinstance(mode, str) and mode in MODE_CYCLE_ORDER:
            session.last_instructed_agent_mode = mode
        else:
            session.report("Warning: invalid saved last_instructed_agent_mode; "
                           "the next user turn will announce the current mode.", severity='warning')
    session.reasoning_effort_preference = (
        reasoning_effort_from_session_state(state))
    # Saved chat logs are untrusted input: each thinking control is
    # validated before it can influence a request.
    traces = state.get("thinking_traces", "off")
    if traces not in ["off", "on"]:
        raise ValueError("invalid saved thinking traces")
    retention = state.get("reasoning_retention", "default")
    if retention not in ["default", "preserve"]:
        raise ValueError("invalid saved thinking retention")
    mode = state.get("thinking_mode")
    if mode is not None and mode not in [
            "on", "off", "manual", "adaptive", "between-tools"]:
        raise ValueError("invalid saved thinking mode")
    budget = state.get("thinking_budget")
    if budget is not None and (
            not isinstance(budget, int)
            or isinstance(budget, bool) or budget < 0):
        raise ValueError("invalid saved thinking budget")
    session.reasoning_traces = traces
    session.reasoning_retention = retention
    session.thinking_mode = mode
    session.thinking_budget = budget
    if not apply_shell_cwd:
        # An explicit launch working directory outranks state restored from a
        # file; the caller decides that precedence, and this function must not
        # silently override it.
        return
    loaded_shell_cwd = state.get("shell_cwd")
    if not isinstance(loaded_shell_cwd, str) or not loaded_shell_cwd:
        return
    try:
        change_shell_cwd(loaded_shell_cwd)
    except FileNotFoundError:
        session.report('Warning: saved cwd no longer exists:', repr(loaded_shell_cwd), severity='warning')


def reasoning_effort_from_session_state(state: dict) -> str | None:
    if "reasoning_effort" not in state:
        return None
    try:
        return modelsdev.validate_reasoning_effort(
            state["reasoning_effort"], "saved reasoning effort")
    except ValueError as error:
        raise ValueError(f"invalid saved reasoning effort: {error}") from error


def connection_from_session_state(state: dict) -> ConnectionDescriptor | None:
    if "connection" not in state:
        return None
    return ConnectionDescriptor.from_dict(state["connection"])


def set_session_connection(descriptor: ConnectionDescriptor):
    current_state()["connection"] = descriptor.to_dict()
    mark_chat_log_dirty()


def remember_routes(*, manual=False):
    session = current_session()
    if manual:
        session.routes.manual_main()
    snapshot = session.routes.snapshot()
    if snapshot is None:
        session.session_state.pop('model_selections', None)
    else:
        session.session_state['model_selections'] = snapshot
    mark_chat_log_dirty()


def publish_routes(routes: selections.Routes):
    """Publish a staged change only after validation and successful save.

    Also recalculate main when it inherits the changed auxiliary selection.
    No request, credential or approval is suspended across the commit.
    """
    session = current_session()
    main = routes.effective_config('main') if 'main' in routes.choices else session.runtime_config
    state = dict(session.session_state)
    if main is not session.runtime_config:
        validate_checkpoint_connection(main, session.transcript_items)
        state['connection'] = connections.connection_descriptor_from_config(main).to_dict()
    snapshot = routes.snapshot()
    if snapshot is None:
        state.pop('model_selections', None)
    else:
        state['model_selections'] = snapshot

    def install():
        session.routes = routes
        if main is not session.runtime_config:
            session.runtime_config = main
            session.latest_usage_attribution = None
            session.context_snapshot(live=True)

    if session.chat_log_path is None:
        install()
    else:
        save_chat_log(session_state=state, on_published=install)


def select_connection(purpose, name):
    routes = current_session().routes.copy()
    routes.select(purpose, name, current_config())
    publish_routes(routes)
