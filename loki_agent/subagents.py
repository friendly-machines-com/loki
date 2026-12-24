"""Headless execution of Loki's internal read-only subagents.

The user-facing executables decide whether ``--subagent`` selects this module.
That keeps executable identity at the process boundary: a terminal-owned
subagent is launched through ``loki.py`` and an ACP-owned subagent through
``loki-acp``.  Neither entry point redirects into the other's frontend.
"""

from __future__ import annotations

import asyncio
from contextlib import ExitStack
import getopt
import sys
import uuid
from dataclasses import dataclass

from . import authentications, connections, model_requests
from . import tool_contracts
from . import credential_capabilities
from . import credential_runtimes
from . import formats, google_subscriptions
from . import host_ipc
from . import loki as _core
from . import diagnostics, protocols, recoveries, texts
from .arguments import read_abstract_unix_launch_args


USAGE_OPTIONS = """\

Options:
  -p, --prompt TEXT       prompt text (default: read stdin)
      --shell-cwd PATH    logical working directory inherited from the owner
      --subagent-depth N  delegated generation, starting at 1
      --root-conversation-id UUID
                          persistent root conversation of the agent tree
      --session-owner-fd FD
                          owner-lifetime descriptor
      --credential-capability-fd FD
                          delegated credential descriptor
  -h, --help              show this help and exit
"""


def usage() -> str:
    return (
        f"usage: {texts.escape_terminal_text(sys.argv[0], multiline=False)} "
        f"--subagent TYPE [options]\n"
        f"{USAGE_OPTIONS}")


@dataclass(frozen=True)
class SubagentOptions:
    subagent_type: str
    prompt: str | None = None
    shell_cwd: str | None = None
    subagent_depth: int | None = None
    root_conversation_id: str | None = None
    session_owner_fd: int | None = None
    credential_capability_fd: int | None = None
    allow_abstract_unix: bool = False
    help: bool = False


def _descriptor(value: str, description: str):
    try:
        return host_ipc.child_endpoint(value)
    except (OSError, ValueError) as error:
        raise ValueError(
            f"invalid {description} descriptor: {error}") from error


def _subagent_depth(value: str) -> int:
    try:
        depth = int(value)
    except ValueError as error:
        raise ValueError("subagent depth must be an integer") from error
    if not 1 <= depth <= tool_contracts.MAX_SUBAGENT_DEPTH:
        raise ValueError(
            "subagent depth must be between 1 and "
            f"{tool_contracts.MAX_SUBAGENT_DEPTH}")
    return depth


def parse_args(args) -> SubagentOptions:
    if not args:
        raise getopt.GetoptError("subagent type is required")
    if args[0] in ["-h", "--help"]:
        return SubagentOptions("", help=True)

    subagent_type = args[0]
    allow_abstract_unix, rest = read_abstract_unix_launch_args(args[1:])
    options, positional = getopt.getopt(
        rest,
        "p:h",
        [
            "prompt=",
            "shell-cwd=",
            "subagent-depth=",
            "root-conversation-id=",
            "session-owner-fd=",
            "credential-capability-fd=",
            "help",
        ],
    )
    if positional:
        raise getopt.GetoptError(
            f"unexpected positional argument: {positional[0]}")

    values = {
        "prompt": None,
        "shell_cwd": None,
        "subagent_depth": None,
        "root_conversation_id": None,
        "session_owner_fd": None,
        "credential_capability_fd": None,
        "help": False,
    }
    for option_name, option_value in options:
        if option_name in ["-p", "--prompt"]:
            values["prompt"] = option_value
        elif option_name == "--shell-cwd":
            values["shell_cwd"] = option_value
        elif option_name == "--subagent-depth":
            values["subagent_depth"] = _subagent_depth(option_value)
        elif option_name == "--root-conversation-id":
            values["root_conversation_id"] = str(uuid.UUID(option_value))
        elif option_name == "--session-owner-fd":
            values["session_owner_fd"] = _descriptor(
                option_value, "session owner")
        elif option_name == "--credential-capability-fd":
            values["credential_capability_fd"] = _descriptor(
                option_value, "credential capability")
        elif option_name in ["-h", "--help"]:
            values["help"] = True

    return SubagentOptions(subagent_type=subagent_type, allow_abstract_unix=allow_abstract_unix, **values)


async def run_prompt_async(subagent_type: str, prompt: str,
                           thinking: model_requests.TurnThinkingSettings | None = None) -> str:
    if subagent_type != 'Explore':
        raise ValueError(f"unknown subagent_type {subagent_type!r} (only 'Explore' is supported)")
    if not prompt:
        return ""
    # Headless and delegated Explore run in their own process. Their Session
    # owns the answer-only history, never a resumed or parent conversation.
    session = _core.current_session()
    if session.chat_log_path is not None:
        raise ValueError('Explore requires a separate conversation.')
    may_delegate = session.subagent_depth < tool_contracts.MAX_SUBAGENT_DEPTH
    delegation_instruction = (
        "You may use Agent to delegate another read-only Explore search."
        if may_delegate else
        "This is the maximum delegation depth; investigate directly.")
    session.transcript_items = [
        formats.instruction_item(
            "You are a focused, read-only Explore subagent. Use "
            "Glob/Grep/Read/WebFetch/WebSearch to investigate. "
            f"{delegation_instruction} Then write a concise final answer."),
        formats.message_item("user", prompt),
    ]
    session.agent_mode = "explore"
    # Unlike top-level Explore mode, subagents have no interactive input seam.
    allowed = _core.EXPLORE_TOOLS - {tool_contracts.ASK_TOOL_NAME}
    if not may_delegate:
        allowed = allowed - {"Agent"}
    if thinking is None:
        thinking = _core.capture_turn_settings()
    # This answer-only helper has no thought renderer. Keep computation while
    # excluding the parent's presentation setting from acquisition and output.
    thinking = _core.replace(thinking, traces='off')

    def request_event(event):
        # The shared loop emits recoverable errors for interactive frontends.
        # An answer-only process has no such UI: dropping these existing events
        # would make a failed request indistinguishable from a valid empty answer.
        if event.get('type') in ['api_error', 'stream_error', 'transcript_error',
                                 'provider_error', 'network_error', 'credential_error']:
            error = event['error']
            if isinstance(error, Exception):
                raise error
            raise OSError(str(error))
        if event.get('type') in ['response_incomplete', 'response_failed']:
            config = _core.current_config()
            reason = recoveries.failure_fields(event)['error_message'] or event.get('stop_reason')
            if (event['type'] == 'response_failed'
                    or config is not None and config.chat_provider.kind == google_subscriptions.PROTOCOL):
                raise protocols.ProtocolError(reason or 'The provider did not complete the response.')
            diagnostics.report('Incomplete response:', reason, severity='warning')
        elif event.get('type') == 'max_loops':
            diagnostics.report('Stopped at the maximum number of requests.', severity='warning')
        else:
            _core.report_turn_notice(event, diagnostics.report)

    return await _core.run_tool_loop_async(
        session, allowed=allowed, thinking=thinking, on_event=request_event)


async def run_cli_async(
        subagent_type: str, prompt: str | None = None,
        thinking: model_requests.TurnThinkingSettings | None = None) -> int:
    """Report request failure through the existing CLI status, never answer text."""
    prompt = prompt if prompt is not None else sys.stdin.read().strip()
    try:
        result = await run_prompt_async(subagent_type, prompt, thinking=thinking)
    # Provider protocol errors also derive from ValueError; they are failed
    # requests, not invalid CLI configuration, so classify them first.
    except (OSError, protocols.ProtocolError, formats.TranscriptFormatError,
            model_requests.ApiError, authentications.CredentialError) as error:
        diagnostics.report('Request failed:', model_requests.format_error(error))
        return 1
    except ValueError as error:
        diagnostics.report('Configuration error:', error)
        return 2
    if result:
        print(texts.escape_terminal_text(result, multiline=True))
    return 0


def _close_descriptors(options: SubagentOptions) -> None:
    # Only the pre-adoption help/refusal path calls this consuming cleanup.
    # Every inherited end needs its attempt even if another release fails.
    with ExitStack() as cleanup:
        for end in [options.credential_capability_fd, options.session_owner_fd]:
            if end is not None:
                cleanup.callback(host_ipc.close_end, end)


async def async_main(args) -> int:
    try:
        options = parse_args(args)
    except (getopt.GetoptError, ValueError) as error:
        diagnostics.report("loki subagent:", error)
        print(usage(), end="", file=sys.stderr)
        return 2

    if options.help:
        _close_descriptors(options)
        print(usage(), end="")
        return 0

    owner_fd = options.session_owner_fd
    capability_fd = options.credential_capability_fd
    depth = options.subagent_depth
    if (owner_fd is None or capability_fd is None or depth is None
            or options.root_conversation_id is None):
        _close_descriptors(options)
        diagnostics.report(
            "Configuration error: subagent runtimes require a delegated "
            "depth and root conversation ID plus both the session owner "
            "and credential capability "
            "descriptors.")
        return 2

    runtime = None
    session = _core.current_session()
    previous_depth = session.subagent_depth
    previous_root = session.delegated_root_conversation_id
    previous_permission = session.allow_abstract_unix
    session.subagent_depth = depth
    session.delegated_root_conversation_id = options.root_conversation_id
    # Explore is an owning runtime; only the ordinary commands it launches
    # may install Landlock. Nested Explore runtimes carry the same permission.
    session.allow_abstract_unix = options.allow_abstract_unix
    try:
        try:
            runtime = await credential_runtimes.CredentialRuntime.connect(
                owner_fd, capability_fd)
        except (
                credential_capabilities.CapabilityError,
                OSError,
        ) as error:
            diagnostics.report("Configuration error: credential capability:", error)
            return 2
        if runtime is None:
            return 1
        # A subagent installs exactly the restricted authority it received.
        # There is intentionally no direct/root fallback: such a fallback
        # would let an internal runtime silently bypass its supervisor.
        _core.CREDENTIALS = runtime.install(session)

        if options.shell_cwd is not None:
            try:
                _core.change_shell_cwd(options.shell_cwd)
            except (FileNotFoundError, NotADirectoryError) as error:
                diagnostics.report("Configuration error: cwd is not a directory:", error)
                return 2

        try:
            _core.apply_runtime_config(connections.build_config_from_env(
                credentials=_core.CREDENTIALS))
            # Delegated settings cross only in LOKI_TURN_THINKING; with no
            # envelope the child captures its own defaults.
            thinking = _core.delegated_turn_settings(_core.CREDENTIALS)
        except (protocols.ProtocolError, ValueError) as error:
            diagnostics.report("Configuration error:", error)
            return 2
        if not _core.current_model():
            diagnostics.report("Configuration error: model missing; set LOKI_MODEL.")
            return 2

        operation = run_cli_async(
            options.subagent_type, options.prompt, thinking=thinking)
        completed, result = await runtime.run(operation)
        return result if completed else 1
    finally:
        session.subagent_depth = previous_depth
        session.delegated_root_conversation_id = previous_root
        session.allow_abstract_unix = previous_permission
        try:
            await session.close_state()
        finally:
            if runtime is not None:
                await runtime.close()


def main(args) -> int:
    return asyncio.run(async_main(args))
