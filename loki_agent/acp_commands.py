"""Slash commands and command advertisement for the ACP front.

ACP carries commands as ordinary prompt text: the client sends what the user
typed and the agent recognizes the prefix.  The terminal front handles these
interactively; this module is the headless equivalent, so a client such as
agent-shell can run the same commands and see the same data.

Skills are advertised but not intercepted.  Their execution belongs to the
model's Skill tool in both fronts, so listing them makes ``/<skill>``
discoverable and lets the existing tool-calling path handle it.

Delivery: ordinary commands retain ACP prompt admission and busy rejection.
The worker separately claims exact /compact controls as intent, preserving the
original turn and each control's v1 reply. Actual execution/status comes from
its settled turn/idle owner, never monitor text spliced into a live stream.
"""

from __future__ import annotations

from . import attachments, command_deliveries, loki, provider_controls, skills


class Outcome:
    """What one command produced.

    ``text`` is streamed to the client.  ``model_text`` replaces the prompt
    text and runs a normal turn (used by ``!command``). ``attachment`` is
    staged for the next prompt.
    """

    __slots__ = ["text", "model_text", "attachment"]

    def __init__(self, text=None, model_text=None, attachment=None):
        self.text = text
        self.model_text = model_text
        self.attachment = attachment


# Model selection is native ACP configuration; commands also express atomic
# thinking updates and numerical allowances that select widgets cannot.
LOCAL_COMMANDS = [
    ("status", "Show provider response status (--json, all, save)"),
    ("account", "Live account data: usage and reset cards"),
    ("compact", "Compact the active context; keep the original transcript"),
    ("pwd", "Show the shell working directory"),
    ("cd", "Change the shell working directory"),
    ("image", "Stage a local image for the next prompt"),
    ("audio", "Stage a local recording for the next prompt"),
    ("thinking", "Choose effort, thinking mode, token allowance, or retention"),
    ("trace", "Show or hide thinking: /trace thinking on|off"),
]


def advertised_commands() -> list:
    """The availableCommands list for available_commands_update."""
    commands = [
        {"name": name, "description": description}
        for name, description in LOCAL_COMMANDS
    ]
    commands.extend(skills.available(loki.LOKI_CONFIG_DIR))
    return commands


_LOCAL_NAMES = frozenset(name for name, _description in LOCAL_COMMANDS)


def parse(text: str):
    """Return ``(name, argument)`` for a local command, else None."""
    stripped = text.strip()
    if stripped.startswith("!"):
        body = stripped[1:].strip()
        return ("!", body) if body else None
    if not stripped.startswith("/"):
        return None
    compact = command_deliveries.compact_argument(stripped)
    if compact is not None:
        return "compact", compact
    attachment = attachments.parse_command(text)
    if attachment is not None:
        return attachment
    head, _separator, argument = stripped.partition(" ")
    name = head[1:]
    if name not in _LOCAL_NAMES:
        return None
    return name, argument.strip()


async def run(text: str, session, *, cancel_event=None):
    """Run ordinary local commands; the worker owns /compact admission and execution."""
    parsed = parse(text)
    if parsed is None or parsed[0] == "compact":
        return None
    name, argument = parsed
    if name == "!":
        return await _bang(argument, cancel_event)
    if name in ["image", "audio"]:
        return _stage(name, argument, session)
    if name == "status" and argument == "save":
        return await _status_save(argument, session)
    handler = _HANDLERS[name]
    return await handler(argument, session)


def _control_context(session):
    return provider_controls.ControlContext(
        config=loki.current_config(),
        credential_authority=session.credential_authority,
    )


async def _status(argument: str, session) -> Outcome:
    from . import response_headers
    config = loki.current_config()
    return Outcome(text=response_headers.status_text(
        config, session.response_headers, argument))


async def _status_save(argument: str, session) -> Outcome:
    await session.response_headers.save()
    return Outcome(text="Response status saved (this runtime only).")


async def _account(argument: str, session) -> Outcome:
    context = _control_context(session)
    tokens = argument.split()
    if not tokens:
        specs = provider_controls.available_controls(context)
        if not specs:
            return Outcome(
                text="No live account controls for the active connection.")
        lines = ["Account controls:"]
        lines.extend(
            f"  {spec.id} - {spec.title}: {spec.description}"
            for spec in specs)
        lines.append("Run /account CONTROL to read one.")
        return Outcome(text="\n".join(lines))
    spec = provider_controls.find_control(context, tokens[0])
    if spec is None:
        return Outcome(text=f"No such account control: {tokens[0]}")
    result = await spec.read(context)
    lines = list(result.lines)
    if len(tokens) == 1:
        if result.actions:
            lines.append(
                f"Actions (run /account {spec.id} ACTION to perform one; "
                "naming the action is the confirmation):")
            lines.extend(
                f"  {action.id} - {action.title}"
                for action in result.actions)
        return Outcome(text="\n".join(lines))
    action_id = tokens[1]
    action = next(
        (item for item in result.actions if item.id == action_id), None)
    if action is None:
        return Outcome(text=f"No such action: {action_id}")
    lines.append(f"{action.confirm}")
    outcome = await action.run()
    lines.extend(outcome.lines)
    return Outcome(text="\n".join(lines))


async def _thinking(argument: str, session) -> Outcome:
    try:
        return Outcome(text=loki.thinking_command(argument))
    except (ValueError, OSError) as error:
        return Outcome(text=str(error))


async def _trace(argument: str, session) -> Outcome:
    try:
        return Outcome(text=loki.trace_command(argument))
    except (ValueError, OSError) as error:
        return Outcome(text=str(error))


async def _pwd(argument: str, session) -> Outcome:
    return Outcome(text=f"cwd: {loki.current_shell_cwd()}")


async def _cd(argument: str, session) -> Outcome:
    captured = []

    def writer(text, file=None):
        captured.append(str(text))

    if loki.change_shell_cwd_from_text(argument, text_writer=writer):
        return Outcome(text=f"cwd: {loki.current_shell_cwd()}")
    return Outcome(text="cd: " + ("\n".join(captured) or "failed"))


def _stage(name, argument, session) -> Outcome:
    try:
        config = session.runtime_config
        item = attachments.load_attachment(
            argument, name, base_dir=session.shell_cwd,
            allowed_audio=config.chat_provider.audio_formats if config else frozenset())
    except attachments.AttachmentError as error:
        return Outcome(text=f"{name}: {error}")
    return Outcome(
        text=(f"Attached {name} for next prompt: {loki.display_path(item.path)} "
              f"({item.media_type}, {item.byte_size} bytes)"),
        attachment=item,
    )


async def _bang(command: str, cancel_event=None) -> Outcome:
    output = await loki.run_bang_async(command, cancel_event=cancel_event)
    return Outcome(
        text=f"{loki.computer}: [Running local command: {command}]\n{output}",
        model_text=(
            f"I ran the local command `{command}`.\n"
            f"Output:\n```\n{output}\n```"),
    )


_HANDLERS = {
    "thinking": _thinking,
    "trace": _trace,
    "status": _status,
    "account": _account,
    "pwd": _pwd,
    "cd": _cd,
}
