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

from dataclasses import dataclass

from . import attachments, command_deliveries, loki, provider_controls, skills


@dataclass(slots=True)
class Outcome:
    """Local commands update the client or stage a file, never supply model input."""

    text: str
    attachment: attachments.StagedAttachment | None = None
    # The worker must send the native preference update before the text reply.
    refresh_config: bool = False


def advertised_commands() -> list:
    """The availableCommands list for available_commands_update."""
    commands = [
        {"name": name, "description": description}
        for name, (description, _handler) in LOCAL_COMMANDS.items()
    ]
    commands.extend(skills.available(loki.LOKI_CONFIG_DIR))
    return commands


def parse(text: str):
    command = command_deliveries.slash_command(text)
    return command if command is not None and command.name in LOCAL_COMMANDS else None


async def run(text: str, session):
    """Run ordinary local commands; the worker claims argument-free /compact at admission."""
    command = parse(text)
    if command is None:
        return None
    _description, handler = LOCAL_COMMANDS[command.name]
    if handler is None:
        raise ValueError("Usage: /compact")
    return await handler(command, session)


def _control_context(session):
    return provider_controls.ControlContext(
        config=session.runtime_config,
        credential_authority=session.credential_authority,
        report=session.report,
    )


async def _status(command, session) -> Outcome:
    from . import response_headers
    if command.argument == 'save':
        await session.response_headers.save()
        return Outcome(text="Response status saved (this runtime only).")
    return Outcome(text=response_headers.status_text(
        session.runtime_config, session.response_headers, command.argument))


async def _account(command, session) -> Outcome:
    context = _control_context(session)
    tokens = command.argument.split()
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
    if len(tokens) > 2:
        raise ValueError("Usage: /account [CONTROL [ACTION]]")
    spec = provider_controls.find_control(context, tokens[0])
    if spec is None:
        raise ValueError(f"No such account control: {tokens[0]}")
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
        raise ValueError(f"No such action: {action_id}")
    lines.append(f"{action.confirm}")
    outcome = await action.run()
    lines.extend(outcome.lines)
    return Outcome(text="\n".join(lines))


async def _thinking(command, session) -> Outcome:
    return Outcome(text=loki.thinking_command(command.argument), refresh_config=True)


async def _trace(command, session) -> Outcome:
    return Outcome(text=loki.trace_command(command.argument), refresh_config=True)


async def _pwd(command, session) -> Outcome:
    return Outcome(text=f"cwd: {session.shell_cwd}")


async def _cd(command, session) -> Outcome:
    return Outcome(text=f"cwd: {loki.change_shell_cwd_from_text(command.argument)}")


async def _stage(command, session) -> Outcome:
    try:
        item = attachments.load_attachment(command.argument, command.name, base_dir=session.shell_cwd, allowed_audio=session.audio_formats)
    except attachments.AttachmentError as error:
        raise ValueError(f"{command.name}: {error}") from error
    return Outcome(
        text=(f"Attached {command.name} for next prompt: {loki.display_path(item.path)} "
              f"({item.media_type}, {item.byte_size} bytes)"),
        attachment=item,
    )


# Advertise exactly the local commands the worker admits. /compact has no
# ordinary prompt handler: the turn or idle owner runs it. Model selection
# uses native ACP configuration; thinking commands also express token budgets.
LOCAL_COMMANDS = {
    'status': ('Show provider response status (--json, all, save)', _status),
    'account': ('Live account data: usage and reset cards', _account),
    'compact': ('Compact the active context; keep the original transcript', None),
    'pwd': ('Show the shell working directory', _pwd),
    'cd': ('Change the shell working directory', _cd),
    'image': ('Stage a local image for the next prompt', _stage),
    'audio': ('Stage a local recording for the next prompt', _stage),
    'thinking': ('Choose effort, thinking mode, token allowance, or retention', _thinking),
    'trace': ('Show or hide thinking: /trace thinking on|off', _trace),
}
