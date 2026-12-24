"""Shared command grammar, independent of how each frontend delivers input.

Only terminal monitor commands bypass the queue. Their output never becomes
conversation. ACP owns admission, and /compact records intent for the current
turn or idle owner rather than running a compactor in the input reader.
"""

from __future__ import annotations

from dataclasses import dataclass


def shell_command(text: str) -> str | None:
    """Extract the command at the same prefix the terminal and ACP recognize.

    This is foreground input, not an immediate slash command. Remove just one
    marker after leading whitespace. A bare ! is ordinary prompt text.
    """
    stripped = text.strip()
    if not stripped.startswith('!'):
        return None
    return stripped[1:].strip() or None


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    argument: str


def slash_command(text: str) -> ParsedCommand | None:
    """Split once for both frontends. A slash alone does not grant a handler.

    In particular, paths, lookalikes and skills must remain ordinary prompts.
    Attachment commands consume one separator; the entire remainder is the
    filename. Only /compact and the terminal model picker also accept tabs
    and other whitespace instead of a space before a nonempty argument.
    """
    line = text.lstrip()
    if not line.startswith('/'):
        return None
    word = line.split(maxsplit=1)[0]
    name = word[1:]
    rest = line[len(word):]
    if name in ['image', 'audio']:
        return ParsedCommand(name, rest[1:])
    argument = rest.strip()
    if argument and not rest.startswith(' ') and name not in ['compact', 'model']:
        return None
    return ParsedCommand(name, argument)


def account_arguments(argument: str):
    # The reader must count exactly the operands the terminal will execute:
    # a read can run immediately, but an action needs confirmation.
    words = argument.split()
    return [word for word in words if word != '--json'], '--json' in words


def terminal_immediate(command: ParsedCommand | None, handlers) -> bool:
    # The handler table itself declares the monitor commands. Only two have
    # forms that must stay queued: unrecognized status requests and interactive
    # account choices or confirmations, which need exclusive use of the reader.
    if command is None or command.name not in handlers:
        return False
    if command.name == 'status':
        return command.argument in {'', '--json', 'all', 'all --json', '--json all', 'save'}
    if command.name == 'account':
        operands, _as_json = account_arguments(command.argument)
        return len(operands) == 1
    return True
