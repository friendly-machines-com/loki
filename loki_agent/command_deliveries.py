"""Shared command grammar and terminal commands that bypass the prompt queue.

Immediate commands answer from monitor-plane state only. They never enter the
transcript, the model context, or a turn, and their output is rendered by the
frontend alone (invariant H: monitor output never becomes conversation).
Command text is classified here and nowhere else: frontends consult
``terminal_immediate``/``classify`` instead of comparing command names at
their admission points.

This table owns terminal monitor delivery only. ``compact_argument`` shares
just the explicit-control grammar: receipt records intent, never executes a
compactor or emits ACP text during streaming. Ordinary ACP prompts still reject
overlap; its narrow compaction control retains independent v1 reply ownership.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


PROMPT = "prompt"
IMMEDIATE = "immediate"


def shell_command(text: str) -> str | None:
    """Extract the command at the same prefix the terminal and ACP recognize.

    This is foreground input, not an immediate slash command. Remove just one
    marker after leading whitespace. A bare ! is ordinary prompt text.
    """
    stripped = text.strip()
    if not stripped.startswith('!'):
        return None
    return stripped[1:].strip() or None


def shell_prompt(command: str, output: str) -> str:
    # Both frontends must describe the actual shell argument, not strip the
    # marker a second time from the original submission or the command itself.
    return f"I ran the local command `{command}`.\nOutput:\n```\n{output}\n```"


def compact_argument(text: str) -> str | None:
    """Recognize explicit compaction without making it a monitor operation.

    TUI receipt and ACP parsing share whitespace/name boundaries. An empty string
    is the valid control; other arguments receive local usage/busy handling, never
    a new model prompt. Lookalikes remain ordinary text.
    """
    stripped = text.strip()
    if stripped == "/compact" or (stripped.startswith("/compact")
                                  and len(stripped) > 8 and stripped[8].isspace()):
        return stripped[8:].strip()
    return None


@dataclass(frozen=True)
class Delivery:
    """Terminal command delivery; ordinary prompts enter the input FIFO."""

    terminal: str = PROMPT


@dataclass(frozen=True)
class ParsedCommand:
    """One recognized command line, before any frontend handles it."""

    name: str
    argument: str
    delivery: Delivery


def _exact_forms(name: str, forms: frozenset[str]) -> Callable[[str], str | None]:
    """Recognize ``/name`` plus an argument from FORMS (whitespace-normalized).

    Unknown arguments return None: they keep whatever behavior the frontend
    already gives unrecognized input, instead of silently becoming monitor
    output.
    """
    prefix = "/" + name

    def recognize(text: str) -> str | None:
        if text == prefix:
            argument = ""
        elif text.startswith(prefix + " "):
            argument = text[len(prefix):].strip()
        else:
            return None
        return argument if argument in forms else None

    return recognize


def _any_argument(name: str) -> Callable[[str], str | None]:
    """Recognize ``/name`` with any (or no) argument."""
    prefix = "/" + name

    def recognize(text: str) -> str | None:
        if text == prefix:
            return ""
        if text.startswith(prefix + " "):
            return text[len(prefix):].strip()
        return None

    return recognize


def _account_read_argument(name: str) -> Callable[[str], str | None]:
    """Recognize only the read-only control form of ``/account``.

    Exactly one control token (``--json`` flags aside) is immediate: it reads
    and prints. The bare listing and ``CONTROL ACTION`` forms stay queued --
    they interact (numbered choices, confirmations) and must not take the
    reader from a running turn.
    """
    prefix = "/" + name

    def recognize(text: str) -> str | None:
        if not text.startswith(prefix + " "):
            return None
        tokens = [token for token in text[len(prefix):].split()
                  if token != "--json"]
        if len(tokens) != 1:
            return None
        return tokens[0]

    return recognize


@dataclass(frozen=True)
class _CommandSpec:
    delivery: Delivery
    recognize: Callable[[str], str | None]


_COMMANDS: dict[str, _CommandSpec] = {
    # /ps is job control: sync, await-free, immediate in any form.
    "ps": _CommandSpec(
        Delivery(terminal=IMMEDIATE), _any_argument("ps")),
    "todo": _CommandSpec(
        Delivery(terminal=IMMEDIATE), _any_argument("todo")),
    # The six inspected/saved forms; other arguments stay unrecognized input.
    "status": _CommandSpec(
        Delivery(terminal=IMMEDIATE),
        _exact_forms("status", frozenset({
            "", "--json", "all", "all --json", "--json all", "save"}))),
    # Only the direct read-only control form.
    "account": _CommandSpec(
        Delivery(terminal=IMMEDIATE), _account_read_argument("account")),
    # /queue inspects the FIFO and staged images: a snapshot while any number
    # of prompts waits behind a running turn.
    "queue": _CommandSpec(
        Delivery(terminal=IMMEDIATE), _any_argument("queue")),
}


def classify(text: str) -> ParsedCommand | None:
    """Classify a submitted line; None when it is not a declared command.

    The slash prefix is required and matching is case-sensitive and
    word-boundary safe: ``/statusx`` and ``/ps-file`` never match.
    """
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    name = stripped[1:].partition(" ")[0]
    spec = _COMMANDS.get(name)
    if spec is None:
        return None
    return ParsedCommand(name=name, argument=stripped[len(name) + 1:].strip(),
                         delivery=spec.delivery)


def terminal_immediate(text: str) -> ParsedCommand | None:
    """The command when TEXT bypasses the terminal prompt queue, else None."""
    parsed = classify(text)
    if parsed is None or parsed.delivery.terminal != IMMEDIATE:
        return None
    if _COMMANDS[parsed.name].recognize(text.strip()) is None:
        return None
    return parsed
