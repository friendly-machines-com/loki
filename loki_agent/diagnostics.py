"""Human diagnostics, exception text and executable-owned logging configuration."""

import contextlib
import json
import logging
import logging.config
import os
import sys

from . import texts


ERROR_COLOR = 1


def notice_fields(title, detail):
    """Keep the same plain title and detail for the terminal and ACP.

    Some log readers and editors recognize Unicode line separators even where
    the terminal doesn't. Only LF in a detail may introduce another line.
    """
    def escape(text, *, multiline):
        value = texts.escape_terminal_text(text, multiline=multiline)
        return value.replace('\u2028', r'\u2028').replace('\u2029', r'\u2029')

    body = escape(str(detail), multiline=True) if detail is not None else None
    return escape(title, multiline=False), body or None


def notice_text(title, detail=None, *, bracketed=True):
    """Frame each line, including on terminal replay, without trusting its contents.

    A title is one line. Keep the source on every line of a provider or hook
    detail: a newline in that data must not start a new, unlabelled message.
    Brackets are a display convention, not a way to classify input.
    """
    title, body = notice_fields(title, detail)
    lines = [title] if body is None else [f'{title} {line}' for line in body.split('\n')]
    if bracketed:
        return '\n'.join(f'[{line}]' for line in lines)
    return '\n'.join(lines)


def report(title, detail=None, *, severity='error', terminal=None, bracketed=False):
    """Write a human diagnostic, never command data or a protocol packet.

    The logger is configurable and can be filtered. A failed operation must
    still be reported. The terminal lends its style operations, not its stdout
    renderer: an immediate error can arrive between two Markdown fragments.
    Keep the entire write synchronous and independent of that renderer.
    """
    stream = sys.stderr
    if stream is None:
        return
    # The interactive supervisor can warn before the terminal runtime exists.
    text = notice_text(title, detail, bracketed=bracketed or terminal is not None)
    if sys.stdout is not None:
        with contextlib.suppress(OSError, ValueError):
            sys.stdout.flush()
    try:
        interactive = terminal is not None and stream.isatty()
        styled = interactive and severity == 'error'
        if interactive:
            stream.write('\n')
        try:
            if styled:
                terminal.set_background_color(ERROR_COLOR, file=stream)
            stream.write(text)
        finally:
            if styled:
                terminal.reset_colors_and_flags(file=stream)
        stream.write('\n')
        stream.flush()
    except (OSError, ValueError):
        # A closed log pipe must not change a retry decision, undo a committed
        # save, or prevent the remaining teardown steps. Never fall back to stdout.
        pass


def exception_text(error: BaseException) -> str:
    """Describe an exception even when it has no printable message.

    Request display and hook diagnostics used separate str(error) fallbacks.
    Keep the type visible in both (e.g. a bare TimeoutError) without formatting
    exception arguments or a traceback. Output sinks still own escaping.
    """
    message = str(error)
    if message.strip():
        return message
    name = type(error).__name__
    if isinstance(error, OSError):
        return f"{name} (errno={error.errno!r}, no OS message)"
    return name


def configure_logging(contained: bool = False) -> bool:
    """Configure after security initialization, before session cwd changes.

    Relative filenames assume the invoker's cwd is still in effect. The
    credential-owning terminal supervisor and ACP front spawn runtimes without
    changing cwd; subagents inherit the runtime's process cwd and apply their
    logical shell cwd later. Keep these launch paths and this call ordering in
    sync. Pass the filename literally: expanding '~' or collapsing '..' can
    select a different executable configuration file.

    ``contained`` says this process runs inside the container, which must not
    load a configuration the invoker names.  It cannot be assumed able to read
    that file or to write the handlers' targets -- on Windows it may only touch
    its granted trees -- and any path it *can* reach is one the model may be
    able to rewrite.  Such a process logs to stderr instead, and says so.
    """
    try:
        path = os.environ.get("LOKI_LOG_CONFIG")
        if path is not None and contained:
            report("Logging configuration ignored: LOKI_LOG_CONFIG is not loaded "
                   "inside the contained runtime; logging to stderr.", severity='warning')
            path = None
        if path is not None:
            logging.config.fileConfig(
                path, disable_existing_loggers=False, encoding="utf-8")
        else:
            logger = logging.getLogger("loki_agent")
            for handler in logger.handlers[:]:
                logger.removeHandler(handler)
                handler.close()
            logger.disabled = False
            logger.propagate = False
            logger.setLevel(
                logging.DEBUG if os.environ.get("LOKI_TRACE") == "1"
                else logging.WARNING)
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter(
                "%(levelname)s %(name)s[%(process)d]: %(message)s"))
            logger.addHandler(handler)
        return True
    except Exception as error:
        # Configuration is trusted executable input, but its error text may
        # still contain control characters. Do not dump configuration contents.
        report('Logging configuration error:', ascii(str(error)))
        return False


def debug_json(logger, label, value):
    if logger.isEnabledFor(logging.DEBUG):
        sys.stdout.flush()
        logger.debug("%s\n%s", label, json.dumps(
            value, ensure_ascii=True, sort_keys=True, default=str))
