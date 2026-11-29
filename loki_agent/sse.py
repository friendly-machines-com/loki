"""Small incremental Server-Sent Events decoder."""

import codecs
import re
from collections.abc import Iterator
from dataclasses import dataclass


SSE_MAX_EVENT_BYTES = 10 * 1024 * 1024
_LINE_END = re.compile(r"\r\n?|\n")


@dataclass(frozen=True)
class SseEvent:
    event: str
    data: str
    event_id: str | None = None


class SseDecoder:
    """Decode arbitrarily fragmented UTF-8 SSE bytes into complete events."""

    def __init__(self, max_event_bytes=SSE_MAX_EVENT_BYTES):
        self.max_event_bytes = max_event_bytes
        self._decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self._line_parts: list[str] = []
        self._line_bytes = 0
        self._skip_lf = False
        self._data_lines: list[str] = []
        self._event_type = ""
        self._event_id = None
        self._event_bytes = 0
        self._first_line = True

    def feed(self, chunk: bytes) -> list[SseEvent]:
        return list(self.iter_feed(chunk))

    def iter_feed(self, chunk: bytes) -> Iterator[SseEvent]:
        # Model readers consume one chunk eagerly. MCP enforces a message
        # budget as it reads, without first collecting every event in a chunk.
        if not isinstance(chunk, bytes):
            raise TypeError("SSE input chunks must be bytes")
        return self._consume(self._decoder.decode(chunk, final=False))

    def finish(self, *, dispatch_partial: bool = True) -> list[SseEvent]:
        # The strict UTF-8 decoder emits complete characters during feed.
        # At EOF there is no new text; flushing rejects a truncated character.
        self._decoder.decode(b"", final=True)
        # Model streams tolerate a missing final blank line. MCP must not
        # mistake a dropped response stream for a completed RPC.
        if not dispatch_partial:
            self._line_parts.clear()
            self._line_bytes = 0
            self._clear_event()
            return []
        if self._line_parts:
            self._finish_line()
        event = self._dispatch()
        if event is None:
            return []
        return [event]

    def _append_part(self, text: str) -> None:
        if text:
            self._line_bytes += len(text.encode("utf-8"))
            if self._line_bytes > self.max_event_bytes:
                raise ValueError("SSE line exceeds event size limit")
            self._line_parts.append(text)

    def _consume(self, text: str) -> Iterator[SseEvent]:
        if not text:
            return
        if self._skip_lf:
            text = text.removeprefix("\n")
            self._skip_lf = False
        # Scan each new byte once. Keep fragments only for the current line;
        # do not copy the remainder of the chunk after each newline or rescan
        # a long line on every fragment. CR already ends a line; if LF arrives
        # in the next chunk it is just the second byte of the same delimiter.
        start = 0
        for end in _LINE_END.finditer(text):
            self._append_part(text[start:end.start()])
            start = end.end()
            self._skip_lf = end.group() == "\r" and start == len(text)
            event = self._finish_line()
            if event is not None:
                yield event
        self._append_part(text[start:])

    def _finish_line(self) -> SseEvent | None:
        line = "".join(self._line_parts)
        line_bytes = self._line_bytes
        self._line_parts.clear()
        self._line_bytes = 0
        if self._first_line:
            self._first_line = False
            if line.startswith("\ufeff"):
                line = line.removeprefix("\ufeff")
                line_bytes -= 3
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        field, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        self._event_bytes += line_bytes
        if self._event_bytes > self.max_event_bytes:
            raise ValueError("SSE event exceeds size limit")
        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event_type = value
        elif field == "id" and "\0" not in value:
            self._event_id = value
        return None

    def _clear_event(self) -> None:
        self._data_lines.clear()
        self._event_type = ""
        self._event_bytes = 0

    def _dispatch(self) -> SseEvent | None:
        event = None
        if self._data_lines:
            event = SseEvent(self._event_type or "message", "\n".join(self._data_lines), self._event_id)
        self._clear_event()
        return event
