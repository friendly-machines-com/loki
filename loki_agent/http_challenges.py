"""Parse HTTP authentication challenges before any escape is decoded.

MCP OAuth uses WWW-Authenticate for both discovery and step-up. A comma-list
splitter that unquotes its input cannot tell where a challenge actually ends.
This scanner follows the RFC 9110 token, token68 and quoted-string boundaries;
it emits only the fields of one unambiguous Bearer challenge.
"""

import re


_TOKEN = re.compile(r"[!#$%&'*+.^_`|~A-Za-z0-9-]+")
_TOKEN68 = re.compile(r"[A-Za-z0-9._~+/-]+=*")


class ChallengeError(ValueError):
    pass


class _Scanner:
    def __init__(self, field: str):
        self.field = field
        self.position = 0

    def peek(self) -> str:
        return self.field[self.position:self.position + 1]

    def skip_space(self) -> None:
        while self.peek() in [" ", "\t"]:
            self.position += 1

    def skip_list_delimiters(self) -> None:
        self.skip_space()
        while self.peek() == ",":
            self.position += 1
            self.skip_space()

    def token(self) -> str:
        match = _TOKEN.match(self.field, self.position)
        if match is None:
            raise ChallengeError("Invalid authentication challenge token")
        self.position = match.end()
        return match.group()

    def value(self) -> str:
        if self.peek() != '"':
            return self.token()
        self.position += 1
        value = []
        while char := self.peek():
            self.position += 1
            if char == '"':
                return "".join(value)
            if char == "\\":
                char = self.peek()
                if not char:
                    break
                self.position += 1
            # Within quoted text or a quoted-pair, HTAB, SP, visible ASCII
            # and HTTP's obs-text are allowed; other controls are not.
            code = ord(char)
            if char != "\t" and not (32 <= code <= 126 or 128 <= code <= 255):
                raise ChallengeError("Invalid quoted authentication parameter")
            value.append(char)
        raise ChallengeError("Unterminated authentication parameter")

    def at_parameter(self) -> bool:
        match = _TOKEN.match(self.field, self.position)
        if match is None:
            return False
        next_character = match.end()
        while self.field[next_character:next_character + 1] in [" ", "\t"]:
            next_character += 1
        return self.field[next_character:next_character + 1] == "="

    def parameters(self, *, allow_token68: bool) -> dict[str, str]:
        start = self.position
        token68 = _TOKEN68.match(self.field, start)
        if token68 is not None:
            self.position = token68.end()
            self.skip_space()
            if self.peek() in ["", ","]:
                if not allow_token68:
                    raise ChallengeError("Expected Bearer challenge parameters")
                return {}
            self.position = start

        fields: dict[str, str] = {}
        while True:
            name = self.token().lower()
            self.skip_space()
            if self.peek() != "=":
                raise ChallengeError("Expected authentication parameter value")
            self.position += 1
            self.skip_space()
            if name in fields:
                raise ChallengeError("Duplicate authentication challenge parameter")
            fields[name] = self.value()
            self.skip_space()
            if not self.peek():
                return fields
            if self.peek() != ",":
                raise ChallengeError("Expected authentication list delimiter")
            self.skip_list_delimiters()
            if not self.at_parameter():
                return fields


def bearer_challenge(header: str) -> dict[str, str]:
    """Select one Bearer challenge without borrowing another scheme's fields."""
    scanner = _Scanner(header)
    bearer: dict[str, str] | None = None
    scanner.skip_list_delimiters()
    while scanner.peek():
        scheme = scanner.token().lower()
        fields = {}
        separator = scanner.peek()
        scanner.skip_space()
        if scanner.peek() not in ["", ","]:
            if separator != " ":
                raise ChallengeError("Expected authentication scheme separator")
            fields = scanner.parameters(allow_token68=scheme != "bearer")
        if scheme == "bearer":
            if bearer is not None:
                raise ChallengeError("Ambiguous Bearer challenge")
            bearer = fields
        scanner.skip_list_delimiters()
    return bearer if bearer is not None else {}
