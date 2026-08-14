"""A JSON parser written from scratch, without a C-accelerated library.

This is a conceptual port of a Rust "zero-copy" JSON parser. The Rust
original's defining feature was that `Value<'a>` borrowed string data
directly from the input `&str` via `Cow<'a, str>` instead of allocating a
new `String` for every JSON string: a string with no escape sequences
became `Cow::Borrowed`, a direct slice of the original input, with zero
heap allocation; only strings containing escapes fell back to an owned,
freshly-built `String`.

That distinction cannot be carried over literally. CPython strings are
immutable objects with no borrowed-slice type -- `s[a:b]` always
allocates a new string object, copying the underlying character data (or
in CPython's ASCII/Latin-1 fast paths, a new buffer holding a copy of
that range). There is no way for a Python `str` to alias a sub-range of
another `str` without copying, the way a Rust `&str` slice can.

What *does* carry over is the algorithmic shape: strings with no escapes
still take a single `input[start:end]` slice instead of building the
result one character at a time, and only strings containing `\\n`,
`\\"`, `\\uXXXX`, etc. pay for incremental construction. That keeps the
common case (plain strings) cheap even though it is "cheap slice copy"
here rather than "free borrow" as in Rust.

Parsed values are represented with plain Python types rather than a
custom Value enum: None, bool, float, str, list, and dict. The Rust
version used a `Vec<(Cow<str>, Value)>` for objects instead of a
`HashMap` specifically to preserve key order without adding a
dependency; Python dicts already preserve insertion order as a language
guarantee (since 3.7), so a plain dict does the same job here for free.

Scope note, carried over from the original: this implements enough of
RFC 8259 to be a useful, readable reference (objects, arrays, strings
with escapes and surrogate pairs, numbers, booleans, null) but is not a
fully spec-validating parser. For example it accepts a leading zero like
`01` as a number, which strict JSON forbids. That tradeoff is
intentional, in favor of a smaller, more readable implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Union

JsonValue = Union[None, bool, float, str, list, dict]


class JsonError(Exception):
    """Raised when the input is not well-formed JSON.

    `pos` is the byte offset into the original input where the problem
    was found (matching the Rust version's `JsonError.pos`).
    """

    def __init__(self, message: str, pos: int) -> None:
        self.message = message
        self.pos = pos
        super().__init__(f"{message} at byte offset {pos}")


def parse(input: str) -> JsonValue:
    """Parses a complete JSON document, raising JsonError if the value is
    malformed or if there is unconsumed, non-whitespace data left over
    after it.
    """
    parser = _Parser(input)
    value = parser.parse_value()
    trailing = parser.next_token_opt()
    if trailing is not None:
        raise JsonError(f"unexpected trailing token after JSON value: {trailing!r}", parser.lexer.pos)
    return value


class _TokKind(Enum):
    LBRACE = auto()
    RBRACE = auto()
    LBRACKET = auto()
    RBRACKET = auto()
    COLON = auto()
    COMMA = auto()
    STR = auto()
    NUM = auto()
    BOOL = auto()
    NULL = auto()


@dataclass
class _Token:
    kind: _TokKind
    value: object = None

    def __repr__(self) -> str:
        if self.kind in (_TokKind.STR, _TokKind.NUM, _TokKind.BOOL):
            return f"{self.kind.name}({self.value!r})"
        return self.kind.name


_SIMPLE_TOKENS = {
    "{": _TokKind.LBRACE,
    "}": _TokKind.RBRACE,
    "[": _TokKind.LBRACKET,
    "]": _TokKind.RBRACKET,
    ":": _TokKind.COLON,
    ",": _TokKind.COMMA,
}

_WHITESPACE = (" ", "\t", "\n", "\r")


class _Lexer:
    __slots__ = ("input", "pos")

    def __init__(self, input: str) -> None:
        self.input = input
        self.pos = 0

    def _peek_char(self) -> str | None:
        if self.pos < len(self.input):
            return self.input[self.pos]
        return None

    def _skip_whitespace(self) -> None:
        while self._peek_char() in _WHITESPACE:
            self.pos += 1

    def scan_token(self) -> _Token | None:
        """Pulls the next token off the input, or None at end of input."""
        self._skip_whitespace()
        start = self.pos
        ch = self._peek_char()
        if ch is None:
            return None

        if ch in _SIMPLE_TOKENS:
            self.pos += 1
            return _Token(_SIMPLE_TOKENS[ch])

        if ch == '"':
            self.pos += 1  # consume opening quote
            return _Token(_TokKind.STR, self._scan_string())

        if ch == "-" or ch.isdigit():
            return _Token(_TokKind.NUM, self._scan_number())

        if ch == "t":
            self._scan_keyword("true")
            return _Token(_TokKind.BOOL, True)
        if ch == "f":
            self._scan_keyword("false")
            return _Token(_TokKind.BOOL, False)
        if ch == "n":
            self._scan_keyword("null")
            return _Token(_TokKind.NULL)

        raise JsonError(f"unexpected character '{ch}'", start)

    def _scan_keyword(self, word: str) -> None:
        if self.input.startswith(word, self.pos):
            self.pos += len(word)
        else:
            raise JsonError(f"invalid literal, expected '{word}'", self.pos)

    def _scan_number(self) -> float:
        start = self.pos

        if self._peek_char() == "-":
            self.pos += 1

        int_start = self.pos
        while (c := self._peek_char()) is not None and c.isdigit():
            self.pos += 1
        if self.pos == int_start:
            raise JsonError("invalid number: expected at least one digit", start)

        if self._peek_char() == ".":
            self.pos += 1
            frac_start = self.pos
            while (c := self._peek_char()) is not None and c.isdigit():
                self.pos += 1
            if self.pos == frac_start:
                raise JsonError("invalid number: expected digit after decimal point", self.pos)

        if self._peek_char() in ("e", "E"):
            self.pos += 1
            if self._peek_char() in ("+", "-"):
                self.pos += 1
            exp_start = self.pos
            while (c := self._peek_char()) is not None and c.isdigit():
                self.pos += 1
            if self.pos == exp_start:
                raise JsonError("invalid number: expected digit in exponent", self.pos)

        # Slicing the original input and parsing it directly means the
        # number never passes through a manually-built intermediate buffer.
        try:
            return float(self.input[start : self.pos])
        except ValueError:
            raise JsonError("invalid number literal", start) from None

    def _scan_string(self) -> str:
        """Scans a string body, assuming the opening quote has already been
        consumed. Walks forward looking for the closing quote; if one is
        found with no backslash along the way, the whole body is returned
        as a single slice of the input with no per-character work. The
        first backslash switches to `_scan_string_escaped`, which builds
        the result incrementally from that point on.
        """
        start = self.pos
        i = start
        n = len(self.input)
        while True:
            if i >= n:
                raise JsonError("unterminated string literal", start)
            c = self.input[i]
            if c == '"':
                s = self.input[start:i]
                self.pos = i + 1
                return s
            if c == "\\":
                self.pos = i
                return self._scan_string_escaped(self.input[start:i])
            i += 1

    def _scan_string_escaped(self, prefix: str) -> str:
        parts = [prefix]
        while True:
            ch = self._peek_char()
            if ch is None:
                raise JsonError("unterminated string literal", self.pos)
            if ch == '"':
                self.pos += 1
                return "".join(parts)
            if ch == "\\":
                self.pos += 1
                escape_pos = self.pos
                esc = self._peek_char()
                if esc is None:
                    raise JsonError("unterminated escape sequence", escape_pos)

                simple = {
                    '"': '"',
                    "\\": "\\",
                    "/": "/",
                    "b": "",
                    "f": "",
                    "n": "\n",
                    "r": "\r",
                    "t": "\t",
                }
                if esc in simple:
                    parts.append(simple[esc])
                    self.pos += 1
                elif esc == "u":
                    self.pos += 1
                    parts.append(self._scan_unicode_escape())
                else:
                    raise JsonError(f"invalid escape character '{esc}'", escape_pos)
            else:
                # Multi-byte characters pass through as a single Python
                # character (Python strings are sequences of code points,
                # so there is no separate "UTF-8 byte length" step needed
                # here the way the Rust version tracks ch.len_utf8()).
                parts.append(ch)
                self.pos += 1

    def _scan_unicode_escape(self) -> str:
        """Decodes a \\uXXXX escape, including the UTF-16 surrogate pair
        case used for code points outside the Basic Multilingual Plane
        (e.g. \\uD834\\uDD1E, two 16-bit units that together form one
        character).
        """
        unit = self._read_hex4()

        if 0xD800 <= unit <= 0xDBFF:
            if self._peek_char() != "\\" or (
                self.pos + 1 >= len(self.input) or self.input[self.pos + 1] != "u"
            ):
                raise JsonError("unpaired UTF-16 high surrogate in string escape", self.pos)
            self.pos += 2  # consume the `\u` of the low surrogate
            low = self._read_hex4()
            if not (0xDC00 <= low <= 0xDFFF):
                raise JsonError("expected a low surrogate after high surrogate", self.pos)
            combined = 0x10000 + ((unit - 0xD800) << 10) + (low - 0xDC00)
            try:
                return chr(combined)
            except ValueError:
                raise JsonError("surrogate pair decoded to an invalid code point", self.pos) from None
        elif 0xDC00 <= unit <= 0xDFFF:
            raise JsonError("unpaired UTF-16 low surrogate in string escape", self.pos)
        else:
            try:
                return chr(unit)
            except ValueError:
                raise JsonError("invalid unicode escape", self.pos) from None

    def _read_hex4(self) -> int:
        slice_ = self.input[self.pos : self.pos + 4]
        if len(slice_) != 4:
            raise JsonError("truncated unicode escape, expected 4 hex digits", self.pos)
        try:
            value = int(slice_, 16)
        except ValueError:
            raise JsonError("invalid hex digits in unicode escape", self.pos) from None
        self.pos += 4
        return value


class _Parser:
    """Recursive-descent parser sitting on top of the lexer. Keeps at most
    one token of lookahead, which is all that's needed to tell an empty
    `{}` / `[]` apart from the start of a real key or value, and to check
    for `,` vs. a closing bracket after each element.
    """

    __slots__ = ("lexer", "_peeked", "_has_peeked")

    def __init__(self, input: str) -> None:
        self.lexer = _Lexer(input)
        self._peeked: _Token | None = None
        self._has_peeked = False

    def peek_token(self) -> _Token | None:
        if not self._has_peeked:
            self._peeked = self.lexer.scan_token()
            self._has_peeked = True
        return self._peeked

    def next_token_opt(self) -> _Token | None:
        if self._has_peeked:
            tok = self._peeked
            self._has_peeked = False
            self._peeked = None
            return tok
        return self.lexer.scan_token()

    def next_token(self) -> _Token:
        pos = self.lexer.pos
        tok = self.next_token_opt()
        if tok is None:
            raise JsonError("unexpected end of input", pos)
        return tok

    def parse_value(self) -> JsonValue:
        tok = self.next_token()
        if tok.kind is _TokKind.LBRACE:
            return self.parse_object()
        if tok.kind is _TokKind.LBRACKET:
            return self.parse_array()
        if tok.kind is _TokKind.STR:
            return tok.value
        if tok.kind is _TokKind.NUM:
            return tok.value
        if tok.kind is _TokKind.BOOL:
            return tok.value
        if tok.kind is _TokKind.NULL:
            return None
        raise JsonError(f"expected a value, found {tok!r}", self.lexer.pos)

    def parse_object(self) -> dict:
        entries: dict = {}

        peeked = self.peek_token()
        if peeked is not None and peeked.kind is _TokKind.RBRACE:
            self.next_token_opt()
            return entries

        while True:
            key_tok = self.next_token()
            if key_tok.kind is not _TokKind.STR:
                raise JsonError(f"expected a string key, found {key_tok!r}", self.lexer.pos)
            key = key_tok.value

            colon_tok = self.next_token()
            if colon_tok.kind is not _TokKind.COLON:
                raise JsonError(f"expected ':' after key, found {colon_tok!r}", self.lexer.pos)

            entries[key] = self.parse_value()

            sep = self.next_token()
            if sep.kind is _TokKind.COMMA:
                continue
            if sep.kind is _TokKind.RBRACE:
                break
            raise JsonError(f"expected ',' or '}}' in object, found {sep!r}", self.lexer.pos)

        return entries

    def parse_array(self) -> list:
        items: list = []

        peeked = self.peek_token()
        if peeked is not None and peeked.kind is _TokKind.RBRACKET:
            self.next_token_opt()
            return items

        while True:
            items.append(self.parse_value())
            sep = self.next_token()
            if sep.kind is _TokKind.COMMA:
                continue
            if sep.kind is _TokKind.RBRACKET:
                break
            raise JsonError(f"expected ',' or ']' in array, found {sep!r}", self.lexer.pos)

        return items
